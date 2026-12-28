# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""SenseNova-Live audio embeddings with the native vLLM Qwen3.5 decoder."""

from collections.abc import Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    NestedTensors,
)
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors

from .interfaces import (
    HasInnerState,
    IsHybrid,
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
    SupportsReplaySSM,
)
from .qwen3_5 import Qwen3_5ForCausalLM
from .utils import (
    _merge_multimodal_embeddings,
    init_vllm_registered_model,
    maybe_prefix,
)


class SenseNovaLiveProcessingInfo(BaseProcessingInfo):
    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            expected_hidden_size=self.ctx.model_config.hf_text_config.hidden_size
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        # This wrapper intentionally accepts projected embeddings only. With
        # enable_mm_embeds and a zero raw-item limit, vLLM keeps the modality
        # active without profiling or loading a second audio tower.
        return {"audio": 0}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        return {"audio": self.ctx.model_config.max_model_len}


class SenseNovaLiveDummyInputsBuilder(BaseDummyInputsBuilder[SenseNovaLiveProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        config = self.info.ctx.model_config.hf_config
        tokenizer = self.info.get_tokenizer()
        audio_token = tokenizer.decode([config.audio_token_id])
        num_audios = mm_counts.get("audio", 0)
        return audio_token * self.info.ctx.model_config.max_model_len * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        hidden_size = self.info.ctx.model_config.hf_text_config.hidden_size
        num_audios = mm_counts.get("audio", 0)
        return {"audio": [torch.zeros(seq_len, hidden_size) for _ in range(num_audios)]}


class SenseNovaLiveMultiModalProcessor(BaseMultiModalProcessor[SenseNovaLiveProcessingInfo]):
    def _get_mm_fields_config(
        self,
        hf_inputs: Mapping[str, NestedTensors],
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {"audio_embeds": MultiModalFieldConfig.batched("audio")}

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        audio_token_id = self.info.ctx.model_config.hf_config.audio_token_id
        audio_embeds = out_mm_kwargs.get_data().get("audio_embeds")
        if audio_embeds is None:
            return []

        def get_audio_tokens(item_idx: int) -> list[int]:
            item = audio_embeds[item_idx]
            if not isinstance(item, torch.Tensor) or item.ndim != 2:
                raise ValueError(
                    "Each precomputed audio embedding must have shape "
                    "[num_audio_tokens, hidden_size]"
                )
            return [audio_token_id] * item.shape[0]

        def get_replacement(item_idx: int) -> PromptUpdateDetails:
            # Not Generic here (unlike omni 0.28); do not subscript at runtime.
            tokens = get_audio_tokens(item_idx)
            return PromptUpdateDetails.select_token_id(
                tokens, embed_token_id=audio_token_id
            )

        return [
            PromptReplacement(
                modality="audio",
                target=get_audio_tokens,
                replacement=get_replacement,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    SenseNovaLiveMultiModalProcessor,
    info=SenseNovaLiveProcessingInfo,
    dummy_inputs=SenseNovaLiveDummyInputsBuilder,
)
@support_torch_compile
class SenseNovaLiveForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    HasInnerState,
    IsHybrid,
    SupportsMRoPE,
    SupportsPP,
    SupportsLoRA,
    SupportsReplaySSM,
):
    """Decode cached SenseNova-Live embeddings with vLLM's native Qwen3.5."""

    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    skip_warmup_audio_preprocessing = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.model_config = vllm_config.model_config

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["Qwen3_5ForCausalLM"],
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(language_model="language_model")

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_embeds = kwargs.pop("audio_embeds", None)
        if audio_embeds is None:
            return []
        if isinstance(audio_embeds, torch.Tensor):
            if audio_embeds.ndim == 2:
                return [audio_embeds]
            if audio_embeds.ndim == 3:
                return tuple(audio_embeds.unbind(0))
        if isinstance(audio_embeds, list | tuple):
            return audio_embeds
        raise ValueError(
            "audio_embeds must be [tokens, hidden], [batch, tokens, hidden], "
            "or a list of two-dimensional tensors"
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.language_model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or is_multimodal is None:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds,
            multimodal_embeddings,
            is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[object],
    ) -> tuple[torch.Tensor, int]:
        return self.language_model.get_mrope_input_positions(
            input_tokens,
            mm_features,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen3_5ForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return Qwen3_5ForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen3_5ForCausalLM.get_mamba_state_copy_func()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def language_model_weights():
            for name, weight in weights:
                if name.startswith(("audio_tower.", "audio_adapter.")):
                    continue
                yield name, weight

        return {
            f"language_model.{name}"
            for name in self.language_model.load_weights(language_model_weights())
        }


__all__ = ["SenseNovaLiveForConditionalGeneration"]
