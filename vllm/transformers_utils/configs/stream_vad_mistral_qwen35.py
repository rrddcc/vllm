# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PretrainedConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.voxtral_realtime.configuration_voxtral_realtime import (
    VoxtralRealtimeEncoderConfig,
)


class StreamVADMistralQwen35Config(PretrainedConfig):
    """Configuration for the StreamVAD Voxtral encoder and Qwen3.5 decoder."""

    model_type = "stream_vad_25hz_mistral_125hz_qwen35"
    has_no_defaults_at_init = True
    attribute_map = {"audio_token_id": "audio_token_index"}
    sub_configs = {
        "audio_config": VoxtralRealtimeEncoderConfig,
        "text_config": Qwen3_5TextConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        audio_config: dict | VoxtralRealtimeEncoderConfig | None = None,
        text_config: dict | Qwen3_5TextConfig | None = None,
        audio_token_index: int = 248077,
        audio_start_token_id: int = 248078,
        audio_end_token_id: int = 248079,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = True,
        audio_adapter_downsample_factor: int = 2,
        projector_hidden_act: str = "gelu",
        audio_tokens_per_chunk: int | None = None,
        audio_conv_max_batch_size: int = 256,
        audio_conv_max_padded_frames: int = 262144,
        audio_conv_min_padding_efficiency: float = 0.75,
        **kwargs,
    ) -> None:
        if isinstance(audio_config, dict):
            audio_config = VoxtralRealtimeEncoderConfig(**audio_config)
        elif audio_config is None:
            audio_config = VoxtralRealtimeEncoderConfig()

        if isinstance(text_config, dict):
            text_config = Qwen3_5TextConfig(**text_config)
        elif text_config is None:
            text_config = Qwen3_5TextConfig()

        if audio_adapter_downsample_factor != 2:
            raise ValueError(
                "audio_adapter_downsample_factor must be 2 for the 25 Hz "
                "encoder and 12.5 Hz language-model input"
            )
        if (
            isinstance(audio_tokens_per_chunk, bool)
            or not isinstance(audio_tokens_per_chunk, int)
            or audio_tokens_per_chunk <= 0
        ):
            raise ValueError(
                "vLLM realtime inference requires audio_tokens_per_chunk to be "
                "a positive integer, "
                f"got {audio_tokens_per_chunk!r}"
            )

        self.audio_config = audio_config
        self.text_config = text_config
        self.audio_token_index = audio_token_index
        self.audio_start_token_id = audio_start_token_id
        self.audio_end_token_id = audio_end_token_id
        self.initializer_range = initializer_range
        self.tie_word_embeddings = tie_word_embeddings
        self.audio_adapter_downsample_factor = audio_adapter_downsample_factor
        self.projector_hidden_act = projector_hidden_act
        self.audio_tokens_per_chunk = audio_tokens_per_chunk
        self.audio_conv_max_batch_size = audio_conv_max_batch_size
        self.audio_conv_max_padded_frames = audio_conv_max_padded_frames
        self.audio_conv_min_padding_efficiency = audio_conv_min_padding_efficiency
        self.hidden_size = text_config.hidden_size

        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(self, decoder: bool = False) -> Qwen3_5TextConfig:
        return self.text_config


__all__ = ["StreamVADMistralQwen35Config"]
