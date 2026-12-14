"""Lightweight multilingual Conformer + Cross-Attention alignment model for vey-lrc."""

from __future__ import annotations

from .config_toml import TrainingJobConfig, load_toml_config, write_toml_config
from .decoder import decode_alignments
from .network import ModelConfig, VeyLrcAligner, compute_alignment_losses
from .tokenizer import MultilingualLyricTokenizer, TokenizedLyrics

__all__ = [
    "ModelConfig",
    "MultilingualLyricTokenizer",
    "TokenizedLyrics",
    "TrainingJobConfig",
    "VeyLrcAligner",
    "compute_alignment_losses",
    "decode_alignments",
    "load_toml_config",
    "write_toml_config",
]
