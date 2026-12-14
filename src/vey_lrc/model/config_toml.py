"""TOML configuration loader, validator and generator for vey-lrc training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

from ..config import Layout
from .network import ModelConfig
from .trainer import TrainConfig


@dataclass
class TrainingJobConfig:
    """Combined TOML-serializable training specification (dataset + model + train)."""

    train_jsonl: str = "data/manifests/train.jsonl"
    val_jsonl: str | None = "data/manifests/val.jsonl"
    test_jsonl: str | None = "data/manifests/test.jsonl"
    resume_checkpoint: str | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def default_for_layout(cls, layout: Layout, *, preset: str = "v7-clean") -> TrainingJobConfig:
        """Build the v7 training configuration, auto-detecting prepared manifests."""

        train_p = "data/manifests/train.jsonl"
        val_p: str | None = "data/manifests/val.jsonl"
        test_p: str | None = "data/manifests/test.jsonl"

        exports = sorted(layout.exports.glob("*/train.jsonl"), reverse=True)
        if exports:
            best_train = exports[0]
            try:
                train_p = str(best_train.relative_to(layout.root)).replace("\\", "/")
            except ValueError:
                train_p = str(best_train)
            cand_val = best_train.with_name("val.jsonl")
            cand_test = best_train.with_name("test.jsonl")
            if cand_val.is_file():
                try:
                    val_p = str(cand_val.relative_to(layout.root)).replace("\\", "/")
                except ValueError:
                    val_p = str(cand_val)
            else:
                val_p = None
            if cand_test.is_file():
                try:
                    test_p = str(cand_test.relative_to(layout.root)).replace("\\", "/")
                except ValueError:
                    test_p = str(cand_test)
            else:
                test_p = None

        if preset not in ("v7-clean", "v7-clean-large"):
            raise ValueError(
                f"unknown preset {preset!r}; available presets: 'v7-clean', 'v7-clean-large'"
            )

        mcfg = ModelConfig()
        tcfg = TrainConfig()

        # v7 clean word-timing path: line+word+presence core with the 100 Hz
        # local boundary decoder; no window state, flow, denoise, syllable,
        # SNR, bg or duration machinery.
        mcfg.d_model = 192
        mcfg.n_heads = 6
        mcfg.conformer_layers = 8
        mcfg.conformer_kernel = 15
        mcfg.byte_layers = 2
        mcfg.text_layers = 2
        mcfg.line_layers = 1
        mcfg.word_cross_layers = 1
        mcfg.dropout = 0.08
        mcfg.max_word_bytes = 32
        mcfg.use_qk_norm = True
        mcfg.audio_kv_stride = 2
        mcfg.use_spec_augment = True
        # Parliament retrain bundle: per-head affinity projections (shared
        # made occupancy/start/end identical) + Phase-1 architecture flags.
        mcfg.affinity_shared_proj = False
        mcfg.use_track_norm = True
        mcfg.concat_full_stem = True
        mcfg.use_syllable_feature = True
        mcfg.use_line_concat_pool = True
        mcfg.use_segment_features = True
        mcfg.v7_scale_with_stage1 = True
        mcfg.v7_frame_bce_positive_norm = True
        mcfg.v7_final_span_weight = 0.6
        mcfg.v7_syllable_aux_weight = 0.0
        mcfg.v7_patch_floor_index = True
        mcfg.v7_patch_p2_expectation = True
        mcfg.v7_patch_separate_heads = True
        mcfg.v7_patch_conf_features = True
        mcfg.v7_patch_center_jitter_ms = 80.0
        mcfg.frame_center_offset = 1.25
        mcfg.pack_sequences_by_length = True
        mcfg.fast_loss = True
        mcfg.monotonic_decode = False
        mcfg.span_competition_mode = "off"
        # Decode package (parliament plan): Stage-3 frame evidence in DP,
        # soft regression blend, uncertainty-adaptive DP window.
        # Session-2 verdict: decode package stays OFF in presets until
        # paired A/B on a trained checkpoint (flags remain opt-in).
        mcfg.decode_use_v7_frame_onset = False
        mcfg.decode_soft_blend = False
        mcfg.decode_adaptive_dp_pad = False
        mcfg.adaptive_sigma = True
        mcfg.adaptive_sigma_mode = "duration"
        mcfg.loop_chunk_layers = 4
        mcfg.use_loop_repeat_embedding = True
        mcfg.v7_boundary_hidden = 96
        mcfg.v7_patch_radius_ms = 160.0
        mcfg.v7_boundary_frame_weight = 0.35
        mcfg.v7_boundary_patch_weight = 0.5
        mcfg.v7_coarse_span_weight = 0.25
        mcfg.v7_patch_sigma_frames = 1.5

        tcfg.epochs = 12
        tcfg.batch_size = 4
        tcfg.grad_accum = 4
        tcfg.lr = 1e-3
        tcfg.weight_decay = 0.01
        tcfg.warmup_steps = 500
        tcfg.max_window_seconds = 12.8
        tcfg.max_windows_per_track = 8
        tcfg.eval_windows_per_track = 8
        tcfg.max_val_batches = 100
        tcfg.stride_ratio = 0.5
        tcfg.teacher_force_line_prob = 0.2
        tcfg.stage1_epochs = 1
        tcfg.stage1_alignment_scale = 0.25
        tcfg.ema_decay = 0.999
        mcfg.inference_refine_iters = 0
        tcfg.early_stop_patience = 5
        tcfg.loader_workers = 6
        tcfg.prefetch_batches = 4
        tcfg.compile = True
        tcfg.compile_mode = "reduce-overhead"
        tcfg.run_name = "vey-lrc-v7-clean"

        if preset == "v7-clean-large":
            # Wider/deeper dense variant for the full 714 h corpus.
            mcfg.d_model = 256
            mcfg.n_heads = 8
            mcfg.conformer_layers = 12
            mcfg.loop_chunk_layers = 3
            mcfg.v7_boundary_hidden = 128
            mcfg.v7_patch_radius_ms = 240.0
            tcfg.warmup_steps = 2000
            tcfg.run_name = "vey-lrc-v7-clean-large"

        return cls(
            train_jsonl=train_p,
            val_jsonl=val_p,
            test_jsonl=test_p,
            model=mcfg,
            train=tcfg,
        )

    def to_toml(self) -> str:
        """Render clean, human-editable TOML text."""

        m = self.model
        t = self.train
        lines = [
            "# vey-lrc training configuration",
            "# Generated by vey-lrc CLI",
            "",
            "[dataset]",
            f'train_jsonl = {_q(self.train_jsonl)}',
            f'val_jsonl = {_q(self.val_jsonl or "")}',
            f'test_jsonl = {_q(self.test_jsonl or "")}',
            f'resume_checkpoint = {_q(self.resume_checkpoint or "")}',
            "",
            "[model]",
            f"n_mels = {m.n_mels}",
            f"d_model = {m.d_model}",
            f"n_heads = {m.n_heads}",
            f"conformer_layers = {m.conformer_layers}",
            f"conformer_kernel = {m.conformer_kernel}",
            f"byte_layers = {m.byte_layers}",
            f"text_layers = {m.text_layers}",
            f"line_layers = {m.line_layers}",
            f"word_cross_layers = {m.word_cross_layers}",
            f"dropout = {m.dropout}",
            f"max_word_bytes = {m.max_word_bytes}",
            f"use_qk_norm = {'true' if m.use_qk_norm else 'false'}",
            f"audio_kv_stride = {int(getattr(m, 'audio_kv_stride', 1) or 1)}",
            f"use_spec_augment = {'true' if m.use_spec_augment else 'false'}",
            f"gradient_checkpointing = {'true' if m.gradient_checkpointing else 'false'}",
            f"loop_chunk_layers = {int(getattr(m, 'loop_chunk_layers', 0) or 0)}",
            f"use_loop_repeat_embedding = {'true' if getattr(m, 'use_loop_repeat_embedding', True) else 'false'}",
            f"affinity_shared_proj = {'true' if getattr(m, 'affinity_shared_proj', False) else 'false'}",
            f"pack_sequences_by_length = {'true' if getattr(m, 'pack_sequences_by_length', False) else 'false'}",
            f"fast_loss = {'true' if getattr(m, 'fast_loss', False) else 'false'}",
            f"ensemble_inference = {'true' if getattr(m, 'ensemble_inference', True) else 'false'}",
            f"inference_refine_iters = {int(getattr(m, 'inference_refine_iters', 0) or 0)}",
            f"monotonic_decode = {'true' if getattr(m, 'monotonic_decode', False) else 'false'}",
            f"span_competition_mode = {_q(str(getattr(m, 'span_competition_mode', 'off')))}",
            f"decode_use_v7_frame_onset = {'true' if getattr(m, 'decode_use_v7_frame_onset', False) else 'false'}",
            f"decode_soft_blend = {'true' if getattr(m, 'decode_soft_blend', False) else 'false'}",
            f"decode_adaptive_dp_pad = {'true' if getattr(m, 'decode_adaptive_dp_pad', False) else 'false'}",
            f"ensemble_tempo_tta = {'true' if getattr(m, 'ensemble_tempo_tta', False) else 'false'}",
            f"adaptive_sigma = {'true' if getattr(m, 'adaptive_sigma', False) else 'false'}",
            f"adaptive_sigma_mode = {_q(str(getattr(m, 'adaptive_sigma_mode', 'fixed')))}",
            f"v7_boundary_hidden = {int(getattr(m, 'v7_boundary_hidden', 96) or 96)}",
            f"v7_patch_radius_ms = {float(getattr(m, 'v7_patch_radius_ms', 160.0))}",
            f"v7_boundary_frame_weight = {float(getattr(m, 'v7_boundary_frame_weight', 0.35))}",
            f"v7_boundary_patch_weight = {float(getattr(m, 'v7_boundary_patch_weight', 0.5))}",
            f"v7_coarse_span_weight = {float(getattr(m, 'v7_coarse_span_weight', 0.25))}",
            f"v7_patch_sigma_frames = {float(getattr(m, 'v7_patch_sigma_frames', 1.5))}",
            f"use_track_norm = {'true' if getattr(m, 'use_track_norm', False) else 'false'}",
            f"concat_full_stem = {'true' if getattr(m, 'concat_full_stem', False) else 'false'}",
            f"use_syllable_feature = {'true' if getattr(m, 'use_syllable_feature', False) else 'false'}",
            f"use_line_concat_pool = {'true' if getattr(m, 'use_line_concat_pool', False) else 'false'}",
            f"use_segment_features = {'true' if getattr(m, 'use_segment_features', False) else 'false'}",
            f"v7_scale_with_stage1 = {'true' if getattr(m, 'v7_scale_with_stage1', False) else 'false'}",
            f"v7_frame_bce_positive_norm = {'true' if getattr(m, 'v7_frame_bce_positive_norm', False) else 'false'}",
            f"v7_final_span_weight = {float(getattr(m, 'v7_final_span_weight', 0.0))}",
            f"v7_syllable_aux_weight = {float(getattr(m, 'v7_syllable_aux_weight', 0.0))}",
            f"v7_patch_floor_index = {'true' if getattr(m, 'v7_patch_floor_index', False) else 'false'}",
            f"v7_patch_p2_expectation = {'true' if getattr(m, 'v7_patch_p2_expectation', False) else 'false'}",
            f"v7_patch_separate_heads = {'true' if getattr(m, 'v7_patch_separate_heads', False) else 'false'}",
            f"v7_patch_conf_features = {'true' if getattr(m, 'v7_patch_conf_features', False) else 'false'}",
            f"v7_patch_center_jitter_ms = {float(getattr(m, 'v7_patch_center_jitter_ms', 0.0))}",
            f"v7_line_delta_max_s = {float(getattr(m, 'v7_line_delta_max_s', 0.25))}",
            f"v7_word_delta_max_s = {float(getattr(m, 'v7_word_delta_max_s', 0.20))}",
            f"frame_center_offset = {float(getattr(m, 'frame_center_offset', 0.5))}",
            "",
            "[train]",
            f'run_name = {_q(t.run_name)}',
            f"epochs = {t.epochs}",
            f"batch_size = {t.batch_size}",
            f"grad_accum = {t.grad_accum}",
            f"lr = {t.lr}",
            f"weight_decay = {t.weight_decay}",
            f"warmup_steps = {t.warmup_steps}",
            f"lr_linear_decay_to = {getattr(t, 'lr_linear_decay_to', 0.0)}",
            f"max_window_seconds = {t.max_window_seconds}",
            f"max_windows_per_track = {getattr(t, 'max_windows_per_track', 2)}",
            f"eval_windows_per_track = {getattr(t, 'eval_windows_per_track', 0)}",
            f"stride_ratio = {getattr(t, 'stride_ratio', 0.9)}",
            f"teacher_force_line_prob = {t.teacher_force_line_prob}",
            f"max_batches_per_epoch = {t.max_batches_per_epoch if t.max_batches_per_epoch is not None else 0}",
            f"max_val_batches = {t.max_val_batches if t.max_val_batches is not None else 0}",
            f"loader_workers = {t.loader_workers}",
            f"prefetch_batches = {t.prefetch_batches}",
            f"checkpoint_every_steps = {t.checkpoint_every_steps}",
            f"keep_checkpoints = {t.keep_checkpoints}",
            f"auto_resume = {'true' if t.auto_resume else 'false'}",
            f'audio_pack = {_q(t.audio_pack or "")}',
            f'window_pack = {_q(getattr(t, "window_pack", None) or "")}',
            f"stage1_epochs = {getattr(t, 'stage1_epochs', 0)}",
            f"stage1_alignment_scale = {getattr(t, 'stage1_alignment_scale', 0.25)}",
            f"ema_decay = {float(getattr(t, 'ema_decay', 0.999))}",
            f"early_stop_patience = {getattr(t, 'early_stop_patience', 0)}",
            f"window_block_shuffle = {'true' if getattr(t, 'window_block_shuffle', True) else 'false'}",
            f"allow_ytdlp_audio = {'true' if t.allow_ytdlp_audio else 'false'}",
            f"amp = {'true' if t.amp else 'false'}",
            f"compile = {'true' if getattr(t, 'compile', False) else 'false'}",
            f'compile_mode = {_q(getattr(t, "compile_mode", "reduce-overhead"))}',
            f"seed = {t.seed}",
            f'device = {_q(t.device)}',
            "",
        ]
        return "\n".join(lines)


def _q(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def load_toml_config(path: Path) -> TrainingJobConfig:
    """Parse a TOML file into :class:`TrainingJobConfig`."""

    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    ds = raw.get("dataset") or {}
    m_raw = raw.get("model") or {}
    t_raw: dict[str, Any] = dict(raw.get("train") or {})

    # 0 in TOML represents unlimited (None) for batch caps.
    for cap_key in ("max_batches_per_epoch", "max_val_batches"):
        if cap_key in t_raw and (t_raw[cap_key] is None or int(t_raw[cap_key]) <= 0):
            t_raw[cap_key] = None

    mcfg = ModelConfig.from_dict(m_raw)
    # ``fast_loss`` is a real ModelConfig field (default False == original
    # loss); from_dict already parsed it, this only normalises the type for
    # hand-edited TOML values.
    mcfg.fast_loss = bool(mcfg.fast_loss)
    # Normalise tiny5m-v2 opt-ins the same way (hand-edited TOML may carry
    # numeric/string forms); ModelConfig.__post_init__ validates ranges/mode.
    mcfg.monotonic_decode = bool(mcfg.monotonic_decode)
    mcfg.decode_use_v7_frame_onset = bool(mcfg.decode_use_v7_frame_onset)
    mcfg.decode_soft_blend = bool(mcfg.decode_soft_blend)
    mcfg.decode_adaptive_dp_pad = bool(mcfg.decode_adaptive_dp_pad)
    mcfg.ensemble_tempo_tta = bool(mcfg.ensemble_tempo_tta)
    for _b in ("use_track_norm", "concat_full_stem", "use_syllable_feature",
               "use_line_concat_pool", "use_segment_features",
               "v7_scale_with_stage1", "v7_frame_bce_positive_norm",
               "v7_patch_floor_index", "v7_patch_p2_expectation",
               "v7_patch_separate_heads", "v7_patch_conf_features"):
        setattr(mcfg, _b, bool(getattr(mcfg, _b)))
    mcfg.v7_final_span_weight = float(mcfg.v7_final_span_weight)
    mcfg.v7_syllable_aux_weight = float(mcfg.v7_syllable_aux_weight)
    mcfg.v7_patch_center_jitter_ms = float(mcfg.v7_patch_center_jitter_ms)
    mcfg.frame_center_offset = float(mcfg.frame_center_offset)
    mcfg.span_competition_mode = str(mcfg.span_competition_mode)
    mcfg.adaptive_sigma = bool(mcfg.adaptive_sigma)
    mcfg.adaptive_sigma_mode = str(mcfg.adaptive_sigma_mode)
    mcfg.__post_init__()  # re-validate after type normalisation above
    known_t = {f.name for f in TrainConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    tcfg = TrainConfig(**{k: v for k, v in t_raw.items() if k in known_t})

    val_str = str(ds.get("val_jsonl") or "").strip() or None
    test_str = str(ds.get("test_jsonl") or "").strip() or None
    res_str = str(ds.get("resume_checkpoint") or "").strip() or None

    return TrainingJobConfig(
        train_jsonl=str(ds.get("train_jsonl") or "data/manifests/train.jsonl"),
        val_jsonl=val_str,
        test_jsonl=test_str,
        resume_checkpoint=res_str,
        model=mcfg,
        train=tcfg,
    )


def write_toml_config(cfg: TrainingJobConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg.to_toml(), encoding="utf-8")
    return path
