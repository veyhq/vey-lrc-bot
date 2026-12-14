"""Report total and active parameter counts for a vey-lrc model configuration.

Examples::

    python scripts/report_params.py --preset v7-clean
    python scripts/report_params.py --preset v7-clean-large
    python scripts/report_params.py --toml vey-lrc-v7-clean.toml
    python scripts/report_params.py --d-model 384 --layers 8

The model is dense, so total and active parameter counts are equal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vey_lrc.config import Layout  # noqa: E402
from vey_lrc.model.config_toml import TrainingJobConfig, load_toml_config  # noqa: E402
from vey_lrc.model.network import ModelConfig, VeyLrcAligner  # noqa: E402
from vey_lrc.model.params import parameter_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toml", type=Path, default=None)
    parser.add_argument("--preset", default=None)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--text-layers", type=int, default=3)
    parser.add_argument("--byte-layers", type=int, default=2)
    parser.add_argument("--line-layers", type=int, default=2)
    parser.add_argument("--word-cross-layers", type=int, default=2)
    # Opt-in architecture flags (defaults None = ModelConfig defaults).
    # BooleanOptionalAction accepts --flag/--no-flag.
    parser.add_argument("--affinity-shared-proj", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pack-sequences-by-length", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fast-loss", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()

    if args.toml is not None:
        cfg = load_toml_config(args.toml).model
    elif args.preset is not None:
        cfg = TrainingJobConfig.default_for_layout(Layout(ROOT), preset=args.preset).model
    else:
        cfg = ModelConfig(
            d_model=args.d_model,
            n_heads=args.heads,
            conformer_layers=args.layers,
            text_layers=args.text_layers,
            byte_layers=args.byte_layers,
            line_layers=args.line_layers,
            word_cross_layers=args.word_cross_layers,
        )

    for flag, value in (
        ("affinity_shared_proj", args.affinity_shared_proj),
        ("pack_sequences_by_length", args.pack_sequences_by_length),
        ("fast_loss", args.fast_loss),
    ):
        if value is not None:
            setattr(cfg, flag, value)

    model = VeyLrcAligner(cfg)
    report = parameter_report(model)
    report["config"] = {
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "conformer_layers": cfg.conformer_layers,
        "state_dim": getattr(cfg, "state_dim", None),
        "affinity_shared_proj": getattr(cfg, "affinity_shared_proj", False),
        "pack_sequences_by_length": getattr(cfg, "pack_sequences_by_length", False),
        "fast_loss": getattr(cfg, "fast_loss", False),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
