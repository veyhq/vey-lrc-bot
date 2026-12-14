"""Thin CLI: subcommands delegate to the model package (no data acquisition).

Usage:
    python -m vey_lrc train --config <toml>
    python -m vey_lrc align --checkpoint <pt> --audio <local.wav> --lyrics <file>
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vey-lrc", description="vey-lrc model (train/align, local data only)")
    sub = p.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("train", help="Train from a local manifest / window pack")
    tp.add_argument("--config", default=None, help="Path to TOML config")

    ap = sub.add_parser("align", help="Align a local 16 kHz WAV against lyric text")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--audio", required=True, help="Local decoded 16 kHz WAV path")
    ap.add_argument("--lyrics", required=True, help="Lyric text file (LRC/TTML/plain)")
    ap.add_argument("--mode", default="full", choices=["plain2line", "line2word", "full"])

    args = p.parse_args(argv)

    if args.cmd == "train":
        from .config import Layout, default_root
        from .model.config_toml import load_toml_config
        from .model.trainer import train_model_cli

        layout = Layout(default_root())
        if args.config:
            job = load_toml_config(Path(args.config))
            train_model_cli(
                layout=layout,
                train_jsonl=Path(job.train_jsonl),
                val_jsonl=Path(job.val_jsonl) if job.val_jsonl else None,
                model_cfg=job.model,
                train_cfg=job.train,
                resume_checkpoint=Path(job.resume_checkpoint) if job.resume_checkpoint else None,
            )
        else:
            train_model_cli(layout=layout, train_jsonl=layout.data / "manifests" / "train.jsonl")
        return 0

    from .config import Layout, default_root
    from .model.infer import align_track

    text = Path(args.lyrics).read_text(encoding="utf-8")
    doc, meta = align_track(
        layout=Layout(default_root()),
        lyrics_text=text,
        mode=args.mode,
        checkpoint=Path(args.checkpoint),
        local_audio_path=Path(args.audio),
    )
    print(meta["ttml"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
