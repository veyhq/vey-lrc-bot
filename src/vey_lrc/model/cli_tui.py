"""Rich terminal TUI ('CLI GUI'): live training dashboard & interactive TOML setup wizard."""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape as markup_escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
)
from rich.prompt import Confirm, FloatPrompt, IntPrompt, Prompt
from rich.table import Table
from rich.text import Text

from ..config import Layout
from .config_toml import TrainingJobConfig, load_toml_config, write_toml_config


def _fmt_bytes(n: int) -> str:
    try:
        val = float(max(0, int(n)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "0 B"
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{int(n)} B"


def _fmt_metric(value: Any, spec: str = ".4f") -> str:
    """Format a metric defensively (None / strings / inf must never crash the dashboard)."""

    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:{spec}}"


def _fmt_duration(seconds: Any) -> str:
    """Compact honest duration: ``45s`` / ``12m05s`` / ``1h02m03s`` (``--:--`` if unknown)."""

    try:
        total = float(seconds)
    except (TypeError, ValueError):
        return "--:--"
    if not math.isfinite(total) or total < 0:
        return "--:--"
    whole = int(total)
    if whole < 60:
        return f"{whole}s"
    if whole < 3600:
        return f"{whole // 60}m{whole % 60:02d}s"
    return f"{whole // 3600}h{(whole % 3600) // 60:02d}m{whole % 60:02d}s"


def _esc(value: Any) -> str:
    """Escape untrusted text (run names, paths, errors) before embedding in Rich markup."""

    return markup_escape(str(value))


class RichTrainDashboard:
    """Live terminal dashboard consuming ``train_model_cli`` progress events."""

    def __init__(self, *, console: Console | None = None, enabled: bool = True) -> None:
        # Progress belongs on stderr (like tqdm): stdout may be redirected to a
        # JSON log file by the CLI caller and must stay machine-readable.
        self.console = console or Console(stderr=True)
        self.enabled = enabled
        self._is_tty = bool(self.enabled and self.console.is_terminal)
        self._live: Live | None = None

        # Two visually distinct bars: cyan = overall epoch progress (fractional
        # through the current epoch), green = batches inside the current epoch.
        # Neither shows a spinner/time column: elapsed/ETA/rate live in the
        # status line below, which wraps gracefully at narrow widths instead
        # of truncating a fixed column layout.
        self._epoch_bar = BarColumn(bar_width=32, complete_style="cyan", finished_style="cyan")
        self._epoch_progress = Progress(
            TextColumn("[bold cyan]{task.description}[/bold cyan]"),
            self._epoch_bar,
            TaskProgressColumn(),
            console=self.console,
        )
        self._batch_bar = BarColumn(bar_width=32, complete_style="bright_green", finished_style="bright_green")
        self._batch_progress = Progress(
            SpinnerColumn(style="bright_green"),
            TextColumn("[bold]{task.description}[/bold]"),
            self._batch_bar,
            MofNCompleteColumn(),
            TaskProgressColumn(),
            console=self.console,
        )
        # Back-compat alias: the primary (batch) bar used to be ``_progress``.
        self._progress = self._batch_progress
        self._epoch_task = self._epoch_progress.add_task("Epoch 1/1", total=1)
        self._batch_task = self._batch_progress.add_task("Batch", total=1)

        self._run_started_at: float | None = None
        self._shown_audio_error: str | None = None
        self._prev_epoch_train_loss: float | None = None
        # EMA rates measured from batch_end deltas (never from the payload's
        # absolute processed/elapsed, which reset per epoch and inflate on resume).
        self._samples_per_sec: float | None = None
        self._batches_per_sec: float | None = None
        self._rate_epoch: int | None = None
        self._rate_last_at: float | None = None
        self._rate_last_samples: int | None = None
        self._rate_last_batch: int | None = None

        self._state: dict[str, Any] = {
            "status": "waiting",
            "run_name": "vey-lrc",
            "device": "cpu",
            "gpu_name": None,
            "params": 0,
            "epoch": 0,
            "epochs": 1,
            "step": 0,
            "batch": 0,
            "total_batches": 0,
            "processed_samples": 0,
            "failed_audio": 0,
            "auth_status": "guest",
            "last_audio_error": None,
            "resumed_from": None,
            "checkpoint_every_steps": 0,
            "loader_workers": 12,
            "prefetch_batches": 4,
            "elapsed_sec": 0.0,
            "vram_mb": 0.0,
            "vram_peak_mb": 0.0,
            "vram_total_mb": 0.0,
            "lr": 0.0,
            "metrics": {},
            "val": {},
            "best_val_loss": None,
            "temp_lifecycle": {},
        }
        self._events: deque[str] = deque(maxlen=6)

    def __enter__(self) -> RichTrainDashboard:
        if self._is_tty:
            self._live = Live(
                self._render(),
                console=self.console,
                refresh_per_second=6,
                transient=False,
            )
            self._live.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            # Never leave a scrollback panel that looks like a healthy run:
            # mark Ctrl-C / crashes red in the retained final frame.
            interrupted = isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
            self._state["status"] = "interrupted" if interrupted else "failed"
            label = "Interrupted" if interrupted else "Failed"
            name = getattr(exc_type, "__name__", "error")
            detail = f"{name}: {exc}" if exc else name
            msg = f"[red]{label}[/red] {_esc(str(detail)[:200])}"
            self._append_event(msg)
            if not self._is_tty and self.enabled:
                self.console.print(msg)
        if self._live is not None:
            self._live.update(self._render(), refresh=True)
            self._live.__exit__(exc_type, exc, tb)
            self._live = None

    def _append_event(self, msg: str) -> None:
        stamp = ""
        if self._run_started_at is not None:
            stamp = f"[dim]{_fmt_duration(time.monotonic() - self._run_started_at)}[/dim] "
        self._events.append(stamp + msg)

    def _update_rates(self, batch_idx: int, processed_samples: int) -> None:
        """EMA samples/s + batches/s from inter-batch deltas (resume-safe)."""

        now = time.monotonic()
        epoch = int(self._state.get("epoch") or 0)
        if self._rate_last_at is None or epoch != self._rate_epoch:
            self._rate_epoch = epoch
            self._rate_last_at = now
            self._rate_last_samples = processed_samples
            self._rate_last_batch = batch_idx
            return
        if self._rate_last_batch is None or batch_idx <= self._rate_last_batch:
            return
        dt = now - self._rate_last_at
        if dt <= 0.05:
            # Bursts/duplicates: keep the anchor so the next delta spans a
            # real interval instead of reporting an inflated instantaneous rate.
            return
        batch_rate = (batch_idx - self._rate_last_batch) / dt
        self._batches_per_sec = (
            batch_rate
            if self._batches_per_sec is None
            else 0.7 * self._batches_per_sec + 0.3 * batch_rate
        )
        if self._rate_last_samples is not None and processed_samples > self._rate_last_samples:
            sample_rate = (processed_samples - self._rate_last_samples) / dt
            self._samples_per_sec = (
                sample_rate
                if self._samples_per_sec is None
                else 0.7 * self._samples_per_sec + 0.3 * sample_rate
            )
        self._rate_last_at = now
        self._rate_last_samples = processed_samples
        self._rate_last_batch = batch_idx

    def _sync_bar_widths(self, width: int) -> None:
        if width >= 110:
            epoch_w = batch_w = 36
        elif width >= 80:
            epoch_w = batch_w = 26
        elif width >= 56:
            epoch_w = batch_w = 18
        elif width > 0:
            epoch_w = batch_w = 10
        else:
            return
        if self._epoch_bar.bar_width != epoch_w:
            self._epoch_bar.bar_width = epoch_w
        if self._batch_bar.bar_width != batch_w:
            self._batch_bar.bar_width = batch_w

    def callback(self, event: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return

        if event == "train_start":
            self._state.update(payload)
            self._state["status"] = "running"
            epochs = max(1, int(payload.get("epochs", 1)))
            total_b = max(1, int(payload.get("total_batches", 1)))
            resume_b = int(payload.get("resume_batch", 0))
            start_epoch = int(payload.get("start_epoch", 0))
            current_epoch = min(epochs, start_epoch + 1)
            self._samples_per_sec = None
            self._batches_per_sec = None
            self._rate_epoch = None
            self._rate_last_at = None
            self._rate_last_samples = None
            self._rate_last_batch = None
            self._prev_epoch_train_loss = None
            self._shown_audio_error = None
            self._epoch_progress.update(
                self._epoch_task,
                total=epochs,
                completed=float(start_epoch) + (resume_b / total_b if total_b else 0.0),
                description=f"Epoch {current_epoch}/{epochs}",
            )
            self._batch_progress.update(self._batch_task, total=total_b, completed=resume_b, description="Batch")
            self._append_event(
                f"[cyan]Start[/cyan] run={_esc(payload.get('run_name'))} · device={_esc(payload.get('device'))} · "
                f"params={payload.get('params', 0):,} · auth={_esc(payload.get('auth_status') or 'guest')}"
                + (
                    f" · resumed={_esc(Path(payload['resumed_from']).name)}"
                    if payload.get("resumed_from")
                    else ""
                )
            )
            # Stamp later events from here; the start event itself is t=0.
            self._run_started_at = time.monotonic()
        elif event == "epoch_start":
            ep = int(payload.get("epoch", 1))
            total_ep = max(1, int(payload.get("epochs", 1)))
            total_b = max(1, int(payload.get("total_batches", 1)))
            resume_b = int(payload.get("resume_batch", 0))
            self._state["epoch"] = ep
            self._state["epochs"] = total_ep
            self._state["batch"] = resume_b
            self._state["total_batches"] = total_b
            if "step" in payload:
                self._state["step"] = int(payload["step"])
            # Per-epoch counters reset in the trainer: show an honest blank
            # slate for the new epoch instead of the previous epoch's totals.
            self._state["processed_samples"] = 0
            self._state["failed_audio"] = 0
            self._state["metrics"] = {}
            self._state["elapsed_sec"] = 0.0
            self._shown_audio_error = None
            self._rate_last_at = None
            self._rate_last_samples = None
            self._rate_last_batch = None
            self._epoch_progress.update(
                self._epoch_task,
                total=total_ep,
                completed=float(ep - 1) + (resume_b / total_b if total_b else 0.0),
                description=f"Epoch {ep}/{total_ep}",
            )
            self._batch_progress.update(self._batch_task, total=total_b, completed=resume_b, description="Batch")
            self._append_event(f"[cyan]Epoch {ep}/{total_ep}[/cyan] streaming batches…")
        elif event == "batch_end":
            self._state.update(payload)
            self._state["status"] = "running"
            b_idx = int(payload.get("batch", 0))
            total_b = max(b_idx, int(payload.get("total_batches", 1)))
            processed = int(payload.get("processed_samples", self._state.get("processed_samples", 0)) or 0)
            self._update_rates(b_idx, processed)
            self._batch_progress.update(self._batch_task, total=total_b, completed=b_idx, description="Batch")
            # Overall bar advances fractionally through the current epoch.
            self._epoch_progress.update(
                self._epoch_task,
                total=max(1, int(self._state.get("epochs", 1) or 1)),
                completed=min(
                    float(self._state.get("epochs", 1) or 1),
                    max(0, int(self._state.get("epoch", 1) or 1) - 1) + (b_idx / total_b if total_b else 0.0),
                ),
            )
            note = str(payload.get("last_audio_error") or "").strip()
            if note and note != self._shown_audio_error:
                self._shown_audio_error = note
                self._append_event(f"[yellow]Audio skip[/yellow] {_esc(note[:160])}")
            if not self._is_tty and (b_idx == 1 or b_idx % 5 == 0):
                m = payload.get("metrics") or {}
                rate_txt = (
                    f" · {_fmt_metric(self._samples_per_sec, '.1f')} samples/s"
                    if self._samples_per_sec is not None
                    else ""
                )
                self.console.print(
                    f"[dim]ep {self._state['epoch']}/{self._state['epochs']} · batch {b_idx}/{total_b}[/dim] "
                    f"loss={_fmt_metric(m.get('loss'))} · word_mae={_fmt_metric(m.get('word_mae_ms'), '.0f')}ms · "
                    f"syl_mae={_fmt_metric(m.get('syl_mae_ms'), '.0f')}ms · "
                    f"flow_mae={_fmt_metric(m.get('flow_mae_ms'), '.0f')}ms · "
                    f"step={int(payload.get('step', self._state.get('step', 0)) or 0)} · "
                    f"samples/ep={processed:,}{rate_txt} · "
                    f"vram={_fmt_metric(payload.get('vram_mb'), '.0f')}MB · "
                    f"temp={_fmt_bytes((payload.get('temp_lifecycle') or {}).get('current_temp_bytes', 0))}"
                )
        elif event == "epoch_end":
            # Whitelist: never let summary payloads overwrite internal dashboard keys.
            for key in (
                "epoch",
                "epochs",
                "step",
                "val",
                "best_val_loss",
                "vram_mb",
                "vram_peak_mb",
                "vram_total_mb",
            ):
                if key in payload:
                    self._state[key] = payload[key]
            ep = int(payload.get("epoch", 1))
            self._epoch_progress.update(self._epoch_task, completed=float(ep))
            tr = payload.get("train") or {}
            va = payload.get("val") or {}
            cur_loss: float | None = None
            try:
                cur_f = float(tr.get("loss")) if tr.get("loss") is not None else None
            except (TypeError, ValueError):
                cur_f = None
            if cur_f is not None and math.isfinite(cur_f):
                cur_loss = cur_f
            delta_txt = ""
            if cur_loss is not None and self._prev_epoch_train_loss is not None:
                delta = cur_loss - self._prev_epoch_train_loss
                if delta < 0:
                    delta_txt = f" · [green]▼{abs(delta):.4f}[/green] vs prev ep"
                elif delta > 0:
                    delta_txt = f" · [red]▲{delta:.4f}[/red] vs prev ep"
                else:
                    delta_txt = " · [dim]─0.0000[/dim] vs prev ep"
            if cur_loss is not None:
                self._prev_epoch_train_loss = cur_loss
            msg = (
                f"[green]Epoch {ep} done[/green] · train_loss={_fmt_metric(tr.get('loss'))}{delta_txt}"
                + (f" · val_loss={_fmt_metric(va.get('loss'))}" if va else " · val_loss=n/a (no val)")
            )
            self._append_event(msg)
            if not self._is_tty:
                self.console.print(msg)
        elif event == "train_end":
            self._state["status"] = "finished"
            best = payload.get("best_checkpoint")
            msg = f"[bold green]Finished[/bold green] best={_esc(best) if best else '(unknown)'}"
            self._append_event(msg)
            if not self._is_tty:
                self.console.print(msg)

        if self._live is not None:
            self._live.update(self._render(), refresh=True)

    def _render(self) -> Panel:
        s = self._state
        m = s.get("metrics") or {}
        va = s.get("val") or {}
        tl = s.get("temp_lifecycle") or {}
        try:
            width = int(self.console.width or 0)
        except Exception:
            width = 0
        self._sync_bar_widths(width)
        narrow = 0 < width < 88
        compact = 0 < width < 56

        def _num(value: Any) -> float:
            try:
                return float(value or 0)
            except (TypeError, ValueError):
                return 0.0

        # --- Header: side-by-side only when it cannot crop the run name. ---
        gpu_txt = f" · {_esc(s['gpu_name'])}" if s.get("gpu_name") else ""
        v_cur, v_peak, v_total = _num(s.get("vram_mb")), _num(s.get("vram_peak_mb")), _num(s.get("vram_total_mb"))
        if v_total > 0:
            v_color = "red" if v_cur / v_total >= 0.9 else "yellow" if v_cur / v_total >= 0.75 else "cyan"
            vram_txt = f"[cyan]VRAM[/cyan] [{v_color}]{v_cur:.0f}[/{v_color}]/{v_total:.0f} MB"
            if v_peak > v_cur:
                vram_txt += f" [dim](peak {v_peak:.0f}M)[/dim]"
        elif v_peak > 0 or v_cur > 0:
            vram_txt = f"[cyan]VRAM[/cyan] [cyan]{v_cur:.0f}[/cyan] MB [dim](peak {v_peak:.0f}M)[/dim]"
        else:
            vram_txt = "[dim]VRAM n/a[/dim]"
        left_hdr = (
            f"[bold bright_green]vey-lrc[/bold bright_green] · [bold]{_esc(s.get('run_name', ''))}[/bold] "
            f"({_num(s.get('params')) / 1e6:.1f}M)"
        )
        right_hdr = f"[cyan]{_esc(s.get('device', ''))}{gpu_txt}[/cyan] · {vram_txt}"
        if narrow:
            hdr: Any = Group(Text.from_markup(left_hdr), Text.from_markup(right_hdr))
        else:
            hdr_grid = Table.grid(expand=True)
            hdr_grid.add_column(ratio=1)
            hdr_grid.add_column(justify="right", no_wrap=True)
            hdr_grid.add_row(left_hdr, right_hdr)
            hdr = hdr_grid

        # --- Status line: state, elapsed, measured rate, this-epoch ETA. ---
        status = str(s.get("status") or "waiting")
        elapsed_txt = ""
        if self._run_started_at is not None:
            elapsed_txt = f" · elapsed {_fmt_duration(time.monotonic() - self._run_started_at)}"
        failed_audio = int(_num(s.get("failed_audio")))
        if status == "finished":
            status_line = f"[bold green]● finished[/bold green]{elapsed_txt}"
        elif status in ("failed", "interrupted"):
            label = "interrupted" if status == "interrupted" else "failed"
            status_line = f"[bold red]● {label}[/bold red]{elapsed_txt} — see Activity"
        elif status == "running":
            parts = f"[cyan]● running[/cyan]{elapsed_txt}"
            if self._samples_per_sec is not None:
                parts += f" · [bold]{self._samples_per_sec:.1f}[/bold] samples/s"
            else:
                parts += " · [dim]rate — (awaiting batches)[/dim]"
            remaining_b = int(_num(s.get("total_batches"))) - int(_num(s.get("batch")))
            if self._batches_per_sec and remaining_b > 0:
                parts += f" · ETA ~{_fmt_duration(remaining_b / self._batches_per_sec)} (this epoch)"
            if failed_audio:
                parts += f" · [yellow]audio failed {failed_audio}[/yellow]"
            status_line = parts
        else:
            status_line = "[dim]○ waiting for training to start[/dim]"

        # --- Metrics: full table wide, labelled pairs when it would crop. ---
        def _ms(key: str) -> str:
            if key not in m:
                return "-"
            txt = _fmt_metric(m.get(key), ".1f")
            return f"{txt} ms" if txt != "-" else "-"

        vals = {
            "train_loss": _fmt_metric(m.get("loss")),
            "val_loss": _fmt_metric(va.get("loss")) if "loss" in va else "n/a",
            "word_mae": _ms("word_mae_ms"),
            "syl_mae": _ms("syl_mae_ms"),
            "flow_mae": _ms("flow_mae_ms"),
            "lr": _fmt_metric(s.get("lr"), ".2e") if s.get("lr") else "-",
            "step": f"{int(_num(s.get('step'))):,}",
            "samples": f"{int(_num(s.get('processed_samples'))):,}",
        }
        if width == 0 or width >= 96:
            metrics_tbl = Table(box=box.SIMPLE_HEAVY, expand=True)
            for col in ("Step", "Train Loss", "Word MAE", "Syllable MAE", "Flow MAE", "LR", "Val Loss", "Samples/ep"):
                metrics_tbl.add_column(col, justify="right")
            metrics_tbl.add_row(
                vals["step"], vals["train_loss"], vals["word_mae"], vals["syl_mae"],
                vals["flow_mae"], vals["lr"], vals["val_loss"], vals["samples"],
            )
        elif compact:
            metrics_tbl = Table.grid(expand=True, padding=(0, 1))
            metrics_tbl.add_column(style="dim", no_wrap=True)
            metrics_tbl.add_column(justify="right")
            for label, key in (
                ("Train loss", "train_loss"), ("Val loss", "val_loss"), ("Step", "step"),
                ("Samples/ep", "samples"), ("Word MAE", "word_mae"), ("Syllable MAE", "syl_mae"),
                ("Flow MAE", "flow_mae"), ("LR", "lr"),
            ):
                metrics_tbl.add_row(label, vals[key])
        else:
            # Not expanded: keep each label glued to its value (expanding
            # would strand values at the far edges of equal-width columns).
            metrics_tbl = Table.grid(padding=(0, 1))
            for _ in range(4):
                metrics_tbl.add_column(style="dim", no_wrap=True)
                metrics_tbl.add_column(justify="right")
            for (lab1, key1), (lab2, key2) in (
                (("Train loss", "train_loss"), ("Val loss", "val_loss")),
                (("Step", "step"), ("Samples/ep", "samples")),
                (("Word MAE", "word_mae"), ("Syllable MAE", "syl_mae")),
                (("Flow MAE", "flow_mae"), ("LR", "lr")),
            ):
                metrics_tbl.add_row(lab1, vals[key1], lab2, vals[key2])

        # --- Loss breakdown grouped by role; honest placeholder pre-batch. ---
        loss_groups = (
            ("align", ("word_kl", "word_span_l1", "syl_loss", "flow_velocity")),
            ("audio", ("mel_denoise", "snr_mae_db", "vocal_presence", "bg_bce")),
            ("aux", ("moe_aux", "grad_norm")),
        )
        if not any(key in m for _, keys in loss_groups for key in keys):
            breakdown: Any = Text("Loss breakdown: awaiting first batch", style="dim")
        else:
            def _part(key: str) -> str:
                suffix = "dB" if key == "snr_mae_db" and _fmt_metric(m.get(key), ".3f") != "-" else ""
                return f"{key}={_fmt_metric(m.get(key), '.3f')}{suffix}"

            group_txts = [
                f"{name}: " + " · ".join(_part(k) for k in keys) for name, keys in loss_groups
            ]
            if narrow:
                breakdown = Group(*[Text(t, style="dim") for t in group_txts])
            else:
                breakdown = Text("  |  ".join(group_txts), style="dim")

        # --- Loader / temp: split at narrow widths instead of one long line. ---
        ckpt_n = int(_num(s.get("checkpoint_every_steps")))
        ckpt_txt = "off" if ckpt_n <= 0 else f"every {ckpt_n} steps"
        loader_line = (
            f"Loader: [cyan]{int(_num(s.get('loader_workers', 1)))} threads[/cyan] · "
            f"prefetch [cyan]{int(_num(s.get('prefetch_batches', 0)))}[/cyan] · ckpt [cyan]{ckpt_txt}[/cyan]"
            + (f" · [yellow]audio failed {failed_audio}[/yellow]" if failed_audio else "")
        )
        cur_bytes = int(_num(tl.get("current_temp_bytes")))
        fail_n = int(_num(tl.get("cleanup_failures_count")))
        fail_txt = f"[red]{fail_n}[/red]" if fail_n else str(fail_n)
        temp_color = "green" if cur_bytes == 0 else "yellow"
        temp_line = (
            f"Temp: +{int(_num(tl.get('temp_files_created')))} / -{int(_num(tl.get('temp_files_deleted')))} · "
            f"cleanup fail={fail_txt} · disk=[{temp_color}]{_fmt_bytes(cur_bytes)}[/{temp_color}]"
        )
        loader_block: Any = Group(Text.from_markup(loader_line), Text.from_markup(temp_line)) if narrow else Text.from_markup(f"{loader_line}  |  {temp_line}")
        events_txt = "\n".join(self._events) if self._events else "[dim]Waiting for first batch…[/dim]"

        body = Group(
            hdr,
            Text.from_markup(status_line),
            self._epoch_progress,
            self._batch_progress,
            metrics_tbl,
            breakdown,
            loader_block,
            Panel(events_txt, title="Activity", border_style="dim"),
        )
        return Panel(body, border_style="bright_green")


def run_interactive_train_wizard(
    layout: Layout,
    *,
    initial_config_path: Path | None = None,
    console: Console | None = None,
) -> tuple[TrainingJobConfig, Path | None, bool]:
    """Interactive terminal setup wizard ('CLI GUI') for training + TOML generation.

    Returns ``(job_config, saved_toml_path, should_start_training)``.
    """

    con = console or Console()
    if con.is_terminal:
        con.clear()

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    con.print(
        Panel.fit(
            f"[bold bright_green]vey-lrc Interactive Training Setup (CLI)[/bold bright_green]\n"
            f"Device: [cyan]{gpu_label}[/cyan] · Workspace: [dim]{layout.root}[/dim]",
            border_style="bright_green",
        )
    )

    if initial_config_path and initial_config_path.is_file():
        cfg = load_toml_config(initial_config_path)
        con.print(f"[green]Loaded existing TOML config:[/green] {initial_config_path}")
    else:
        preset = Prompt.ask(
            "Select starting preset",
            choices=["v7-clean", "v7-clean-large"],
            default="v7-clean",
            console=con,
        )
        cfg = TrainingJobConfig.default_for_layout(layout, preset=preset)

    con.print("\n[bold cyan]1. Dataset Paths[/bold cyan]")
    cfg.train_jsonl = Prompt.ask("train.jsonl path", default=cfg.train_jsonl, console=con).strip()
    val_in = Prompt.ask("val.jsonl path (blank to skip)", default=cfg.val_jsonl or "", console=con).strip()
    cfg.val_jsonl = val_in or None

    con.print("\n[bold cyan]2. Training & Per-Batch Audio Settings[/bold cyan]")
    cfg.train.run_name = Prompt.ask("Run name", default=cfg.train.run_name, console=con).strip()
    cfg.train.epochs = IntPrompt.ask("Epochs (use 1 for quick epoch run)", default=cfg.train.epochs, console=con)
    cfg.train.batch_size = IntPrompt.ask("Batch size (audio loaded per batch)", default=cfg.train.batch_size, console=con)
    cfg.train.grad_accum = IntPrompt.ask("Gradient accumulation steps", default=cfg.train.grad_accum, console=con)
    cap_default = cfg.train.max_batches_per_epoch or 0
    cap_in = IntPrompt.ask("Max batches per epoch (0 = full split)", default=cap_default, console=con)
    cfg.train.max_batches_per_epoch = cap_in if cap_in > 0 else None
    if cfg.train.max_batches_per_epoch and cfg.val_jsonl:
        val_cap_default = cfg.train.max_val_batches or max(1, math.ceil(cfg.train.max_batches_per_epoch / 4))
        val_cap = IntPrompt.ask("Max validation batches (0 = full val)", default=val_cap_default, console=con)
        cfg.train.max_val_batches = val_cap if val_cap > 0 else None

    cfg.train.max_window_seconds = FloatPrompt.ask("Max audio window (sec)", default=cfg.train.max_window_seconds, console=con)
    cfg.train.lr = FloatPrompt.ask("Learning rate", default=cfg.train.lr, console=con)
    cfg.train.loader_workers = IntPrompt.ask("Parallel audio loader threads", default=cfg.train.loader_workers, console=con)
    cfg.train.prefetch_batches = IntPrompt.ask("Background prefetch batches", default=cfg.train.prefetch_batches, console=con)
    cfg.train.checkpoint_every_steps = IntPrompt.ask(
        "Save checkpoint every N optimizer steps (0 = only per epoch)",
        default=cfg.train.checkpoint_every_steps,
        console=con,
    )
    cfg.train.auto_resume = Confirm.ask(
        "Auto-resume from the newest checkpoint of this run?",
        default=cfg.train.auto_resume,
        console=con,
    )
    cfg.train.device = Prompt.ask("Device", choices=["auto", "cuda", "cpu"], default=cfg.train.device, console=con)

    con.print("\n[bold cyan]3. Model Architecture[/bold cyan]")
    cfg.model.d_model = IntPrompt.ask("Hidden dimension d_model", default=cfg.model.d_model, console=con)
    cfg.model.conformer_layers = IntPrompt.ask("Conformer layers", default=cfg.model.conformer_layers, console=con)

    # Preview summary table before saving.
    summary = Table(title="Configured Training Job", box=box.ROUNDED)
    summary.add_column("Key", style="bold")
    summary.add_column("Value")
    summary.add_row("train_jsonl", cfg.train_jsonl)
    summary.add_row("val_jsonl", cfg.val_jsonl or "(none)")
    summary.add_row("epochs / batch / accum", f"{cfg.train.epochs} / {cfg.train.batch_size} / {cfg.train.grad_accum}")
    summary.add_row("max_batches_per_epoch", str(cfg.train.max_batches_per_epoch or "all"))
    summary.add_row(
        "checkpoints",
        f"every {cfg.train.checkpoint_every_steps} steps · auto_resume={cfg.train.auto_resume}",
    )
    summary.add_row("model", f"d_model={cfg.model.d_model}, conformer_layers={cfg.model.conformer_layers}")
    con.print(summary)

    saved_path: Path | None = None
    if Confirm.ask("Save configuration to TOML file?", default=True, console=con):
        default_toml = str(initial_config_path or (layout.root / "vey-lrc.toml"))
        out_str = Prompt.ask("TOML file path", default=default_toml, console=con).strip()
        saved_path = write_toml_config(cfg, Path(out_str))
        con.print(f"[green]Saved TOML config -> {saved_path}[/green]")

    start_now = Confirm.ask("Start training now with live CLI dashboard?", default=True, console=con)
    return cfg, saved_path, start_now
