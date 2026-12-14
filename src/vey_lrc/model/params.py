"""Parameter accounting for the (dense-only) model."""

from __future__ import annotations

from .network import VeyLrcAligner


def parameter_report(model: VeyLrcAligner) -> dict[str, object]:
    """Return total (= active, dense model) and per-module parameter counts."""

    groups: dict[str, int] = {}
    total = 0
    for name, module in model.named_children():
        count = sum(p.numel() for p in module.parameters())
        if count:
            groups[name] = int(count)
            total += int(count)

    return {
        "total_params": total,
        "active_params": total,
        "total_millions": round(total / 1e6, 2),
        "active_millions": round(total / 1e6, 2),
        "moe_layers": 0,
        "moe_expert_params": 0,
        "groups": dict(sorted(groups.items(), key=lambda kv: kv[1], reverse=True)),
    }


__all__ = ["parameter_report"]
