"""Transient SGLang layouts shared by planning, runtime binding and summaries."""

from __future__ import annotations

from dataclasses import dataclass

from simopus.schema import UnsupportedParallelLayoutError
from simopus.sdk.contracts.runtime.contract import require_positive_int


@dataclass(frozen=True, slots=True)
class SglangParallelLayout:
    attention_tp: int
    attention_dp: int
    moe_tp_size: int
    moe_ep_size: int
    pp_size: int

    @property
    def gpu_count(self) -> int:
        # Preserve explicit wider MoE worlds and historical logical EP estimates.
        return (
            max(
                self.attention_tp * self.attention_dp,
                self.moe_tp_size * self.moe_ep_size,
            )
            * self.pp_size
        )

    def require_shared_world(self) -> None:
        """Apply the existing MoE family constraint, not a new global admission rule."""
        if self.attention_tp * self.attention_dp != self.moe_tp_size * self.moe_ep_size:
            raise ValueError(
                f"tp_size ({self.attention_tp}) * attention_dp ({self.attention_dp}) must equal "
                f"moe_tp_size ({self.moe_tp_size}) * moe_ep_size ({self.moe_ep_size})"
            )


def resolve_sglang_parallel_layout(
    *,
    attention_tp: int,
    attention_dp_size: int = 1,
    ep_size: int = 1,
    moe_tp_override: int | None = None,
    pp_size: int = 1,
) -> SglangParallelLayout:
    for name, value in (
        ("attention_tp", attention_tp),
        ("attention_dp_size", attention_dp_size),
        ("ep_size", ep_size),
        ("pp_size", pp_size),
    ):
        require_positive_int(name, value)
    width = attention_tp * attention_dp_size
    if moe_tp_override is not None:
        require_positive_int("moe_tp_override", moe_tp_override)
        moe_tp_size = moe_tp_override
    elif width % ep_size == 0:
        moe_tp_size = width // ep_size
    elif width == 1:
        moe_tp_size = 1  # Retained logical tp=1/ep>1 estimates, not a serving claim.
    else:
        raise UnsupportedParallelLayoutError(
            f"attention_tp ({width}) must be divisible by ep_size ({ep_size}) "
            "for SGLang hybrid MoE, or pass an explicit moe_tp_size override."
        )
    moe_width = moe_tp_size * ep_size
    if attention_dp_size == 1 and moe_width % attention_tp == 0:
        attention_dp_size = moe_width // attention_tp
    return SglangParallelLayout(
        attention_tp, attention_dp_size, moe_tp_size, ep_size, pp_size
    )


def resolve_sglang_moe_tp_size(
    *, attention_tp: int, ep_size: int, moe_tp_override: int | None = None
) -> int:
    """Resolve MoE TP from total attention width (the existing public call)."""
    return resolve_sglang_parallel_layout(
        attention_tp=attention_tp, ep_size=ep_size, moe_tp_override=moe_tp_override
    ).moe_tp_size


def resolve_sglang_moe_parallel(
    *, attention_tp: int, ep_size: int, moe_tp_override: int | None = None
) -> tuple[int, int]:
    return resolve_sglang_moe_tp_size(
        attention_tp=attention_tp, ep_size=ep_size, moe_tp_override=moe_tp_override
    ), ep_size


def sglang_world_size(
    *,
    attention_tp: int,
    ep_size: int,
    moe_tp_override: int | None = None,
    pp_size: int = 1,
) -> int:
    """GPUs per replica, retaining the existing total-attention-width API."""
    return resolve_sglang_parallel_layout(
        attention_tp=attention_tp,
        ep_size=ep_size,
        moe_tp_override=moe_tp_override,
        pp_size=pp_size,
    ).gpu_count
