"""DeepSeek V4 unified-cache payload accounting for PD handoff."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

DSV4_REQUIRED_PAYLOADS = frozenset(
    {
        "c4_kv",
        "c4_indexer",
        "c128_kv",
        "swa_ring",
        "c4_state",
        "c128_state",
    }
)


@dataclass(frozen=True, slots=True)
class DSV4CacheTransferConfig:
    """Frozen SGLang 0.5.17 ROCm unified-cache transfer layout."""

    page_size: int = 256
    sliding_window: int = 128
    c4_layers: int = 30
    c128_layers: int = 31
    head_dim: int = 512
    index_head_dim: int = 128
    element_bytes: int = 2
    c4_state_ring_size: int = 8
    c128_state_ring_size: int = 128
    payloads: frozenset[str] = DSV4_REQUIRED_PAYLOADS

    def __post_init__(self) -> None:
        for name in (
            "page_size",
            "sliding_window",
            "c4_layers",
            "c128_layers",
            "head_dim",
            "index_head_dim",
            "element_bytes",
            "c4_state_ring_size",
            "c128_state_ring_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.page_size % 128:
            raise ValueError("DeepSeek V4 page_size must be divisible by 128")
        if self.c4_state_ring_size != 8 or self.c128_state_ring_size != 128:
            raise ValueError(
                "DeepSeek V4 ROCm baseline requires c4/c128 state rings 8/128"
            )
        actual = frozenset(self.payloads)
        if actual != DSV4_REQUIRED_PAYLOADS:
            missing = sorted(DSV4_REQUIRED_PAYLOADS - actual)
            unknown = sorted(actual - DSV4_REQUIRED_PAYLOADS)
            raise ValueError(
                f"DeepSeek V4 transfer payloads mismatch: missing={missing}, unknown={unknown}"
            )


@dataclass(frozen=True, slots=True)
class DSV4TransferBytes:
    c4_kv: int
    c4_indexer: int
    c128_kv: int
    swa_ring: int
    c4_state: int
    c128_state: int

    @property
    def total(self) -> int:
        return sum(
            (
                self.c4_kv,
                self.c4_indexer,
                self.c128_kv,
                self.swa_ring,
                self.c4_state,
                self.c128_state,
            )
        )


def dsv4_transfer_bytes(
    *, batch_size: int, isl: int, config: DSV4CacheTransferConfig
) -> DSV4TransferBytes:
    """Compute bytes for actual request pages, SWA slots, and request-state items."""
    if batch_size < 1 or isl < 1:
        return DSV4TransferBytes(0, 0, 0, 0, 0, 0)
    logical_pages = batch_size * ceil(isl / config.page_size)
    swa_slots = batch_size * min(isl, config.sliding_window)
    row_bytes = config.head_dim * config.element_bytes

    c4_rows_per_page = config.page_size // 4
    c128_rows_per_page = config.page_size // 128
    c4_kv = logical_pages * config.c4_layers * c4_rows_per_page * row_bytes
    c128_kv = logical_pages * config.c128_layers * c128_rows_per_page * row_bytes
    c4_indexer = (
        logical_pages
        * config.c4_layers
        * c4_rows_per_page
        * (config.index_head_dim + 4)
    )
    swa_ring = swa_slots * (config.c4_layers + config.c128_layers) * row_bytes

    c4_attention_state = (
        4 * config.head_dim * config.element_bytes * config.c4_state_ring_size
    )
    c4_indexer_state = (
        4 * config.index_head_dim * config.element_bytes * config.c4_state_ring_size
    )
    c4_state = batch_size * config.c4_layers * (c4_attention_state + c4_indexer_state)
    c128_state = (
        batch_size
        * config.c128_layers
        * 2
        * config.head_dim
        * config.element_bytes
        * config.c128_state_ring_size
    )
    return DSV4TransferBytes(
        c4_kv=c4_kv,
        c4_indexer=c4_indexer,
        c128_kv=c128_kv,
        swa_ring=swa_ring,
        c4_state=c4_state,
        c128_state=c128_state,
    )
