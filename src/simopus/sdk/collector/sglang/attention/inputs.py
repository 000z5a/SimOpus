"""CPU-only physical dimensions shared by attention preparation and assessment."""

from simopus.sdk.collector.sglang.runtime.runtime_limits import required_kv_alloc_tokens

ATTENTION_PAGE_SIZE = 64


def attention_kv_layout(batch_size, total_len, page_size=ATTENTION_PAGE_SIZE):
    """Request stride and pool slots, excluding the native reserved zero page."""
    stride = required_kv_alloc_tokens(1, total_len, 0, page_size, is_prefill=True)
    return stride, max(page_size, batch_size * stride)
