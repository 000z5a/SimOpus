# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by SimOpus for rank-zero probes across SGLang topology APIs.

"""Single-process patch of SGLang MoE TP/EP helpers for collector benchmarks.

A collector process times rank-0 MoE without ``torch.distributed`` initialized, so
the SGLang tensor/expert-parallel world-size + rank helpers must be stubbed. Shared
by the fp8-block aiter MoE bench (``moe_aiter_bench``).
"""

from __future__ import annotations

import sglang.srt.layers.moe.fused_moe_triton.layer as _moe_layer_mod
import sglang.srt.layers.moe.token_dispatcher.standard as _std_dispatch_mod

try:
    import sglang.srt.layers.quantization.mxfp4 as _mxfp4_mod
except ImportError:
    _mxfp4_mod = None


def patch_single_process_moe_parallel(*, moe_tp_size: int, moe_ep_size: int) -> None:
    """Patch SGLang distributed helpers so a collector process can time rank-0 MoE."""
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (moe_tp_size, moe_ep_size)
    ):
        raise ValueError("MoE TP and EP sizes must be positive integers")
    modules = [_moe_layer_mod, _std_dispatch_mod]
    if _mxfp4_mod is not None:
        modules.append(_mxfp4_mod)
    for module in modules:
        if hasattr(module, "get_tp_group"):
            module.get_tp_group = lambda: None
        if hasattr(module, "is_allocation_symmetric"):
            module.is_allocation_symmetric = lambda: False
    for module in (_moe_layer_mod, _std_dispatch_mod):
        module.get_moe_expert_parallel_world_size = lambda: moe_ep_size
        module.get_moe_expert_parallel_rank = lambda: 0
    _moe_layer_mod.get_moe_tensor_parallel_world_size = lambda: moe_tp_size
    _moe_layer_mod.get_moe_tensor_parallel_rank = lambda: 0
    _moe_layer_mod.create_kt_config_from_server_args = lambda server_args, layer_id: (
        None
    )

    # SGLang 0.5.14 routes these reads through a structured runtime context
    # instead of the module-level imports patched above.
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        # The native topology factors total TP into MoE TP * EP * DP.
        # These are local rank-zero operator probes, without MoE/attention DP
        # or CP. State the complete layout so native public validation can run.
        total_tp_size = moe_tp_size * moe_ep_size
        values = {
            "tp_size": total_tp_size,
            "tp_rank": 0,
            # Native FusedMoE evaluates this handle even when its symmetric
            # memory context is disabled. This probe has no process group.
            "tp_group": None,
            "attn_tp_size": total_tp_size,
            "attn_tp_rank": 0,
            "attn_dp_size": 1,
            "attn_dp_rank": 0,
            "attn_cp_size": 1,
            "attn_cp_rank": 0,
            "moe_ep_size": moe_ep_size,
            "moe_ep_rank": 0,
            "moe_dp_size": 1,
            "moe_dp_rank": 0,
            "moe_tp_size": moe_tp_size,
            "moe_tp_rank": 0,
        }
        override = getattr(parallel, "override_permanently", None)
        if callable(override):
            override(**values)
        else:
            overrides = getattr(parallel, "_overrides", None)
            if not isinstance(overrides, dict):
                raise RuntimeError("SGLang has no supported MoE topology override API")
            overrides.update(values)
    except ImportError:
        pass

    # Fp8MoEMethod.create_weights (block quant) queries global TP world size via a
    # module-level import; collectors run without torch.distributed initialized.
    try:
        import sglang.srt.distributed as _dist_mod
        import sglang.srt.layers.quantization.fp8 as _fp8_mod

        _fp8_mod.get_tensor_model_parallel_world_size = lambda: moe_tp_size
        if hasattr(_dist_mod, "get_tensor_model_parallel_world_size"):
            _dist_mod.get_tensor_model_parallel_world_size = lambda: moe_tp_size
    except ImportError:
        pass
