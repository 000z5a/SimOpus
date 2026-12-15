"""DeepSeek V4.1 Flash: the segments of its speculative (DSpark) worker call.

The text backbone is a causal language model whose target layers use compression
ratios 0, 1 and 2. It serves through a DSpark worker, and one worker call is nine
disjoint segments: four of a prefill call and five of a decode call. Each segment is a
node of the family graph and a row of the operation ``dsv41_dspark_segment_module``.
The shape of a node is the coordinates of its work
(:mod:`simopus.sdk.estimator.operations.compute.segment.cost`):

* a grid names a prefill work by ``B``, ``E`` and ``P`` and a decode work by ``B`` and
  ``G``, the tokens of a request before the step;
* a prepared forward gives the coordinates of its work and names the work, and a
  static forward names the work of its point
  (:mod:`simopus.sdk.estimator.models.umd.templates.deepseek_v41_segments`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.runtime.decode import DecodeExecutionProfile
from simopus.sdk.contracts.runtime.defaults import SERVING_RUNTIME_DEFAULTS
from simopus.sdk.contracts.runtime.extend import (
    ExtendExecutionProfile,
    ExtendRequestShape,
    bind_extend_runtime,
)
from simopus.sdk.estimator.models.model_config import (
    load_model_config,
    resolve_model_config_path,
)
from simopus.sdk.estimator.models.umd.description import (
    FamilySpec,
    ModelDescription,
    OpGraph,
    OpNode,
    register_family,
)
from simopus.sdk.perfdb.dspark_segment import KINDS

_RUNTIME_VARS = ("B", "E", "P", "G", "tp")
_TARGET_RATIOS = (0, 1, 2)
# A prepared forward is named by SGLang's ForwardMode; native work by its phase.
_PHASE_OF_FORWARD_MODE = {"EXTEND": "prefill", "DECODE": "decode"}
_OP = "dsv41_dspark_segment_module"
# The segments of a decode call that replay a captured graph.
_GRAPH_SEGMENTS = frozenset({"decode_proposal", "decode_target"})
# A decode step verifies, per request, the five tokens of a draft block and one more.
_VERIFY_LEN = 6


def _language_config(cfg: Mapping[str, Any], hf_id: str) -> dict[str, Any]:
    text = cfg.get("text_config")
    if not isinstance(text, Mapping):
        raise ValueError(f"{hf_id}: config.json has no text_config object")
    language = dict(text)
    quant = cfg.get("quantization_config")
    if "expert_dtype" not in language and isinstance(quant, Mapping):
        expert_dtype = quant.get("expert_dtype")
        if expert_dtype is not None:
            language["expert_dtype"] = expert_dtype
    return language


def build_deepseek_v41_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract V4.1 Flash language geometry from the nested HF config."""
    config_path = (
        Path(path)
        if path is not None
        else resolve_model_config_path(hf_id, config_dir=config_dir)
    )
    cfg = load_model_config(hf_id, path=config_path)
    language = _language_config(cfg, hf_id)
    num_layers = int(language["num_hidden_layers"])
    source_ratios = tuple(int(value) for value in language["compress_ratios"])
    if len(source_ratios) < num_layers:
        raise ValueError(
            f"{hf_id}: compress_ratios has {len(source_ratios)} entries; "
            f"requires at least {num_layers}"
        )
    target_ratios = source_ratios[:num_layers]
    unsupported = sorted(set(target_ratios) - set(_TARGET_RATIOS))
    if unsupported:
        raise ValueError(
            f"{hf_id}: target layers contain unsupported compression ratios {unsupported}"
        )
    ratio_ids = {
        ratio: tuple(
            index for index, value in enumerate(target_ratios) if value == ratio
        )
        for ratio in _TARGET_RATIOS
    }
    return {
        "name": hf_id.split("/")[-1].lower(),
        "num_layers": num_layers,
        "hidden_size": int(language["hidden_size"]),
        "vocab_size": int(language["vocab_size"]),
        "num_attention_heads": int(language["num_attention_heads"]),
        "num_key_value_heads": int(language["num_key_value_heads"]),
        "head_dim": int(language["head_dim"]),
        "q_lora_rank": int(language["q_lora_rank"]),
        "o_lora_rank": int(language["o_lora_rank"]),
        "o_groups": int(language["o_groups"]),
        "qk_rope_head_dim": int(language["qk_rope_head_dim"]),
        "index_n_heads": int(language["index_n_heads"]),
        "index_head_dim": int(language["index_head_dim"]),
        "index_topk": int(language["index_topk"]),
        "candidate_span": int(language["candidate_topk_blocks"])
        * int(language["candidate_block_size"]),
        "num_experts": int(language["n_routed_experts"]),
        "num_shared_experts": int(language.get("n_shared_experts", 1)),
        "num_experts_per_tok": int(language["num_experts_per_tok"]),
        "moe_intermediate_size": int(language["moe_intermediate_size"]),
        "expert_dtype": str(language["expert_dtype"]),
        "weight_block_size": tuple(
            int(value) for value in cfg["quantization_config"]["weight_block_size"]
        ),
        "max_position_embeddings": int(language["max_position_embeddings"]),
        "sliding_window": int(language["sliding_window"]),
        "hc_mult": int(language["hc_mult"]),
        "hc_sinkhorn_iters": int(language["hc_sinkhorn_iters"]),
        "num_nextn_predict_layers": int(language.get("num_nextn_predict_layers", 0)),
        "dspark_block_size": int(language["dspark_block_size"]),
        "dspark_num_experts": int(language["dspark_n_routed_experts"]),
        "dspark_num_experts_per_tok": int(language["dspark_num_experts_per_tok"]),
        "dspark_markov_rank": int(language["dspark_markov_rank"]),
        "compression_ratios_source": source_ratios,
        "compression_ratios_target": target_ratios,
        "ratio_0_layer_ids": ratio_ids[0],
        "ratio_1_layer_ids": ratio_ids[1],
        "ratio_2_layer_ids": ratio_ids[2],
        "num_ratio_0_layers": len(ratio_ids[0]),
        "num_ratio_1_layers": len(ratio_ids[1]),
        "num_ratio_2_layers": len(ratio_ids[2]),
        "kv_source_layer_ids": tuple(
            int(value) for value in language["kv_source_layer_ids"]
        ),
        "index_source_layer_ids": tuple(
            int(value) for value in language["index_source_layer_ids"]
        ),
        "candidate_source_layer_id": int(language["candidate_source_layer_id"]),
        "engram_layer_ids": tuple(int(value) for value in language["engram_layer_ids"]),
        "engram_max_ngram_size": int(language["engram_max_ngram_size"]),
        "engram_n_heads": int(language["engram_n_heads"]),
        "engram_head_dim": int(language["engram_head_dim"]),
        "dspark_target_layer_ids": tuple(
            int(value) for value in language["dspark_target_layer_ids"]
        ),
    }


def segment_node(kind: str) -> OpNode:
    """Return the node of one worker segment; its shape is the coordinates of the work.

    Example:
        ``segment_node("decode_target").shape["prefix_len"]`` -> ``"G"``
    """
    decode = kind in KINDS["decode"]
    shape: dict[str, Any] = {
        "model_path": "model_path",
        "segment_kind": ["lit", kind],
        "exec_mode": ["lit", "cuda_graph" if kind in _GRAPH_SEGMENTS else "eager"],
        "tp_size": "tp",
        "phase": ["lit", "decode" if decode else "prefill"],
        "batch_size": "B",
        "prefix_len": "G" if decode else "P",
        "num_tokens": ["mul", "B", _VERIFY_LEN] if decode else "T",
    }
    if decode:
        shape["target_attention_variant"] = "target_attention_variant"
    return OpNode(kind, _OP, shape)


def build_deepseek_v41_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    """Declare the nine segments of a worker call: a call is the sum of its segments."""
    prefill = tuple(segment_node(kind) for kind in KINDS["prefill"])
    decode = tuple(segment_node(kind) for kind in KINDS["decode"])
    return OpGraph(
        prefill=prefill,
        decode=decode,
        layer_repeat={"all": 1},
        prefill_composition=["sum", *(["node", node.id] for node in prefill)],
        decode_composition=["sum", *(["node", node.id] for node in decode)],
    )


def bind_deepseek_v41_runtime(
    geometry: Mapping[str, Any], point: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind the point of a prepared forward, a point of a grid, or a static point.

    A prefill point gives ``B``, ``E`` and ``P``. A decode point gives ``B`` and ``G``
    and may name the attention variant of the target graph; otherwise it is the variant
    of a request that can end with this step: unfiltered while the request stays within
    the candidate span. A static point also brings the ``native_segment_assets`` of its
    model and names its work from them
    (:func:`~simopus.sdk.estimator.models.umd.templates.deepseek_v41_segments.static_native_work`).
    """
    if geometry.get("native_segment_module_runtime"):
        if dict(point) != geometry["native_segment_module_runtime"]:
            raise ValueError("prepared native segment runtime changed")
        return {**geometry, **point}
    point = dict(point)
    assets = point.pop("native_segment_assets", None)
    # The static facade reads the precision names of a point; no segment has one.
    env = {**SERVING_RUNTIME_DEFAULTS, **geometry, **bind_extend_runtime(point)}
    if "G" in point and "target_attention_variant" not in point:
        within = int(point["G"]) + 2 * _VERIFY_LEN <= int(geometry["candidate_span"])
        env["target_attention_variant"] = (
            "candidate_unfiltered" if within else "candidate_filtered"
        )
    if assets is not None:
        from simopus.sdk.estimator.models.umd.templates.deepseek_v41_segments import (
            static_native_work,
        )

        env["native_work"] = static_native_work(assets, env)
    return env


def prepare_deepseek_v41_forward(
    description: ModelDescription,
    forward_mode: str,
    requests: tuple[ExtendRequestShape, ...],
    execution_profile: ExtendExecutionProfile | DecodeExecutionProfile,
    runtime: Mapping[str, Any],
) -> tuple[ModelDescription, dict[str, Any]]:
    """Declare source-owned native work; never compute a speedup."""
    if "native_segment_stage" in runtime:
        from simopus.sdk.estimator.operations.compute.segment.assets import (
            NativeSegmentAssetsError,
        )
        from simopus.sdk.estimator.models.umd.templates.deepseek_v41_segments import (
            prepare_native_segment_stage,
        )

        try:
            return prepare_native_segment_stage(
                description, forward_mode, requests, execution_profile, runtime
            )
        except NativeSegmentAssetsError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise NativeSegmentAssetsError(
                "invalid_execution_profile", str(error)
            ) from error
    raise ValueError(
        "a prepared DeepSeek V4.1 forward names its worker segment in "
        "runtime['native_segment_stage']"
    )


register_family(
    "DEEPSEEKV41",
    FamilySpec(
        runtime_vars=_RUNTIME_VARS,
        build_geometry=build_deepseek_v41_geometry,
        build_op_graph=build_deepseek_v41_op_graph,
        bind_runtime=bind_deepseek_v41_runtime,
        prepare_forward=prepare_deepseek_v41_forward,
        # A segment names its execution mode; the plan of a point needs a default.
        runtime_defaults={"exec_mode": "eager"},
        prefix_extend_models=frozenset({"deepseek-ai/DeepSeek-V4.1-Flash"}),
    ),
)
