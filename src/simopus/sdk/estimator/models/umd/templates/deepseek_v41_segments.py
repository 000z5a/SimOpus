"""One source-ordered native segment graph for planning and SDK evaluation."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
from threading import RLock

from simopus.sdk.estimator.models.umd import description as _description
from simopus.sdk.estimator.models.umd.templates import (
    deepseek_v41 as _geometry_template,
)
from simopus.sdk.estimator.models.umd.description import (
    OpGraph,
    build_model_description,
    validate_op_graph,
)
from simopus.sdk.perfdb.dspark_segment import (
    ARCHITECTURE,
    KINDS,
    MODEL,
    OP,
    NativeSegmentQuery,
)
from simopus.sdk.estimator.operations.compute.segment.cost import work_of

_PHASES = {
    "prefill_preamble": "worker_preamble",
    "prefill_target": "target_prefill",
    "prefill_draft_kv": "draft_kv_inject",
    "prefill_tail": "worker_tail",
    "decode_preamble": "worker_preamble",
    "decode_proposal": "proposal",
    "decode_target": "target_verify",
    "decode_accept_commit": "accept_commit_publication",
    "decode_tail": "worker_tail",
}

_MAX_CACHED_BASE_CONFIG_BYTES = 1024 * 1024

# This cache contains model/config facts only. Request geometry, execution
# profile, branch, allocation, segment graph and runtime evidence stay per-call.
_BASE_BUILDER = build_model_description
_BASE_FAMILY = _description.resolve_family(ARCHITECTURE)
_BASE_FAMILY_SPEC = _description.family_spec(_BASE_FAMILY)
_BASE_DEPENDENCIES = (
    _description.load_model_config,
    _description.resolve_model_config_path,
    _description.resolve_family,
    _description.family_spec,
    _description.validate_op_graph,
    _geometry_template.load_model_config,
    _geometry_template.resolve_model_config_path,
)
_BASE_DESCRIPTIONS = OrderedDict()
_BASE_DESCRIPTION_LOCK = RLock()


def _deeply_immutable_builtin(value):
    if type(value) in (type(None), bool, int, float, str, bytes):
        return True
    return type(value) is tuple and all(
        _deeply_immutable_builtin(item) for item in value
    )


def _shallow_copy_is_isolated(value):
    return type(value) is dict and all(
        type(key) is str and _deeply_immutable_builtin(item)
        for key, item in value.items()
    )


def _native_base_description():
    # Extensions and instrumented builders retain the original behavior. In
    # particular, register_family supports overwrite/reload; never retain an
    # old family implementation after its registration changes.
    current_dependencies = (
        _description.load_model_config,
        _description.resolve_model_config_path,
        _description.resolve_family,
        _description.family_spec,
        _description.validate_op_graph,
        _geometry_template.load_model_config,
        _geometry_template.resolve_model_config_path,
    )
    if (
        build_model_description is not _BASE_BUILDER
        or _description.build_model_description is not _BASE_BUILDER
        or any(
            current is not original
            for current, original in zip(
                current_dependencies, _BASE_DEPENDENCIES, strict=True
            )
        )
    ):
        return build_model_description(MODEL, backend="sglang")
    try:
        standard_family = (
            _description.resolve_family(ARCHITECTURE) == _BASE_FAMILY
            and _description.family_spec(_BASE_FAMILY) is _BASE_FAMILY_SPEC
        )
    except (KeyError, ValueError):
        standard_family = False
    if not standard_family:
        return build_model_description(MODEL, backend="sglang")

    path = _description.resolve_model_config_path(MODEL)
    config_bytes = path.read_bytes()
    if len(config_bytes) > _MAX_CACHED_BASE_CONFIG_BYTES:
        return build_model_description(MODEL, backend="sglang")
    # Read the content on every call: path/stat equality alone is insufficient
    # when a versioned model config is replaced or an override changes.
    key = (MODEL, "sglang", str(path), config_bytes)
    with _BASE_DESCRIPTION_LOCK:
        cached = _BASE_DESCRIPTIONS.get(key)
        if cached is None:
            description = build_model_description(MODEL, backend="sglang", path=path)
            if path.read_bytes() != config_bytes:
                # A concurrent source replacement must not poison the cache.
                return description
            # The original graph is fully validated by the existing builder;
            # native preparation immediately replaces it, so do not retain it.
            description = replace(description, op_graph=None)
            cached = (
                description,
                _shallow_copy_is_isolated(description.geometry),
                _shallow_copy_is_isolated(description.extra),
            )
            _BASE_DESCRIPTIONS[key] = cached
            if len(_BASE_DESCRIPTIONS) > 4:
                _BASE_DESCRIPTIONS.popitem(last=False)
        else:
            _BASE_DESCRIPTIONS.move_to_end(key)
        description, immutable_geometry, immutable_extra = cached
        # Classify exact builtin immutable trees only once per cache entry.
        # deepcopy returns these same immutable values after traversing them;
        # copying the outer dictionary therefore preserves all value types and
        # mutation isolation. Mutable/custom values retain the original copy.
        return replace(
            description,
            geometry=(
                dict(description.geometry)
                if immutable_geometry
                else deepcopy(description.geometry)
            ),
            extra=(
                dict(description.extra)
                if immutable_extra
                else deepcopy(description.extra)
            ),
        )


def prepare_native_segment_modules(
    queries: tuple[NativeSegmentQuery, ...], *, description=None
):
    """Prepare explicit segments, preserving missing scope and every causal input.

    A complete partition describes GPU worker work only. It does not supply
    token progress, scheduling, timing qualification or end-to-end coverage.
    """
    if (
        type(queries) is not tuple
        or not queries
        or any(type(q) is not NativeSegmentQuery for q in queries)
    ):
        raise ValueError("native segment preparation requires typed ordered queries")
    first = queries[0]
    phase = first.native_input.phase
    kinds = tuple(q.segment_kind for q in queries)
    expected = KINDS[phase]
    if (
        len(set(kinds)) != len(kinds)
        or tuple(k for k in expected if k in kinds) != kinds
        or any(q.module_variant != first.module_variant for q in queries)
    ):
        raise ValueError("native segments require common work and source order")
    description = _native_base_description() if description is None else description
    if description.architecture != ARCHITECTURE or any(
        r.prefix_len + r.extend_len > description.geometry["max_position_embeddings"]
        for r in first.native_input.requests
    ):
        raise ValueError("native segment work exceeds the pinned model context")
    # The nodes of the family graph for these segments. The point gives the
    # coordinates of the work, as a point of a grid does, and names the work.
    nodes = tuple(_geometry_template.segment_node(kind) for kind in kinds)
    work = work_of(first)
    point = {
        "B": work.batch_size,
        "tp": work.tp_size,
        "native_work": first.module_variant,
    }
    if phase == "prefill":
        point.update(P=work.representative_prefix_len, T=work.total_extend_tokens)
    else:
        point.update(
            G=work.representative_prefix_len,
            target_attention_variant=work.target_attention_variant,
        )
    expression = ["sum", *[["node", n.id] for n in nodes]]
    graph = OpGraph(
        prefill=nodes if phase == "prefill" else (),
        decode=nodes if phase == "decode" else (),
        layer_repeat={"all": 1},
        prefill_composition=expression if phase == "prefill" else ["sum"],
        decode_composition=expression if phase == "decode" else ["sum"],
    )
    validate_op_graph(graph)
    return replace(
        description,
        op_graph=graph,
        geometry={**description.geometry, "native_segment_module_runtime": dict(point)},
        extra={
            **description.extra,
            "modeled_scope": "module" if len(nodes) == 1 else "module_composition",
            "module_operation": OP,
            "native_worker_phase": phase,
            "unmodeled_worker_segments": [k for k in expected if k not in kinds],
            "complete_worker_partition": kinds == expected,
            "token_progress_modeled": False,
        },
    ), point


def prepare_native_dspark_phase(
    *,
    query: NativeSegmentQuery,
    phase: str,
    description=None,
):
    """Bind one complete source segment to a logical worker phase.

    The typed query already contains prospective work. This wrapper does not
    derive reference CPU state, supply a cost or model token progress. Consumers
    still verify source policy and every applicable phase.
    """
    if (
        type(query) is not NativeSegmentQuery
        or type(phase) is not str
        or _PHASES[query.segment_kind] != phase
    ):
        raise ValueError("native segment does not own the requested worker phase")
    description, point = prepare_native_segment_modules(
        (query,), description=description
    )
    description = replace(
        description,
        extra={**description.extra, "complete_dspark_worker_phase": phase},
    )
    return description, point, query.native_input.phase


def static_native_work(assets, env):
    """Return the work of a static point of the family graph, as a prepared forward names it.

    The point is a batch of equal requests: ``B`` requests of prefix ``P`` and ``E`` new
    tokens for a prefill chunk, ``B`` requests of ``G`` tokens for a decode step. They
    have the sampling settings of the stored rows of the phase and no output budget left,
    so a decode step replays the attention variant a point of a grid has. A decode step
    finds the proposal buffer ready and has no CPU mirror of the sequence lengths. The
    capture profile and the source policy are those of ``assets``.

    Example:
        ``static_native_work(assets, {"B": 2, "G": 4352})`` -> the ``module_variant`` of
        a decode step of two requests of 4352 tokens
    """
    from simopus.sdk.contracts.runtime.extend import ExtendRequestShape
    from simopus.sdk.estimator.operations.compute.segment.projection import (
        project_native_segment_query,
    )
    from simopus.sdk.perfdb.dspark import segments_sampling

    decode = "G" in env
    phase = "decode" if decode else "prefill"
    batch = env["B"]
    prefix_len, extend_len = (
        (env["G"], _geometry_template._VERIFY_LEN) if decode else (env["P"], env["E"])
    )
    # The prompt of a request: its tokens before a decode step, after a prefill chunk.
    input_len = prefix_len if decode else prefix_len + extend_len
    return project_native_segment_query(
        segment_kind=KINDS[phase][0],
        source_policy=assets.source_policy,
        capture_profile=assets.capture_profile,
        phase=phase,
        request_work=(ExtendRequestShape(prefix_len=prefix_len, extend_len=extend_len),)
        * batch,
        normalized_sampling=({**segments_sampling(phase), "max_new_tokens": 0},)
        * batch,
        request_metadata=((input_len, False, False, False),) * batch,
        seq_lens_cpu=None if decode else (input_len,) * batch,
        nxt_kv_lens_cpu=None,
        buffer_capacity=batch if decode else None,
        buffer_device_matches=True if decode else None,
    ).module_variant


def prepare_native_segment_stage(
    description, forward_mode, requests, execution_profile, runtime
):
    """Pure family projection of one source-owned segment from causal inputs.

    The same runtime descriptor drives concrete collection and SDK prediction.
    Assets were verified at initialization; this callback performs no file I/O.
    """
    from simopus.sdk.estimator.operations.compute.segment.assets import (
        NativeSegmentAssets,
        NativeSegmentAssetsError,
    )
    from simopus.sdk.estimator.operations.compute.segment.projection import (
        project_native_segment_query,
    )

    assets = description.extra.get("_native_segment_assets")
    if (
        type(assets) is not NativeSegmentAssets
        or execution_profile != assets.capture_profile
    ):
        raise NativeSegmentAssetsError(
            "invalid_execution_profile",
            "native stage requires its initialized original capture profile",
        )
    fields = {
        "phase",
        "normalized_sampling",
        "request_metadata",
        "seq_lens_cpu",
        "nxt_kv_lens_cpu",
        "buffer_capacity",
        "buffer_device_matches",
    }
    if (
        set(runtime) != {"native_segment_stage"}
        or type(runtime["native_segment_stage"]) is not dict
        or set(runtime["native_segment_stage"]) != fields
    ):
        raise NativeSegmentAssetsError(
            "invalid_execution_profile",
            "native stage requires its exact causal runtime fields",
        )
    work = runtime["native_segment_stage"]
    phase = _geometry_template._PHASE_OF_FORWARD_MODE[forward_mode]
    kinds = [kind for kind in KINDS[phase] if _PHASES[kind] == work["phase"]]
    if len(kinds) != 1:
        raise NativeSegmentAssetsError(
            "invalid_execution_profile",
            "native stage does not belong to the requested worker mode",
        )

    def ordered(value, label):
        if type(value) not in (list, tuple):
            raise NativeSegmentAssetsError(
                "invalid_execution_profile", f"native stage {label} must be ordered"
            )
        return tuple(value)

    mirrors = {
        key: None if work[key] is None else ordered(work[key], key)
        for key in ("seq_lens_cpu", "nxt_kv_lens_cpu")
    }
    query = project_native_segment_query(
        segment_kind=kinds[0],
        source_policy=assets.source_policy,
        capture_profile=assets.capture_profile,
        phase=phase,
        request_work=requests,
        normalized_sampling=ordered(work["normalized_sampling"], "normalized_sampling"),
        request_metadata=tuple(
            ordered(row, "request_metadata row")
            for row in ordered(work["request_metadata"], "request_metadata")
        ),
        **mirrors,
        buffer_capacity=work["buffer_capacity"],
        buffer_device_matches=work["buffer_device_matches"],
    )
    prepared, point, _ = prepare_native_dspark_phase(
        query=query,
        phase=work["phase"],
        description=description,
    )
    # The source handle is initialization context, never persisted UMD work.
    prepared = replace(
        prepared,
        extra={
            key: value
            for key, value in prepared.extra.items()
            if key != "_native_segment_assets"
        },
    )
    return prepared, point
