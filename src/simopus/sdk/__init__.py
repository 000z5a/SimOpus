"""SimOpus SDK.

Collector owns collection of measurements, PerfDB owns stored facts and lookup, and
Estimator owns model work, costs and resource estimates. Shared records live in
contracts. External callers use this lazy facade rather than component paths.
"""

from importlib import import_module

_EXPORT_GROUPS = {
    "simopus.sdk.contracts.runtime.parallelism": ("SglangParallelLayout",),
    "simopus.sdk.estimator.operations.fallback_summary": (
        "configure_process_fallback_summary",
    ),
    "simopus.sdk.contracts.benchmark": (
        "AGGREGATIONS",
        "FrameworkIdentity",
        "METRICS_SCHEMA_VERSION",
        "ModelIdentity",
        "POINT_RESOLUTIONS",
        "POINT_SOURCES",
        "PerformanceMetrics",
        "PerformancePoint",
        "PlatformCapability",
        "PredictionRunManifest",
        "RUN_STATUSES",
        "RealRunManifest",
        "VISIBILITIES",
        "read_json_payload",
        "write_json_contract",
    ),
    "simopus.sdk.estimator.batch": (
        "DEFAULT_MAX_CASES",
        "PREDICTION_SUMMARY_FILENAME",
        "PredictionPointEvidence",
        "build_prediction_release",
        "load_prediction_release",
        "pareto_frontier",
    ),
    "simopus.sdk.estimator.exports": (
        "aiperf_case_directory",
        "export_aiperf",
    ),
    "simopus.sdk.estimator.inputs": (
        "perfdb_release_id",
        "resolve_data_revision",
        "resolve_perfdb_database",
        "resolve_sdk_revision",
    ),
    "simopus.sdk.estimator.recipes": (
        "BenchmarkRecipe",
        "DisaggSearchSpace",
        "ExecutionPolicy",
        "ExpandedCase",
        "ExpandedCaseSet",
        "Precision",
        "Scenario",
        "SearchSpace",
        "StaticSearchSpace",
        "TaskSelection",
        "TriggerSchedule",
        "expand_recipe",
        "load_benchmark_recipe",
    ),
    "simopus.sdk.perfdb.gate": (
        "PerfDBValidationError",
        "PerfDBValidator",
        "require_valid_perfdb",
        "validate_perfdb_directory",
    ),
    "simopus.sdk.collector.assessment.contracts": (
        "NodeDevice",
        "NodeResources",
        "MemoryRequirement",
        "AssessmentFinding",
        "CollectAssessment",
    ),
    "simopus.sdk.collector.assessment.evaluate": (
        "assess_collection",
        "assess_collection_environment",
    ),
    "simopus.sdk.collector.assessment.node": ("observe_collection_node",),
    "simopus.sdk.collector.execution.host": (
        "DetectedValue",
        "HostProbeReport",
        "detect_host_environment",
        "normalize_gpu_product_name",
        "observed_operator_libs",
    ),
    "simopus.sdk.collector.execution.stack": ("probe_stack",),
    "simopus.sdk.collector.execution.environment": ("resolve_gpu_sku",),
    "simopus.sdk.perfdb.initialization": (
        "init_perfdb",
        "require_perfdb",
    ),
    "simopus.sdk.perfdb.collect_plan": (
        "CollectTarget",
        "CollectPlan",
        "CollectTaskGroup",
        "load_collect_plan",
        "merge_collect_plans",
        "operation_collect_plan",
        "write_collect_plan",
    ),
    "simopus.sdk.estimator.models.umd.description": ("bind_runtime_point",),
    "simopus.sdk.estimator.models.umd.executor": ("evaluate_phase_composition",),
    "simopus.sdk.estimator.results.recorder": ("capture_prediction_evidence",),
    "simopus.sdk.estimator.models.umd": (
        "ModelDescription",
        "build_model_description",
        "generate_prepared_collect_plan",
        "generate_collect_plan",
        "write_model_description",
    ),
    "simopus.sdk.estimator.models.model_config": (
        "load_model_config",
        "hf_id_to_config_filename",
        "resolve_model_config_path",
    ),
    "simopus.sdk.estimator.operations.compute.segment.assets": (
        "NativeSegmentAssets",
        "NativeSegmentAssetsError",
        "NativeSegmentSourcePolicy",
    ),
    "simopus.sdk.estimator.operations.compute.segment.analytic": (
        "NativeSegmentAnalyticModel",
    ),
    "simopus.sdk.perfdb.database": ("PerfDataNotAvailableError",),
    "simopus.sdk.perfdb.files": (
        "PerfDBFileError",
        "is_git_lfs_pointer",
        "sqlite_database_path",
    ),
    "simopus.sdk.contracts.runtime.sampling": ("SAMPLING_FIELDS",),
    "simopus.sdk.estimator.results.prediction": (
        "DatabaseProvenance",
        "InterpolationAxis",
        "NodeEvidence",
        "QueryEvidence",
        "SamplingInfo",
        "SubstitutionEvidence",
    ),
    "simopus.sdk.estimator.backend.native_assets": ("load_native_segment_assets",),
    "simopus.sdk.estimator.backend": (
        "BaseBackend",
        "DisaggRuntimeConfig",
        "DisaggStaticRunSummary",
        "DisaggTransientRuntimeConfig",
        "DisaggTransientTTFTSummary",
        "SglangRocmBackend",
        "StaticRunSummary",
        "StaticRuntimeConfig",
        "build_disagg_static_summary",
        "build_disagg_transient_ttft_summary",
        "rate_matched_seq_per_s",
    ),
    "simopus.sdk.contracts.runtime.execution": ("ExecutionModeMismatchError",),
    "simopus.sdk.contracts.runtime.decode": (
        "DecodeBatchShape",
        "DecodeComponentRealizationError",
        "DecodeExecutionProfile",
        "DecodePredictionOutsideDomainError",
        "InvalidDecodeExecutionProfileError",
        "UnsupportedDecodeExecutionProfileError",
        "WHOLE_FORWARD_ANCHOR_PLUS_MLA_CONTRAST",
        "decode_calibration_key",
    ),
    "simopus.sdk.estimator.disagg": (
        "resolve_sglang_moe_tp_size",
        "worker_gpus_per_pool",
    ),
    "simopus.sdk.contracts.runtime.extend": (
        "ExtendBatchShape",
        "ExtendBatchSummary",
        "ExtendExecutionProfile",
        "ExtendForwardExecutionTrace",
        "ExtendRequestShape",
        "InvalidExecutionProfileError",
        "PrefixPredictionOutsideDomainError",
        "RaggedExtendReduction",
        "UnsupportedExecutionProfileError",
        "reduce_extend_batch",
        "summarize_extend_batch",
    ),
    "simopus.sdk.estimator.models": (
        "BaseModel",
        "PredictionResult",
        "UMDStaticModel",
        "build_umd_static_model",
        "download_model_config",
        "read_prediction_result",
        "write_prediction_result",
    ),
    "simopus.sdk.estimator.operations": (
        "GEMM",
        "Allreduce",
        "AttnPrefill",
        "AttnDecode",
    ),
    "simopus.sdk.estimator.operations.server_prompt": ("ServerPrompt",),
    "simopus.sdk.perfdb": (
        "REQUIRED_OPERATOR_LIB_FIELDS",
        "DatabaseMode",
        "DatabaseProfile",
        "GEMMQuantMode",
        "PerfDB",
        "PerfMatrix",
        "missing_operator_lib_fields",
        "open_runs",
    ),
    "simopus.sdk.estimator.results.performance_result": ("PerformanceResult",),
    "simopus.sdk.perfdb.pd_ttft": ("PDTTFTFit", "put_pd_ttft_fit"),
    "simopus.sdk.estimator.runtime": ("runtime_config_from_dict",),
    "simopus.sdk.estimator.resources.contracts": (
        "CacheAllocation",
        "MemoryBudgetEstimate",
        "MemoryBudgetPolicy",
        "ModelResources",
        "RankMemoryBudget",
        "ResourceError",
        "ResourceBuildOptions",
        "ResourceProvenance",
        "ResourceTensor",
        "ResourceTopology",
        "RuntimeAllocation",
        "RuntimeMemoryBreakdown",
        "RuntimeMemoryPolicy",
        "TensorPlacement",
        "TensorStorage",
    ),
    "simopus.sdk.estimator.resources.estimate": ("estimate_memory_budget",),
    "simopus.sdk.estimator.resources.models": ("build_model_resources",),
    "simopus.sdk.estimator.resources.calibration": (
        "MemoryCalibrationProfile",
        "build_memory_calibration_profile",
        "load_memory_calibration",
    ),
    "simopus.sdk.estimator.resources.parameters": ("load_memory_parameters",),
    "simopus.sdk.collector.contracts": (
        "CollectArgumentError",
        "CollectConfig",
        "CollectResult",
        "WorkUnit",
    ),
    "simopus.sdk.collector.api": (
        "collect_measurements",
        "list_collections",
    ),
    "simopus.sdk.collector.session": (
        "RunObserver",
        "collect",
        "plan_work",
        "run_directory",
        "start_invocation",
    ),
    "simopus.sdk.collector.adapters.base": (
        "Collection",
        "CollectionError",
        "Observation",
        "CollectionAdapter",
        "Pass",
        "Region",
    ),
    "simopus.sdk.collector.adapters.catalog": (
        "all_collection_adapters",
        "get_collection_adapter",
        "collection_adapter_for_model",
        "supplied_operations",
    ),
    "simopus.sdk.collector.records": (
        "Fact",
        "KernelEvent",
        "Records",
        "RunPoint",
        "Sample",
    ),
    "simopus.sdk.perfdb.stack_identity": ("framework_release_version",),
    "simopus.sdk.collector.execution.version": (
        "declared_software_versions",
        "require_framework_runtime_version",
    ),
    "simopus.sdk.collector.execution.errors": ("UnsupportedSiliconCase",),
    "simopus.sdk.contracts.artifacts": ("Artifact",),
    "simopus.sdk.contracts.run_identity": (
        "RunIdentity",
        "RunCheck",
        "GpuIdentity",
        "EvidenceFile",
    ),
    "simopus.sdk.estimator.models.umd.support_registry": (
        "DEFAULT_CAPABILITY_KEY",
        "render_support_matrix",
        "DEFAULT_REGISTRY",
        "SupportEntry",
        "SupportRegistry",
    ),
    "simopus.sdk.estimator.models.umd.trace": (
        "op_trace_to_markdown",
        "resolve_op_trace",
        "write_op_trace",
    ),
    "simopus.sdk.perfdb.location": (
        "resolve_perfdb_dir",
        "PERFDB_DIR_ENVIRONMENT",
        "PERFDB_FILENAME",
        "PerfDBLocationError",
        "perfdb_error",
        "perfdb_storage",
    ),
    "simopus.sdk.perfdb.store": (
        "PerfDBWriteError",
        "add_run_gpu_check",
        "delete_dispatch",
        "delete_operation",
        "put_dispatch",
        "put_kernel_source",
        "put_operation",
    ),
    "simopus.sdk.perfdb.schema.registry": ("OpSpec", "PlanField"),
    "simopus.sdk.perfdb.engine": ("use_database",),
    "simopus.sdk.perfdb.inspection": (
        "check_perfdb",
        "describe_registry",
        "list_runs",
    ),
    "simopus.sdk.contracts.runtime.defaults": (
        "DEFAULT_ATTN_DTYPE",
        "DEFAULT_EXEC_MODE",
        "DEFAULT_KV_CACHE_DTYPE",
    ),
    "simopus.sdk.perfdb.dspark_segment": ("NATIVE_SEGMENT_KINDS",),
    "simopus.sdk.estimator.operations.decode_trace": ("TRACE_ENV",),
    "simopus.sdk.collector.sglang.gemm.diagnostics": ("diagnose_fp8_block_gemm",),
    "simopus.sdk.estimator.diagnostics": ("inspect_mla_provenance",),
    "simopus.sdk.estimator.models.umd.templates.deepseek_v41_segments": (
        "prepare_native_segment_modules",
    ),
    "simopus.sdk.estimator.operations.compute.segment.projection": (
        "project_native_segment_query",
    ),
    "simopus.sdk.perfdb.op_registry": ("spec_by_plan_op",),
    "simopus.sdk.perfdb.calibration": ("load_estimator_calibration_meta",),
    "simopus.sdk.estimator.models.estimator_calibration": (
        "validate_decode_forward_calibration_target",
    ),
}
_EXPORTS = {name: module for module, names in _EXPORT_GROUPS.items() for name in names}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = sorted(_EXPORTS)
