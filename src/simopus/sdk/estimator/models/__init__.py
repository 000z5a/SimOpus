"""Model configuration, geometry and UMD computation graphs."""

from importlib import import_module

_EXPORTS = {
    "BaseModel": "simopus.sdk.estimator.models.base",
    "download_model_config": "simopus.sdk.estimator.models.model_config",
    "PredictionResult": "simopus.sdk.estimator.results.prediction",
    "read_prediction_result": "simopus.sdk.estimator.results.prediction",
    "write_prediction_result": "simopus.sdk.estimator.results.prediction",
    "UMDStaticModel": "simopus.sdk.estimator.models.umd.umd_static",
    "build_umd_static_model": "simopus.sdk.estimator.models.umd.umd_static",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "BaseModel",
    "UMDStaticModel",
    "PredictionResult",
    "build_umd_static_model",
    "download_model_config",
    "read_prediction_result",
    "write_prediction_result",
]
