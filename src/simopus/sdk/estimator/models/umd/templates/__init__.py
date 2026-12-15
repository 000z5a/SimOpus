"""UMD family templates (op graph + optional latency composition / phase engine).

Importing this package registers every family (side effects on the
``simopus.sdk.estimator.models.umd.description`` registry).
"""

from simopus.sdk.estimator.models.umd.templates import llama as _llama  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import deepseek as _deepseek  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import qwen35 as _qwen35  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import qwen4exp as _qwen4exp  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import kimik3 as _kimik3  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import deepseek_v4 as _deepseek_v4  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import deepseek_v41 as _deepseek_v41  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import dsa as _dsa  # noqa: F401
from simopus.sdk.estimator.models.umd.templates import glm5_next as _glm5_next  # noqa: F401

__all__ = [
    "_llama",
    "_deepseek",
    "_qwen35",
    "_qwen4exp",
    "_kimik3",
    "_dsa",
    "_deepseek_v4",
    "_deepseek_v41",
    "_glm5_next",
]
