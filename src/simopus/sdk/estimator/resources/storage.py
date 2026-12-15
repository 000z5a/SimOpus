"""Resolve checkpoint storage recipes without loading a quantization backend."""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Mapping
from typing import Any

from simopus.sdk.estimator.resources.contracts import ResourceError, TensorStorage


def _unsupported(message: str, **details: Any) -> ResourceError:
    return ResourceError(
        "unsupported_model_resources", message, reason=message, **details
    )


def _object(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _unsupported("quantization recipe must be an object", field=name)
    return value


def _strings(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise _unsupported("quantization patterns must be strings", field=field)
    return tuple(value)


def _patterns(value: Any, field: str) -> tuple[frozenset[str], tuple[re.Pattern, ...]]:
    value = _strings(value, field)
    try:
        exact = frozenset(item for item in value if not item.startswith("re:"))
        regex = tuple(re.compile(item[3:]) for item in value if item.startswith("re:"))
    except re.error as error:
        raise _unsupported(
            "invalid quantization exclusion regex", field=field
        ) from error
    return exact, regex


def _module_paths(value: Any) -> frozenset[str]:
    """Return the FP8 ``modules_to_not_convert`` as SGLang applies them.

    An entry excludes every module whose dotted path holds it as whole segments; a
    leading ``model.`` is optional, so it is dropped, and so is a trailing dot of a
    layer prefix such as ``"model.layers.3."``. Example:
    ``["model.layers.3.mlp.gate"]`` excludes that router but not
    ``model.layers.3.mlp.gate_up_proj``, and ``["self_attn"]`` every projection of
    every ``self_attn``.
    """
    return frozenset(
        item.removeprefix("model.").rstrip(".")
        for item in _strings(value, "modules_to_not_convert")
    )


def _holds_module_path(name: str, paths: frozenset[str]) -> bool:
    """Whether a run of whole dotted segments of ``name`` is one of ``paths``."""
    if not paths:
        return False
    segments = name.split(".")
    return any(
        ".".join(segments[start:end]) in paths
        for start in range(len(segments))
        for end in range(start + 1, len(segments) + 1)
    )


def _matches(
    name: str, patterns: tuple[frozenset[str], tuple[re.Pattern, ...]]
) -> bool:
    exact, regex = patterns
    return name in exact or any(pattern.match(name) for pattern in regex)


def _fp8_recipe(quant: Mapping[str, Any]) -> TensorStorage:
    allowed = {
        "quant_method",
        "activation_scheme",
        "fmt",
        "weight_block_size",
        "scale_fmt",
        "ignored_layers",
        "modules_to_not_convert",
        "packed_modules_mapping",
        "kv_cache_quant_algo",
        "expert_dtype",
    }
    unknown = sorted(set(quant) - allowed)
    if unknown or any(
        quant.get(key)
        for key in (
            "ignored_layers",
            "packed_modules_mapping",
            "kv_cache_quant_algo",
        )
    ):
        raise _unsupported(
            "FP8 ignored layers, remapping, or additional storage recipe is not supported",
            fields=unknown,
        )
    if quant.get("expert_dtype") not in (None, "fp4"):
        raise _unsupported(
            "unknown serialized expert dtype", expert_dtype=quant.get("expert_dtype")
        )
    if quant.get("activation_scheme", "dynamic") != "dynamic":
        raise _unsupported("static activation-scale inventory is not supported")
    fmt = quant.get("fmt", "e4m3")
    if not isinstance(fmt, str) or fmt not in {"e4m3", "e5m2"}:
        raise _unsupported("unsupported FP8 payload format", fmt=fmt)
    if quant.get("scale_fmt") not in (None, "float32", "ue8m0"):
        raise _unsupported(
            "unsupported FP8 scale format", scale_fmt=quant.get("scale_fmt")
        )
    payload = "float8_e4m3fn" if fmt == "e4m3" else "float8_e5m2"
    block = quant.get("weight_block_size")
    if block is None:
        return TensorStorage("fp8_tensor", payload, scale_dtype="float32")
    if (
        not isinstance(block, (list, tuple))
        or len(block) != 2
        or any(type(value) is not int or value < 1 for value in block)
    ):
        raise ResourceError(
            "invalid_model_config",
            "weight_block_size must contain two positive integers",
        )
    # Power-of-two FP8 checkpoint scales still occupy FP32 storage.
    return TensorStorage("fp8_block", payload, tuple(block), "float32")


def _quark_recipe(recipe: Mapping[str, Any]) -> TensorStorage:
    weight = _object(recipe.get("weight"), "weight")
    activation = _object(recipe.get("input_tensors"), "input_tensors")
    if recipe.get("bias") or recipe.get("output_tensors"):
        raise _unsupported(
            "additional Quark bias or output quantization is not supported"
        )
    if not (
        weight.get("dtype") == activation.get("dtype") == "fp4"
        and weight.get("qscheme") == activation.get("qscheme") == "per_group"
        and type(weight.get("group_size")) is int
        and weight.get("group_size") == activation.get("group_size") == 32
        and weight.get("is_dynamic") is False
        and activation.get("is_dynamic") is True
        and weight.get("scale_format") == activation.get("scale_format") == "e8m0"
        and not weight.get("is_scale_quant")
        and not activation.get("is_scale_quant")
        and weight.get("ch_axis", -1) == -1
        and not weight.get("block_size")
    ):
        raise _unsupported("only serialized group-32 e8m0 Quark MXFP4 is supported")
    return TensorStorage("mxfp4_group", "fp4", (1, 32), "uint8")


def _compressed_recipe(
    group: Mapping[str, Any], inherited_format: Any
) -> TensorStorage:
    weight = _object(group.get("weights"), "weights")
    if not (
        group.get("format", inherited_format) == "mxfp4-pack-quantized"
        and weight.get("num_bits") == 4
        and weight.get("type") == "float"
        and weight.get("strategy") == "group"
        and type(weight.get("group_size")) is int
        and weight.get("group_size") == 32
        and weight.get("dynamic") is False
        and weight.get("symmetric") is True
        and weight.get("scale_dtype") in ("uint8", "torch.uint8")
        and not weight.get("actorder")
        and not weight.get("block_structure")
        and weight.get("zp_dtype") is None
        and not group.get("input_activations")
        and not group.get("output_activations")
    ):
        raise _unsupported(
            "only serialized compressed-tensors group-32 MXFP4 is supported"
        )
    return TensorStorage("mxfp4_group", "fp4", (1, 32), "uint8")


class StorageResolver:
    """One name-based resolver shared by dense, routed, and composite inventories.

    Resolve logical unfused module names. Expert banks must have one recipe;
    per-expert mixtures cannot be represented by a single ResourceTensor.
    """

    # The FP8 modules_to_not_convert; no other recipe has any.
    module_paths: frozenset[str] = frozenset()

    def __init__(
        self,
        config: Mapping[str, Any],
        dtype: str,
        *,
        checkpoint_module_prefix: str = "model",
    ):
        self.checkpoint_module_prefix = checkpoint_module_prefix
        self.plain = TensorStorage("plain", dtype)
        self.default = self.plain
        self.method = None
        self.expert_storage = None
        self.exclusions = (frozenset(), ())
        self.layers: list[tuple[str, TensorStorage]] = []
        self.groups: list[
            tuple[tuple[frozenset[str], tuple[re.Pattern, ...]], TensorStorage]
        ] = []
        quant = config.get("quantization_config")
        if quant is None:
            return
        if not isinstance(quant, Mapping):
            raise ResourceError(
                "invalid_model_config", "quantization_config must be an object"
            )
        self.method = quant.get("quant_method")
        if self.method == "fp8":
            self.default = _fp8_recipe(quant)
            self.module_paths = _module_paths(quant.get("modules_to_not_convert") or [])
            if quant.get("expert_dtype") == "fp4":
                self.expert_storage = TensorStorage(
                    "mxfp4_group", "fp4", (1, 32), "uint8"
                )
        elif self.method == "quark":
            export = _object(quant.get("export"), "export")
            if (
                export.get("weight_format") != "real_quantized"
                or export.get("pack_method") != "reorder"
                or export.get("kv_cache_group")
                or export.get("weight_merge_groups")
                or quant.get("kv_cache_quant_config")
                or quant.get("softmax_quant_spec")
                or quant.get("requantization_method")
            ):
                raise _unsupported(
                    "additional Quark export or cache storage is not supported"
                )
            self.default = _quark_recipe(
                _object(quant.get("global_quant_config"), "global_quant_config")
            )
            self.exclusions = _patterns(quant.get("exclude", []), "exclude")
            layers = _object(quant.get("layer_quant_config", {}), "layer_quant_config")
            self.layers = []
            for pattern, recipe in layers.items():
                if not isinstance(pattern, str) or not pattern:
                    raise _unsupported("Quark layer patterns must be nonempty strings")
                self.layers.append((pattern, _quark_recipe(_object(recipe, pattern))))
            types = _object(
                quant.get("layer_type_quant_config", {}), "layer_type_quant_config"
            )
            if set(types) - {"Linear"}:
                raise _unsupported("unknown Quark layer-type storage recipe")
            if "Linear" in types:
                self.default = _quark_recipe(_object(types["Linear"], "Linear"))
        elif self.method == "compressed-tensors":
            if quant.get("quantization_status") != "compressed" or quant.get(
                "kv_cache_scheme"
            ):
                raise _unsupported(
                    "only compressed checkpoint weight storage is supported"
                )
            self.exclusions = _patterns(quant.get("ignore", []), "ignore")
            groups = _object(quant.get("config_groups"), "config_groups")
            if not groups:
                raise _unsupported("compressed-tensors requires nonempty config groups")
            for group in groups.values():
                group = _object(group, "config group")
                storage = _compressed_recipe(group, quant.get("format"))
                targets = _patterns(group.get("targets"), "targets")
                if not any(targets):
                    raise _unsupported("compressed-tensors targets cannot be empty")
                self.groups.append((targets, storage))
            # Used only for conservative dynamic-scale workspace coefficients.
            self.default = self.groups[0][1]
        else:
            raise _unsupported(
                "unsupported weight quantization recipe", quant_method=self.method
            )

    def _checkpoint_module(self, name: str) -> str:
        # Inventories keep family-neutral logical names; recipe patterns belong
        # to the checkpoint's declared module namespace, not those logical names.
        if name.startswith("model."):
            return self.checkpoint_module_prefix + name[len("model") :]
        return name

    def excludes(self, name: str) -> bool:
        """Whether the recipe keeps the module ``name`` (a logical name) unquantized."""
        name = self._checkpoint_module(name)
        return _matches(name, self.exclusions) or _holds_module_path(
            name, self.module_paths
        )

    def for_module(self, name: str) -> TensorStorage:
        if self.excludes(name):
            return self.plain
        name = self._checkpoint_module(name)
        for pattern, storage in self.layers:
            if fnmatch.fnmatchcase(name, pattern):
                return storage
        if self.method == "compressed-tensors":
            matches = [
                storage for targets, storage in self.groups if _matches(name, targets)
            ]
            if not matches:
                matches = [
                    storage
                    for targets, storage in self.groups
                    if _matches("Linear", targets)
                ]
            if len(set(matches)) > 1:
                raise _unsupported(
                    "conflicting compressed-tensors target recipes", module=name
                )
            return matches[0] if matches else self.plain
        return self.default

    def for_experts(self, prefix: str, projection: str, experts: int) -> TensorStorage:
        if type(experts) is not int or experts < 1:
            raise _unsupported("expert inventory requires a positive expert count")
        if self.excludes(prefix):
            return self.plain
        if self.expert_storage is not None:
            return self.expert_storage
        storage = self.for_module(f"{prefix}.0.{projection}")
        if any(
            self.for_module(f"{prefix}.{index}.{projection}") != storage
            for index in range(1, experts)
        ):
            raise _unsupported(
                "mixed per-expert storage recipes are not supported", module=prefix
            )
        return storage
