"""Retain CPU-native RPC return fields without relying on object truthiness.

msgspec is optional and imported only for an actual Struct candidate. No GPU
framework is imported. A void wrapper return is recorded as unknown success;
the caller owns the source-bound policy for that operation.
"""

from collections.abc import Mapping
import dataclasses
import math


def _plain(value):
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Mapping) and all(type(key) is str for key in value):
        return {key: _plain(item) for key, item in value.items()}
    raise TypeError("RPC receipt requires finite JSON-compatible CPU fields")


def native_rpc_receipt(value):
    """Copy a bool, status mapping/dataclass/Struct, or a void wrapper return.

    Struct fields are copied by name, including inherited fields. Its tagged
    array wire encoding is deliberately not substituted for the named payload.
    Unknown types, missing/nonboolean status and device-like fields fail closed.
    This records an API return; it does not prove deferred worker completion.
    """
    cls = type(value)
    native_type = cls.__module__ + "." + cls.__qualname__
    if value is None:
        return {"return_type": native_type, "payload": None, "success": None}
    if type(value) is bool:
        payload = value
        success = value
    else:
        if isinstance(value, Mapping):
            fields = value
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = {
                field.name: getattr(value, field.name)
                for field in dataclasses.fields(value)
            }
        elif not isinstance(value, type) and hasattr(cls, "__struct_fields__"):
            import msgspec

            if not isinstance(value, msgspec.Struct):
                raise TypeError("RPC value advertises fields but is not msgspec.Struct")
            fields = msgspec.structs.asdict(value)
        else:
            raise TypeError("Unsupported native RPC return type: " + native_type)
        payload = _plain(fields)
        success = payload.get("success")
        if type(success) is not bool:
            raise ValueError("Native RPC status must contain an explicit bool success")
    return {"return_type": native_type, "payload": payload, "success": success}


def require_rpc_success(receipt, operation):
    """Reject false or unknown status after the caller has retained the receipt."""
    if receipt.get("success") is not True:
        raise RuntimeError(operation + " did not return explicit success")
