"""Launch the SGLang Simulator's server with the server arguments of a configuration.

``--server-args FILE`` maps native field names to values. SGLang's parser actions
supply their option spellings, flag behavior and number of arguments.
"""

import argparse
import json
import runpy
import sys

from simopus.sdk import configure_process_fallback_summary


def _flag(action: argparse.Action, value: object) -> list[str]:
    if not isinstance(value, bool):
        raise ValueError(f"server_args.{action.dest} requires a boolean")
    if isinstance(action, argparse.BooleanOptionalAction):
        return [action.option_strings[0 if value else 1]]
    if value is action.const:
        return [action.option_strings[0]]
    if value is action.default:
        return []
    raise ValueError(f"SGLang cannot set server_args.{action.dest} to {value}")


def _text(value: object) -> str:
    return json.dumps(value) if isinstance(value, (list, dict, bool)) else str(value)


def arguments(values: dict) -> list[str]:
    # The simulator's CPU bootstrap, as its launcher applies it, before SGLang loads.
    import sglang_simulator.simulation.sglang.hook_bootstrap  # noqa: F401
    from sglang.srt.arg_groups.arg_utils import record_fields
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    fields = {field.name for field in record_fields(ServerArgs)}
    actions = {
        action.dest: action for action in parser._actions if action.dest in fields
    }
    argv = []
    for key, value in values.items():
        if key not in actions:
            raise ValueError(f"Unknown SGLang server_args field {key!r}")
        action = actions[key]
        if value is None and action.default is None and not action.required:
            continue
        option = action.option_strings[0]
        if action.nargs == 0:
            argv.extend(_flag(action, value))
            continue
        items = (
            value
            if isinstance(value, list) and action.nargs not in (None, "?")
            else [value]
        )
        if None in items:
            raise ValueError(f"server_args.{key} cannot express null as an argument")
        tokens = list(map(_text, items))
        if len(tokens) == 1:
            argv.append(f"{option}={tokens[0]}")
        else:
            # argparse has no quoting for an option among several separate values.
            if any(parser._parse_optional(token) is not None for token in tokens):
                raise ValueError(
                    f"server_args.{key} contains an item SGLang would read as an option"
                )
            argv.extend([option, *tokens])
    return argv


# This launcher is imported by multiprocessing-spawn workers too.
# Keep diagnostics in the SDK; the launcher owns only their process lifetime.
if __name__ in {"__main__", "__mp_main__"}:
    configure_process_fallback_summary()


if __name__ == "__main__":
    index = sys.argv.index("--server-args")
    with open(sys.argv[index + 1], encoding="utf-8") as stream:
        sys.argv[index : index + 2] = arguments(json.load(stream))
    runpy.run_module(
        "sglang_simulator.simulation.sglang.launch_server", run_name="__main__"
    )
