"""Actions of ``simopus collector`` and their options."""

from __future__ import annotations

from pathlib import Path

from simopus.cli.common import Command


def configure(parser: Command) -> None:
    module = "simopus.cli.collector.commands"
    run = parser.add_action(
        "run",
        "Collect measurements into new runs of the PerfDB.",
        module,
        # The job declares the options of this action and parses them itself
        # (simopus.cli.collector.jobs.config): here every argument is passed on.
        add_help=False,
        prefix_chars="\x00",
    )
    run.add_argument("options", nargs="*")
    models = parser.add_action(
        "list",
        "List the model, GPU and framework combinations that collection planning "
        "accepts; with --model, describe or trace one model, or fetch its configuration.",
        module,
        function="list_models",
    )
    models.add_argument(
        "--model",
        help="Model ID, such as deepseek-ai/DeepSeek-R1: print its description or its "
        "trace, or fetch its configuration, instead of the registered models.",
    )
    models.add_argument(
        "--view",
        choices=("description", "trace"),
        help="What to print of --model: the model description as JSON or a trace of its "
        "operations at one runtime point (default: description).",
    )
    models.add_argument(
        "--backend",
        default="sglang",
        help="Backend name recorded in the description and the trace (default: "
        "%(default)s).",
    )
    models.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Requests of a forward in --view trace (default: %(default)s).",
    )
    models.add_argument(
        "--isl",
        type=int,
        default=128,
        help="Input sequence length in --view trace: the tokens the prefill forward "
        "adds to a request that has no tokens in the KV cache (default: %(default)s).",
    )
    models.add_argument(
        "--prefix-len",
        type=int,
        default=128,
        help="Tokens of a request in the KV cache before the decode forward of --view "
        "trace (default: %(default)s).",
    )
    models.add_argument(
        "--tp",
        type=int,
        default=1,
        help="Ranks of the tensor-parallel group in --view trace (default: "
        "%(default)s).",
    )
    models.add_argument(
        "--ep",
        type=int,
        default=1,
        help="Expert-parallel size in --view trace (default: %(default)s).",
    )
    models.add_argument(
        "--format",
        choices=("json", "md"),
        default="md",
        help="Format of the registered models and of --view trace on standard output "
        "(default: %(default)s).",
    )
    models.add_argument(
        "--out",
        type=Path,
        help="File to write the description or the trace to; its path is printed "
        "instead. A trace is Markdown in a .md file, otherwise JSON.",
    )
    models.add_argument(
        "--fetch",
        action="store_true",
        help="Download the model configuration from Hugging Face into the cache "
        "directory, unless the directory already holds that --revision, and print the "
        "path of the file, instead of printing a view.",
    )
    models.add_argument(
        "--allow-download",
        action="store_true",
        help="When the model configuration is not found locally, let a description or "
        "a trace download it, or reuse the copy of --revision that the cache "
        "directory holds; without the option they stay offline and do not read the "
        "cache directory.",
    )
    models.add_argument(
        "--revision",
        default="main",
        help="Revision of the configuration that --fetch or --allow-download downloads "
        "(default: %(default)s).",
    )
    models.add_argument(
        "--cache-dir",
        help="Directory that keeps the downloads of --fetch and --allow-download "
        "(default: ~/.cache/simopus/model_configs).",
    )
    models.add_argument(
        "--force",
        action="store_true",
        help="With --fetch, download the configuration again when the cache directory "
        "already holds it.",
    )
