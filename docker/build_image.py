"""Build the SimOpus image from this checkout.

    python docker/build_image.py --tag simopus

runs, from the root of the checkout and with BuildKit, which the bind mounts of the
Dockerfile need,

    docker build -f docker/Dockerfile -t simopus --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=<HEAD> .

and exits with its status. The image records the full commit ID of HEAD as the SimOpus
source revision. The build reads no Git LFS file.

    python docker/build_image.py --tag simopus-inferencex --runtime inferencex

builds the InferenceX image of docker/Dockerfile.inferencex in its place, with
the wheels of this checkout: it builds the stage ``wheel`` of docker/Dockerfile under the
name ``<tag>-wheel`` (``wheel_image``), builds docker/Dockerfile.inferencex with the wheels
of that image, and removes that image again.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
# The runtimes an image is built on: that of docker/Dockerfile, and the runtimes that have
# a docker/Dockerfile.<runtime> of their own.
RUNTIMES = ("simopus", "inferencex")
# The variables that name a proxy to a container engine, in lower case.
PROXIES = ("http_proxy", "https_proxy", "all_proxy")


def wheel_image(tag: str) -> str:
    """Return the name of the image that holds the wheels of a build of ``tag``.

    The build of the InferenceX image builds the stage ``wheel`` of docker/Dockerfile under
    this name, and removes the image when it ends. The image stays on the host when the
    process that builds is killed before that.

    Example:
        ``wheel_image("simopus:release")`` -> ``simopus:release-wheel``
    """
    return f"{tag}-wheel"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tag", required=True, help="name of the image, such as simopus or simopus:dev"
    )
    parser.add_argument("--engine", choices=("docker", "podman"), default="docker")
    parser.add_argument(
        "--runtime",
        choices=RUNTIMES,
        default=RUNTIMES[0],
        help="the image to build: the SimOpus image of docker/Dockerfile (simopus), or "
        "the image of docker/Dockerfile.<runtime> (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    build = [args.engine, "build"]
    environment = {**os.environ, "DOCKER_BUILDKIT": "1"}
    if args.engine == "podman":
        build += ["--layers", "--network=host", "--http-proxy=false"]
        # Podman pulls a base image as its build steps reach their indexes: without the
        # proxy of the caller, which on a runner is the one of its Actions service.
        for name in PROXIES:
            environment.pop(name, None)
            environment.pop(name.upper(), None)
    simopus = ["-f", "docker/Dockerfile"]
    source = ["--build-arg", f"SIMOPUS_IMAGE_SOURCE_COMMIT={commit}", "."]
    if args.runtime == RUNTIMES[0]:
        return subprocess.run(
            [*build, *simopus, "-t", args.tag, *source],
            cwd=REPOSITORY,
            env=environment,
        ).returncode
    wheels = wheel_image(args.tag)
    steps = (
        [*build, *simopus, "--target", "wheel", "-t", wheels, *source],
        # Without the cache: Podman keys the layer that installs the wheels by the text of
        # its step, and would take it from the build of another commit.
        [*build, "--no-cache", "-f", f"docker/Dockerfile.{args.runtime}"]
        + ["-t", args.tag, "--build-arg", f"SIMOPUS_IMAGE_WHEELS={wheels}", "."],
    )
    try:
        for step in steps:
            status = subprocess.run(step, cwd=REPOSITORY, env=environment).returncode
            if status:
                return status
        return 0
    finally:
        # The image holds the installed wheels, not the image they were built in. The
        # removal is forced: an interrupt kills the build, and under Podman the working
        # container of a build that was killed still uses that image. After a first step
        # that did not end, that image is not there.
        subprocess.run(
            [args.engine, "image", "rm", "-f", wheels],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    raise SystemExit(main())
