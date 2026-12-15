"""What a prediction reads: the runs it names in one PerfDB."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import Any

from simopus.schema import SimOpusError
from simopus.sdk.contracts.database import (
    OP_FAMILY_DEFAULT_LIB,
    DatabaseMode,
    DatabaseProfile,
)
from simopus.sdk.perfdb import engine, store
from simopus.sdk.perfdb.files import PerfTableReadError
from simopus.sdk.perfdb.pd_ttft import PDTTFTFit, stored_pd_ttft_fit
from simopus.sdk.perfdb.stack_identity import (
    OPERATOR_LIBRARIES,
    framework_release_version,
)
from simopus.sdk.perfdb.system_spec import SystemSpec

logger = logging.getLogger(__name__)


class PerfDataNotAvailableError(SimOpusError, RuntimeError):
    """
    Raised when ``DatabaseMode.SILICON`` requires a row that does not exist, and when a
    minute a recipe names has no completed run of its GPU, framework and release.

    Example:
        ``GEMM(..., GEMMQuantMode.fp8, kernel_source="hipblaslt").query(db)`` when the runs
        hold no ``gemm`` row of that kernel source and quantization. A shape that no row
        holds does not raise by itself: it is answered from the nearest stored shapes.
    """

    code = "perf_data_not_available"


def _normalize_database_mode(database_mode: DatabaseMode | str | None) -> DatabaseMode:
    if isinstance(database_mode, DatabaseMode):
        return database_mode
    return DatabaseMode(str(database_mode or "silicon").lower())


def _revision_token(database: str) -> tuple | None:
    """Return a token of what the PerfDB file holds now; ``None`` when the file is gone."""
    try:
        stat = os.stat(database)
    except FileNotFoundError:
        return None
    # The inode tells a replaced file from the one it replaced, whatever its size and time.
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _release(framework_build: str) -> str | None:
    """Return the release of a framework build, ``None`` for a build that was not recorded."""
    try:
        return framework_release_version(framework_build)
    except ValueError:
        return None


def run_matches_release(
    run: dict[str, Any], gpu: str, framework: str, release: str
) -> bool:
    """Whether a completed run recorded the requested GPU, framework and release."""
    stack = run["stack"]
    return (
        run["gpu"] == gpu
        and stack["framework"] == framework
        and _release(stack["framework_build"]) == release
    )


def runs_of_release(gpu: str, framework: str, release: str) -> list[int]:
    """Return the ids of the completed runs of the active PerfDB that match three facts.

    A run matches when it ran on ``gpu`` and its stack is ``framework`` at ``release``
    (the release part of the framework build it recorded). The constructor of
    :class:`PerfDB` and the two functions the Dashboard reads data with name data this
    way; everything else names runs.

    Example:
        ``runs_of_release("mi355x", "sglang", "0.5.21")`` -> ``[1, 2, 3]``
    """
    return [
        run["run_id"]
        for run in store.completed_runs()
        if run_matches_release(run, gpu, framework, release)
    ]


class PerfDB:
    """
    The measurements of the runs a prediction names, and how a miss is answered.

    A ``PerfDB`` is what a prediction reads, not a connection: the runs (``run_ids``, the
    one that ended first first), the GPU they ran on (``system``), the software stack of
    the run that ended last (``stack``) and the query mode. A point that several of the
    runs measured is answered by the run that ended last. Rows are read where an operation
    needs them, through the one engine of the process (:mod:`simopus.sdk.perfdb.engine`);
    opening the runs makes ``perfdb_dir`` the active PerfDB.

    :func:`open_runs` opens the runs of given ids. The constructor is the former entry,
    kept for the SGLang Simulator: it names the data by GPU, framework and framework
    release and reads every completed run that matches them (:func:`runs_of_release`).

    In ``DatabaseMode.SOL`` no run is read, however the object was opened: ``run_ids``
    is empty, so no row, calibration entry or PD TTFT parameter is returned and every
    operation answers through its miss path. The constructor then needs no completed
    run: ``system`` is a GPU the PerfDB describes and ``stack`` holds the framework and
    the version the caller names.

    ``perfdb_dir`` is a PerfDB directory (holding ``perfdb.sqlite``) or the database file.

    Example::

        from simopus.sdk.estimator.operations import GEMM
        from simopus.sdk.perfdb import GEMMQuantMode, open_runs

        db = open_runs([72], perfdb_dir="perfdb")
        GEMM("proj", 1.0, 1024, 1024, 1024, GEMMQuantMode.bfloat16, kernel_source="hipblaslt").query(db)
        # PerformanceResult(0.0473, source="silicon")
    """

    def __init__(
        self,
        system: str,
        *,
        perfdb_dir: str | os.PathLike[str] | None = None,
        backend: str | None = None,
        version: str | None = None,
        database_mode: DatabaseMode | str | None = None,
    ) -> None:
        if not backend or not version:
            raise ValueError("the data needs a backend and a version")
        database = engine.configure(perfdb_dir)
        if _normalize_database_mode(database_mode) == DatabaseMode.SOL:
            if store.gpu_description(system) is None:
                raise ValueError(f"the PerfDB {database} describes no GPU {system}")
            stack = {"framework": backend, "framework_build": version}
            self._bind(database, system, stack, (), database_mode)
            return
        run_ids = runs_of_release(system, backend, version)
        if not run_ids:
            raise FileNotFoundError(
                f"the PerfDB {database} has no completed collection run of "
                f"{backend} {version} on {system}"
            )
        self._open(run_ids, database, database_mode)

    def _open(
        self,
        run_ids: Iterable[int],
        database: str,
        database_mode: DatabaseMode | str | None,
    ) -> None:
        """Bind this object to the completed runs ``run_ids`` of the active PerfDB."""
        wanted = sorted(set(run_ids))
        if not wanted:
            raise ValueError("a prediction reads at least one run")
        runs = store.completed_runs(wanted)
        missing = sorted(set(wanted) - {run["run_id"] for run in runs})
        if missing:
            raise FileNotFoundError(
                f"the PerfDB {database} has no completed collection run "
                f"{', '.join(str(run_id) for run_id in missing)}"
            )
        systems = sorted({run["gpu"] for run in runs})
        if len(systems) > 1:
            raise ValueError(
                f"runs {', '.join(str(run_id) for run_id in wanted)} were measured on "
                f"several GPUs ({', '.join(systems)}); a prediction reads one"
            )
        self._bind(
            database,
            systems[0],
            dict(runs[-1]["stack"]),
            tuple(run["run_id"] for run in runs),
            database_mode,
        )

    def _bind(
        self,
        database: str,
        system: str,
        stack: dict[str, Any],
        run_ids: tuple[int, ...],
        database_mode: DatabaseMode | str | None,
    ) -> None:
        """Bind this object to a GPU, a stack and the runs it was opened on."""
        self.perfdb_dir = database
        self._opened_run_ids = run_ids
        self.system = system
        self.stack = stack
        self.profile = DatabaseProfile.FRAMEWORK
        self.default_mode = _normalize_database_mode(database_mode)
        self.enable_shared_layer = self.default_mode == DatabaseMode.HYBRID
        self.system_spec = SystemSpec(store.gpu_description(self.system))
        self._revision_token = _revision_token(self.perfdb_dir)
        logger.info(
            "PerfDB open: system=%s profile=%s mode=%s database=%s runs=%s",
            self.system,
            self.profile.value,
            self.default_mode.value,
            self.perfdb_dir,
            self.run_ids,
        )
        self._check_revision()

    @property
    def run_ids(self) -> tuple[int, ...]:
        """The runs a prediction reads, the one that ended first first: none in ``SOL``."""
        if self.default_mode == DatabaseMode.SOL:
            return ()
        return self._opened_run_ids

    def _activate(self) -> None:
        """Make the PerfDB of these runs the active one (free when it already is)."""
        engine.configure(self.perfdb_dir)

    def cache_key(self) -> tuple:
        """Tuple key for per-operation caches of the rows of these runs."""
        self._check_revision()
        return (
            self.perfdb_dir,
            self.run_ids,
            self.enable_shared_layer,
            self._revision_token,
        )

    def _check_revision(self) -> None:
        if _revision_token(self.perfdb_dir) != self._revision_token:
            raise PerfDataNotAvailableError(
                f"PerfDB revision changed; reopen the database: {self.perfdb_dir}"
            )

    def _name(self) -> str:
        """Return what this object reads, for messages."""
        runs = ", ".join(str(run_id) for run_id in self.run_ids)
        return f"{self.system} runs {runs} in {self.perfdb_dir}"

    @property
    def framework_version(self) -> str | None:
        """The framework release of the stack: ``0.5.17`` for the build ``0.5.17.dev36+gcb05a44f3``.

        ``None`` when the run recorded no framework build.
        """
        return _release(self.stack["framework_build"])

    def pd_ttft_fit(self, model_path: str) -> PDTTFTFit | None:
        """Return the fixed PD TTFT parameters of ``model_path``, or ``None``.

        The parameters are those stored for one of these runs; the run that ended last
        is asked first. The runs must be reopened after parameters are added.
        """
        self._check_revision()
        self._activate()
        for run_id in reversed(self.run_ids):
            fit = stored_pd_ttft_fit(model_path, run_id)
            if fit is not None:
                return fit
        return None

    def rows(self, source: Any, **equals: Any) -> list[dict[str, Any]] | None:
        """Return the rows of one row class that these runs hold, or ``None`` when none.

        ``source`` is a row class or a row name. Each row is a mapping of the columns a
        prediction reads (``prediction_columns`` of the row class). ``equals`` restricts
        columns to values.

        Example:
            ``db.rows(Gemm)[0]`` -> ``{"kernel_source": "hipblaslt", "quant": "bfloat16",
            "exec_mode": "eager", "m": 1, "n": 1024, "k": 1024, "latency_ms": 0.021}``

        Raises:
            PerfTableReadError: the database could not be read.
        """
        from sqlalchemy.exc import SQLAlchemyError

        self._activate()
        try:
            found = store.prediction_rows(source, self.run_ids, **equals)
        except (SQLAlchemyError, OSError) as exc:
            raise PerfTableReadError(
                f"Cannot read rows of {self._name()}: {exc}"
            ) from exc
        if not found:
            return None
        return [dict(row._mapping) for row in found]

    def read_rows(
        self, op: str, *, model: str | None = None
    ) -> list[dict[str, Any]] | None:
        """Return the stored rows of one operation, or ``None`` when these runs have none.

        ``op`` is the operation's plan name. The rows are those of the row class the
        operation's spec names, under their plan field names, together with the constants
        the spec declares. Operations of several kinds can store rows in one table: the
        rows of an operation are those of a kernel source of its own kind. ``model``
        restricts a model-specific operation to the rows of that model.

        Example:
            ``db.read_rows("kda_prefill_module", model="moonshotai/Kimi-K3")[0]`` ->
            ``{"model_path": "moonshotai/Kimi-K3", "exec_mode": "eager", "num_heads": 12,
            "batch_size": 1, "extend_len": 128, "latency_ms": 1.9, "kernel_source": "triton"}``

        Raises:
            PerfTableReadError: the database could not be read.
        """
        from simopus.sdk.perfdb import op_registry
        from simopus.sdk.perfdb.op_rows import op_spec
        from simopus.sdk.perfdb.schema.derive import ROW_CLASSES

        spec = op_spec(op)
        if spec.row_name is None:
            # The Collection of the operation stores no row of its own.
            return None
        equals = dict(spec.row_filter)
        if (
            model is not None
            and "model_path" in ROW_CLASSES[spec.row_name].prediction_columns
        ):
            equals["model_path"] = model
        rows = self.rows(spec.row_name, **equals)
        if rows is None:
            return None
        other_kinds = {
            name
            for name, source in op_registry.current().kernel_sources.items()
            if source.kind != spec.kernel_source_kind
        }
        rows = [row for row in rows if row.get("kernel_source") not in other_kinds]
        if not rows:
            return None
        constants = dict(spec.row_constants)
        for row in rows:
            for name in equals:
                if name != "model_path":
                    del row[name]
            row.update(constants)
        return rows

    def model_rows(
        self, model: str | None, fill: dict[str, Any] | None = None
    ) -> ModelRows:
        """Return these runs restricted to the rows of ``model``; see :class:`ModelRows`."""
        return ModelRows(self, model, fill)

    def calibration(self, kind: str, *, model: str | None = None) -> Any | None:
        """Return the calibration entry ``<kind>/<run_id>[/<model>]`` of one of these runs.

        The run that ended last is asked first; ``None`` when no run has the entry.
        """
        from simopus.sdk.perfdb.calibration import calibration_name

        self._activate()
        for run_id in reversed(self.run_ids):
            found = store.calibration(calibration_name(kind, run_id, model=model))
            if found is not None:
                return found
        return None

    def _operator_libs(self) -> dict[str, str]:
        """Return the operator libraries of the stack, without the ones it did not record."""
        return {
            name: self.stack[name]
            for name in OPERATOR_LIBRARIES
            if self.stack.get(name) is not None
        }

    def default_kernel_source(self, op_family: str) -> str:
        """
        Default ``kernel_source`` = operator library name from the stack.

        Example:
            ``default_kernel_source("gemm")`` → ``"hipblaslt"``
            ``default_kernel_source("allreduce")`` → ``"rccl"``
        """
        libs = self._operator_libs()
        preferred = OP_FAMILY_DEFAULT_LIB.get(op_family, "hipblaslt")
        if preferred in libs:
            return preferred
        for lib in OP_FAMILY_DEFAULT_LIB.values():
            if lib in libs:
                return lib
        return preferred

    def perf_data_not_available(
        self, op: str, detail: str
    ) -> PerfDataNotAvailableError:
        logger.debug(
            "No silicon row: op=%s detail=%r database=%s", op, detail, self._name()
        )
        return PerfDataNotAvailableError(f"No silicon data for {op}: {detail}")

    def set_default_database_mode(self, mode: DatabaseMode) -> None:
        """Switch the mode of subsequent Operation queries; in ``SOL`` they read no run."""
        self.default_mode = mode
        self.enable_shared_layer = mode == DatabaseMode.HYBRID


def open_runs(
    run_ids: Iterable[int],
    *,
    perfdb_dir: str | os.PathLike[str] | None = None,
    database_mode: DatabaseMode | str | None = None,
) -> PerfDB:
    """Open the completed runs ``run_ids`` of a PerfDB for a prediction.

    ``perfdb_dir`` is a PerfDB directory or the database file; the PerfDB is found the
    usual way when it is omitted. The runs must have been measured on one GPU. In
    ``DatabaseMode.SOL`` they give the GPU and the stack, and none is read.
    :func:`simopus.sdk.perfdb.inspection.list_runs` lists the runs of a PerfDB.

    Raises:
        FileNotFoundError: the PerfDB has no completed run of one of the ids.
        ValueError: no run is named, or the runs were measured on several GPUs.

    Example:
        ``open_runs([71, 178], perfdb_dir="perfdb").system`` -> ``"mi355x"``
    """
    database = object.__new__(PerfDB)
    database._open(run_ids, engine.configure(perfdb_dir), database_mode)
    return database


def database_name(database: PerfDB) -> str:
    """Return ``<gpu> runs <run id>, ...``, naming what a handle reads in messages.

    Example:
        ``"mi355x runs 71, 178"``
    """
    runs = ", ".join(str(run_id) for run_id in getattr(database, "run_ids", ("?",)))
    return f"{getattr(database, 'system', '?')} runs {runs}"


class ModelRows:
    """The rows of one model in the runs a prediction names, completed with what the model determines.

    A row stores what its Collection varies. Fields that the model determines (the
    attention type, a quantization, the head count of a module) are not stored; the
    operation that reads the rows of its own model supplies them as ``fill``, and every row
    is completed with them. Everything else is the database's.

    Example:
        ``db.model_rows("moonshotai/Kimi-K3", {"head_dim": 128}).read_rows("kda_prefill_module")``
    """

    def __init__(
        self, database: PerfDB, model: str | None, fill: dict[str, Any] | None = None
    ) -> None:
        self._database = database
        self.model = model
        self.fill = dict(fill or {})

    def cache_key(self) -> tuple:
        return self._database.cache_key() + (
            self.model,
            tuple(sorted((k, str(v)) for k, v in self.fill.items())),
        )

    def read_rows(self, op: str) -> list[dict[str, Any]] | None:
        rows = self._database.read_rows(op, model=self.model)
        if rows is None:
            return None
        for row in rows:
            for name, value in self.fill.items():
                row.setdefault(name, value)
        return rows

    def __getattr__(self, name: str) -> Any:
        return getattr(self._database, name)
