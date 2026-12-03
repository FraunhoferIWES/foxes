"""Shared count-limited and calendar-period result writer policies."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

import foxes.constants as FC
from foxes.core import get_engine
from foxes.core.engine import _OUTPUT_WRITE_FUTURES
from foxes.utils import Dict

from ._aggregation import _merge_statistics, _state_statistics
from ._result_data import _Results, _combine_chunks, _select_states

if TYPE_CHECKING:
    from foxes.core import Algorithm, Engine


class _ResultsWriterOutput(Protocol):
    """Operations required by the shared interval writer."""

    name: str
    write_nc_pars: dict[str, Any]

    def var(self, name: str) -> str: ...

    def get_fpath(self, fname: str | Path) -> Path: ...

    def _submit_file(
        self,
        engine: Engine,
        algo: Algorithm,
        fpath: Path,
        payload: _Results,
        write_nc_pars: dict[str, Any],
    ) -> Any: ...


class _ResultsCountWriter:
    """Buffered state intervals shared by farm and point result writers.

    Configure count limits, file options and the concrete collector.

    Raises
    ------
    ValueError
        If the state limit is not a positive integer.
    """

    def __init__(
        self,
        output: _ResultsWriterOutput,
        base_name: str | Path,
        n_states_per_file: int,
    ) -> None:
        """
        Parameters
        ----------
        output
            Owning concrete results output.
        base_name
            File prefix; filenames append ``_<file index:06d>.nc``.
        n_states_per_file
            Positive integer state limit, except for the final remainder.
        """
        if (
            isinstance(n_states_per_file, bool)
            or not isinstance(n_states_per_file, (int, np.integer))
            or n_states_per_file <= 0
        ):
            raise ValueError("n_states_per_file must be a positive integer")
        self.output = output
        self.base_name = base_name
        self.n_states_per_file = n_states_per_file

    @property
    def _buffer_key(self) -> str:
        """Key for unfinished intervals, independent of shared tiles."""
        return self.output.var("file_intervals")

    def state_offset(self, collected_results: Dict[str, Any]) -> int:
        """Return the number of states already received by this writer."""
        buffer = collected_results.get(self._buffer_key)
        return 0 if buffer is None else buffer["state_offset"]

    def add_initial_collected_results(self, collected_results: Dict[str, Any]) -> None:
        """Store NetCDF options before worker execution.

        Parameters
        ----------
        collected_results
            Parent-owned run results.
        """
        # Bypass recursive Dict conversion to retain exact option object identity.
        dict.update(
            collected_results,
            {self.output.var("write_nc_pars"): self.output.write_nc_pars},
        )

    def set_running(self, data_stash: dict[str, dict[str, Any]] | None) -> None:
        """Move NetCDF options off the model while it is running.

        Parameters
        ----------
        data_stash
            Model-name keyed lifecycle storage, or ``None`` to retain model state.
        """
        if data_stash is not None:
            data_stash[self.output.name]["write_nc_pars"] = self.output.write_nc_pars
            del self.output.write_nc_pars

    def unset_running(self, data_stash: dict[str, dict[str, Any]] | None) -> None:
        """Restore NetCDF options after execution.

        Parameters
        ----------
        data_stash
            Model-name keyed lifecycle storage containing this writer's options.
        """
        if data_stash is not None:
            self.output.write_nc_pars = data_stash[self.output.name].pop(
                "write_nc_pars"
            )

    def _ready(self, chunks: list[_Results]) -> bool:
        """Check whether buffered samples fill the configured state limit."""
        return (
            sum(len(chunk["coords"][FC.STATE]) for chunk in chunks)
            >= self.n_states_per_file
        )

    def _file_size(self, states: np.ndarray) -> int:
        """Select no more than the configured number of states."""
        return min(self.n_states_per_file, len(states))

    def _get_fpath(self, attrs: dict[str, Any]) -> Path:
        """Resolve the next count-limited filename."""
        return self.output.get_fpath(f"{self.base_name}_{attrs['index']:06d}.nc")

    def _file_attrs(self, payload: _Results) -> None:
        """Attach the configured count limit to one file interval."""
        payload["attrs"]["n_states_per_file"] = self.n_states_per_file

    def _validate_chunk(self, chunk: _Results, previous: np.generic | None) -> None:
        """Accept state coordinates without additional count-policy restrictions."""

    def _interval_size(self, states: np.ndarray, offset: int) -> int:
        """Partition workers at global count boundaries, not engine boundaries."""
        return min(
            self.n_states_per_file - offset % self.n_states_per_file, len(states)
        )

    def _interval_key(self, first: np.generic, offset: int) -> int | str:
        """Identify a count interval independently of chunk arrival."""
        return offset // self.n_states_per_file

    def _state_intervals(self, payload: _Results, offset: int | None) -> dict[str, Any]:
        """Reduce each file interval beginning at the supplied global state offset."""
        states = payload["coords"][FC.STATE]
        if not len(states):
            raise ValueError(f"{self.output.name}: Cannot write an empty state chunk")
        self._validate_chunk(payload, None)
        if offset is None:
            raise ValueError(
                f"{self.output.name}: State interval reduction requires a chunk offset"
            )
        intervals = []
        start = 0
        while start < len(states):
            size = self._interval_size(states[start:], offset + start)
            selected = _select_states(payload, start, start + size)
            self._file_attrs(selected)
            stats = _state_statistics(selected)
            stats["attrs"].update(
                __interval_key=self._interval_key(states[start], offset + start),
                __interval_first=states[start],
                __interval_last=states[start + size - 1],
                __interval_n_states=size,
            )
            intervals.append(stats)
            start += size
        return dict(intervals=intervals)

    def _flush_statistics(
        self,
        algo: Algorithm,
        results: dict[str, Any],
        collected_results: Dict[str, Any],
    ) -> None:
        """Write one complete interval after merging per-entity sufficient statistics."""
        engine = get_engine(error=False)
        if engine is None:
            raise RuntimeError(
                f"{self.output.name}: File writing requires an active engine"
            )

        chunks = results["chunks"]
        payload = chunks[0].copy() if len(chunks) == 1 else _merge_statistics(chunks)
        payload["attrs"] = {
            name: value
            for name, value in payload["attrs"].items()
            if not name.startswith("__interval_")
        }
        payload["attrs"]["index"] = results["index"]
        self._write_file(
            engine, algo, payload, results["write_nc_pars"], collected_results
        )
        results["index"] += 1
        results["chunks"] = []

    def _append_intervals(
        self,
        algo: Algorithm,
        results: dict[str, Any],
        chunk: dict[str, Any],
        collected_results: Dict[str, Any],
    ) -> None:
        """Keep only the unfinished file's statistics, never its individual samples."""
        for interval in chunk["intervals"]:
            attrs = interval["attrs"]
            bounds: _Results = dict(
                coords={
                    FC.STATE: np.asarray(
                        [attrs["__interval_first"], attrs["__interval_last"]]
                    )
                },
                data_vars={},
                attrs={},
            )
            self._validate_chunk(bounds, results["last_state"])
            results["last_state"] = attrs["__interval_last"]
            if (
                results["chunks"]
                and results["chunks"][0]["attrs"]["__interval_key"]
                != attrs["__interval_key"]
            ):
                self._flush_statistics(algo, results, collected_results)
            results["chunks"].append(interval)

            # Collapse compatible intervals to keep the buffered state minimal.
            if len(results["chunks"]) > 1:
                results["chunks"] = [
                    _merge_statistics(results["chunks"], variables=None)
                ]
            if self._statistics_ready(results["chunks"][0]):
                self._flush_statistics(algo, results, collected_results)
        if results["last"] and results["chunks"]:
            self._flush_statistics(algo, results, collected_results)

    def _statistics_ready(self, payload: _Results) -> bool:
        """Whether a reduced count interval has already reached its limit."""
        return payload["attrs"]["n_states"] == self.n_states_per_file

    def _write_file(
        self,
        engine: Engine,
        algo: Algorithm,
        payload: _Results,
        write_nc_pars: dict[str, Any],
        collected_results: Dict[str, Any],
    ) -> None:
        """Claim a unique run-local path and submit it in the shared write batch."""
        fpath = self._get_fpath(payload["attrs"])
        destination = fpath.resolve()
        destinations = collected_results.setdefault("__output_interval_paths", set())
        if destination in destinations:
            raise ValueError(
                f"{self.output.name}: Duplicate output destination '{destination}'"
            )
        destinations.add(destination)

        # Draining the batch must not release paths already claimed in this run.
        writes = collected_results.setdefault(_OUTPUT_WRITE_FUTURES, {})
        writes[destination] = self.output._submit_file(
            engine, algo, fpath, payload, write_nc_pars
        )
        if len(writes) >= engine.n_workers:
            engine.await_results(list(writes.values()))
            writes.clear()

    def _flush(
        self,
        algo: Algorithm,
        results: dict[str, Any],
        collected_results: Dict[str, Any],
    ) -> None:
        """Submit complete intervals and retain only their unfinished remainder."""
        engine = get_engine(error=False)
        if engine is None:
            raise RuntimeError(
                f"{self.output.name}: File writing requires an active engine"
            )
        chunks = results["chunks"]
        payload = chunks[0] if len(chunks) == 1 else _combine_chunks(chunks)
        n_states = len(payload["coords"][FC.STATE])
        start = 0
        while start < n_states:
            remaining = payload["coords"][FC.STATE][start:]
            size = self._file_size(remaining)
            if (
                not results["last"]
                and size == len(remaining)
                and not self._ready([_select_states(payload, start, n_states)])
            ):
                break

            # Keep each submitted file independent of the retained run buffer.
            selected = _select_states(
                payload, start, start + size, copy=size < n_states
            )
            selected["attrs"].update(index=results["index"], n_states=size)
            self._file_attrs(selected)
            self._write_file(
                engine, algo, selected, results["write_nc_pars"], collected_results
            )
            results["index"] += 1
            start += size
        results["chunks"] = (
            [_select_states(payload, start, n_states, copy=True)]
            if start < n_states
            else []
        )

    def collect_states(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        index: int,
        chunk: Any,
        collected_results: Dict[str, Any],
    ) -> None:
        """Buffer one ordered state slab and submit each completed interval."""
        results = collected_results.setdefault(
            self._buffer_key,
            dict(
                chunks=[],
                index=0,
                next_chunk=0,
                state_offset=0,
                last=False,
                last_state=None,
                write_nc_pars=collected_results[self.output.var("write_nc_pars")],
            ),
        )
        expected = results["next_chunk"]
        if index != expected or index >= n_chunks_states:
            raise ValueError(
                f"{self.output.name}: Unexpected state chunk {index}, expected {expected}"
            )
        results["next_chunk"] += 1
        results["last"] = results["next_chunk"] == n_chunks_states
        if "intervals" in chunk:
            self._append_intervals(algo, results, chunk, collected_results)
            results["state_offset"] += sum(
                interval["attrs"]["__interval_n_states"]
                for interval in chunk["intervals"]
            )
        else:
            payload: _Results = chunk
            states = payload["coords"][FC.STATE]
            if not len(states):
                raise ValueError(
                    f"{self.output.name}: Cannot write an empty state chunk"
                )
            self._validate_chunk(payload, results["last_state"])
            results["last_state"] = states[-1]
            results["state_offset"] += len(states)
            results["chunks"].append(payload)
            if self._ready(results["chunks"]) or results["last"]:
                self._flush(algo, results, collected_results)

    def finalize_results(
        self,
        n_chunks_states: int,
        collected_results: Dict[str, Any],
    ) -> None:
        """Complete pending files, validate slabs and remove the writer buffer.

        Parameters
        ----------
        n_chunks_states
            Expected number of complete state slabs.
        collected_results
            Run-local writer buffers and pending file jobs.

        Raises
        ------
        ValueError
            If not all expected state slabs were received.
        """
        collected_results.pop(self.output.var("write_nc_pars"))
        results = collected_results.pop(self._buffer_key, None)
        if n_chunks_states and (
            results is None or results["next_chunk"] != n_chunks_states
        ):
            raise ValueError(f"{self.output.name}: Missing result chunks")
        writes = collected_results.get(_OUTPUT_WRITE_FUTURES)
        if writes:
            engine = get_engine()
            assert engine is not None
            engine.await_results(list(writes.values()))
        collected_results.pop(_OUTPUT_WRITE_FUTURES, None)
        collected_results.pop("__output_interval_paths", None)


class _ResultsPeriodWriter(_ResultsCountWriter):
    """Calendar boundaries shared by buffered farm and point writers.

    Configure chronological calendar-period files.

    Raises
    ------
    ValueError
        If the period is unsupported.
    """

    def __init__(
        self,
        output: _ResultsWriterOutput,
        *,
        period: Literal["day", "week", "month", "year"],
        base_name: str | Path,
    ) -> None:
        """
        Parameters
        ----------
        output
            Owning concrete results output.
        period
            Day, Monday-to-Sunday ISO week, month or year. States must be
            nondecreasing non-NaT ``numpy.datetime64`` values. Empty periods
            produce no files.
        base_name
            File prefix followed by a calendar date or period.
        """
        if period not in {"day", "week", "month", "year"}:
            raise ValueError(
                f"Invalid period '{period}'; expected day, week, month or year"
            )
        super().__init__(
            output,
            base_name,
            n_states_per_file=1,
        )
        self.period = period

    def _validate_chunk(self, chunk: _Results, previous: np.generic | None) -> None:
        """Require finite datetime coordinates in nondecreasing state order."""
        states = chunk["coords"][FC.STATE]
        if not np.issubdtype(states.dtype, np.datetime64):
            raise ValueError(
                f"{self.output.name}: State coordinates must be datetime64 values"
            )
        if np.any(np.isnat(states)):
            raise ValueError(
                f"{self.output.name}: State coordinates must not contain NaT"
            )
        if np.any(states[1:] < states[:-1]) or (
            previous is not None and states[0] < previous
        ):
            raise ValueError(
                f"{self.output.name}: State coordinates must be chronological"
            )

    def _next_period(self, first_time: np.datetime64) -> np.datetime64:
        """Return the exclusive calendar boundary following the first sample."""
        day = first_time.astype("datetime64[D]")
        if self.period == "week":
            weekday = (int(day.astype(np.int64)) + 3) % 7
            return day + np.timedelta64(7 - weekday, "D")
        unit = {"day": "D", "month": "M", "year": "Y"}[self.period]
        return first_time.astype(f"datetime64[{unit}]") + np.timedelta64(1, unit)

    def _interval_size(self, states: np.ndarray, offset: int) -> int:
        """Partition worker samples at calendar boundaries."""
        return self._file_size(states)

    def _interval_key(self, first: np.generic, offset: int) -> str:
        """Identify a calendar interval by its exclusive upper boundary."""
        return str(self._next_period(first))

    def _statistics_ready(self, payload: _Results) -> bool:
        """A calendar interval closes only on a later period or the last slab."""
        return False

    def _ready(self, chunks: list[_Results]) -> bool:
        """Check whether buffered states have crossed a calendar boundary."""
        first = chunks[0]["coords"][FC.STATE][0]
        latest = chunks[-1]["coords"][FC.STATE][-1]
        return bool(latest >= self._next_period(first))

    def _file_size(self, states: np.ndarray) -> int:
        """Count buffered samples belonging to the first calendar period."""
        return int(np.searchsorted(states, self._next_period(states[0]), side="left"))

    def _file_attrs(self, payload: _Results) -> None:
        """Attach calendar and ISO fields determined by the interval's first state."""
        date = payload["coords"][FC.STATE][0].astype("datetime64[D]").astype(object)
        iso = date.isocalendar()
        payload["attrs"].update(
            period=self.period,
            year=date.year,
            month=date.month,
            day=date.day,
            week=iso.week,
            iso_year=iso.year,
        )

    def _get_fpath(self, attrs: dict[str, Any]) -> Path:
        """Resolve a calendar filename, using the ISO year for week suffixes."""
        if self.period == "day":
            suffix = f"{attrs['year']}-{attrs['month']:02d}-{attrs['day']:02d}"
        elif self.period == "week":
            suffix = f"{attrs['iso_year']}-W{attrs['week']:02d}"
        elif self.period == "month":
            suffix = f"{attrs['year']}-{attrs['month']:02d}"
        else:
            suffix = str(attrs["year"])
        return self.output.get_fpath(f"{self.base_name}_{suffix}.nc")
