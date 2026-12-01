"""Single-file, chunk-local and calendar-period NetCDF farm writers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import foxes.constants as FC
from foxes.core import Output, get_engine
from foxes.utils import Dict, write_nc

from ._aggregation import _state_statistics
from ._result_data import _Results, _data_to_nc, _select_states
from ._result_writers import _ResultsCountWriter, _ResultsPeriodWriter
from .farm_results import FarmResultsOutput, _shared_farm_variables

if TYPE_CHECKING:
    from xarray import Dataset

    from foxes.core import Algorithm, Engine
    from foxes.core.data import FData, MData, TData


class FarmResultsWriter(FarmResultsOutput):
    """Selected farm results written to one NetCDF file.

    Reuse the collector's field selection, units and turbine/state aggregation.
    Finalization writes the assembled dataset on the parent and returns no
    dataset. Compose with a collector when an in-memory result is also needed.
    Without aggregation, all selected state/turbine data is retained until
    finalization; state aggregation retains sufficient statistics instead.
    File-writing errors propagate to the caller.
    """

    def __init__(
        self,
        file_name: str | Path,
        write_nc_pars: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        file_name
            Destination filename, resolved through the output path options.
            No chunk index or calendar suffix is appended.
        write_nc_pars
            Options forwarded to ``foxes.utils.write_nc``. Verbosity inherits
            the executing algorithm unless explicitly overridden.
        kwargs
            Field selection, metadata, ``aggregate_turbines``,
            ``aggregate_states`` and path options for ``FarmResultsOutput``.
        """
        self.file_name = file_name
        self.write_nc_pars = {} if write_nc_pars is None else dict(write_nc_pars)
        super().__init__(**kwargs)

    def get_initial_collected_results(
        self,
        algo: Algorithm,
        model_data: Dataset | None = None,
        farm_data: Dataset | None = None,
        point_data: Dataset | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Retain the original NetCDF options for parent-side finalization.

        Parameters
        ----------
        algo
            Executing algorithm.
        model_data
            Initial model dataset passed to the base output hook.
        farm_data
            Initial or supplied farm fields.
        point_data
            Initial target dataset, or ``None`` for farm calculations.
        extra_data
            Additional non-array calculation inputs.

        Returns
        -------
        output_results
            Run-local results borrowing this writer's NetCDF options under
            a model-private key.
        """
        results = super().get_initial_collected_results(
            algo, model_data, farm_data, point_data, extra_data
        )
        dict.update(results, {self.var("write_nc_pars"): self.write_nc_pars})
        return results

    def set_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Remove parent-only NetCDF options from the running writer.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Lifecycle stash preserving the original options, or ``None``
            to discard the model's reference during execution.
        sel
            Selected states for this calculation.
        verbosity
            Lifecycle diagnostic level.
        """
        super().set_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            data_stash[self.name]["write_nc_pars"] = self.write_nc_pars
        del self.write_nc_pars

    def unset_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Restore NetCDF options after execution, including failed writes.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Lifecycle stash owning the original options, or ``None``.
        sel
            Selected states for this calculation.
        verbosity
            Lifecycle diagnostic level.
        """
        super().unset_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            self.write_nc_pars = data_stash[self.name].pop("write_nc_pars")

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Write one assembled farm dataset and consume this writer's results.

        Parameters
        ----------
        algo
            Algorithm supplying farm metadata and default writing verbosity.
        n_chunks_states
            Total state chunks assembled by the inherited collector.
        n_chunks_targets
            Total target chunks; farm fields use the first target chunk only.
        collected_results
            Run-local results. This writer removes its private options and
            dataset while leaving other collectors and writers unchanged.
        """
        results = super().finalize_results(
            algo, n_chunks_states, n_chunks_targets, collected_results
        )
        options = {
            "verbosity": algo.verbosity,
            **collected_results.pop(self.var("write_nc_pars")),
        }
        data = results.pop(self.get_result_key(self._results_key))
        write_nc(data, self.get_fpath(self.file_name), **options)
        return results


class FarmResultsCountWriter(FarmResultsOutput):
    """Farm files with a fixed state limit, independent of engine chunk sizes.

    Configure count-limited farm files.

    Raises
    ------
    ValueError
        If ``n_states_per_file`` is not a positive integer.
    """

    _RESULTS = FC.FARM_RESULTS

    @property
    def _result_key(self) -> str:
        """Use the inherited farm key rather than allocating a writer buffer."""
        return self._results_key

    def __init__(
        self,
        base_name: str | Path,
        n_states_per_file: int,
        write_nc_pars: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        base_name
            File prefix; filenames append ``_<file index:06d>.nc``.
        n_states_per_file
            Positive integer limit. Every file except the last has this many states.
        write_nc_pars
            Keyword arguments forwarded to ``foxes.utils.write_nc`` for every file.
            Verbosity defaults to the executing algorithm's level.
        kwargs
            Field selection, ``aggregate_turbines``, ``aggregate_states``,
            metadata and path options for ``FarmResultsOutput``.
        """
        self.base_name = base_name
        self.n_states_per_file = n_states_per_file
        self.write_nc_pars = {} if write_nc_pars is None else dict(write_nc_pars)
        super().__init__(**kwargs)
        self._count_writer = self._make_count_writer(base_name, n_states_per_file)

    def _make_count_writer(
        self, base_name: str | Path, n_states_per_file: int
    ) -> _ResultsCountWriter:
        """Create the count-interval policy used by this output."""
        return _ResultsCountWriter(self, base_name, n_states_per_file)

    def get_initial_collected_results(
        self,
        algo: Algorithm,
        model_data: Dataset | None = None,
        farm_data: Dataset | None = None,
        point_data: Dataset | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Store file options in the parent-owned results mapping.

        Parameters
        ----------
        algo
            Executing algorithm.
        model_data
            Initial model data passed to the base output hook.
        farm_data
            Initial farm data passed to the base output hook.
        point_data
            Initial target data, or ``None`` for farm calculations.
        extra_data
            Additional non-array calculation inputs.

        Returns
        -------
        collected_results
            Initial collected results with this writer's NetCDF options.
        """
        results = super().get_initial_collected_results(
            algo, model_data, farm_data, point_data, extra_data
        )
        self._count_writer.add_initial_collected_results(results)
        return results

    def set_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Move file options off the output while workers execute.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Lifecycle storage, or ``None`` to retain model state.
        sel
            Selected states for this calculation, if any.
        verbosity
            Lifecycle reporting level.
        """
        super().set_running(algo, data_stash, sel, verbosity)
        self._count_writer.set_running(data_stash)

    def unset_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Restore file options after workers finish.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Lifecycle storage containing this writer's options.
        sel
            Selected states for this calculation, if any.
        verbosity
            Lifecycle reporting level.
        """
        super().unset_running(algo, data_stash, sel, verbosity)
        self._count_writer.unset_running(data_stash)

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Add selected fields to the shared farm payload for this writer.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            Chunk metadata and state coordinates.
        fdata
            Farm-ordered arrays selected for this writer.
        tdata
            Unused target data; may be ``None``.
        model_results
            Unused model return values.
        chunk_results
            Shared payloads to update, or ``None`` to create a mapping.

        Returns
        -------
        chunk_results
            The shared farm result mapping, extended under its domain result key.
        """
        # Preserve the shared mapping before adding this writer's selected fields.
        chunk_results = Output.calculate(
            self, algo, mdata, fdata, tdata, model_results, chunk_results
        )
        if mdata.chunki_points not in (None, 0):
            return chunk_results

        # Use interval statistics until another output needs the shared raw fields.
        existing = chunk_results.get(self._results_key)
        if self.aggregate_states and existing is None:
            payload = self._collect_chunk(algo, mdata, fdata, reduce_states=False)
            chunk_results[self._results_key] = self._count_writer._state_intervals(
                mdata, payload
            )
        elif (
            self.aggregate_states
            and existing is not None
            and FC.STATE not in existing.get("coords", {})
        ):
            previous = _shared_farm_variables(existing)
            selected = (
                list(fdata) if self.fdata_variables is None else self.fdata_variables
            )
            variables = list(dict.fromkeys([*previous, *selected]))
            payload = self._collect_chunk(
                algo, mdata, fdata, reduce_states=False, variables=variables
            )
            chunk_results[self._results_key] = payload
        else:
            payload = self._collect_chunk(
                algo,
                mdata,
                fdata,
                existing_results=existing,
                reduce_states=False,
            )
            chunk_results[self._results_key] = payload
        return chunk_results

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Collect the inherited farm payload without creating a writer buffer."""
        FarmResultsOutput.collect_results(
            self,
            algo,
            n_chunks_states,
            n_chunks_targets,
            new_chunk_results,
            collected_results,
        )

    def _state_intervals(self, payload: _Results, state_offset: int) -> dict[str, Any]:
        """Reduce each state interval from the inherited farm payload."""
        states = payload["coords"][FC.STATE]
        if not len(states):
            raise ValueError(f"{self.name}: Cannot write an empty state chunk")
        writer = self._count_writer
        writer._validate_chunk(payload, None)
        intervals = []
        start = 0
        while start < len(states):
            size = writer._interval_size(states[start:], state_offset + start)
            selected = _select_states(payload, start, start + size)
            writer._file_attrs(selected)
            stats = _state_statistics(selected)
            stats["attrs"].update(
                __interval_key=writer._interval_key(
                    states[start], state_offset + start
                ),
                __interval_first=states[start],
                __interval_last=states[start + size - 1],
                __interval_n_states=size,
            )
            intervals.append(stats)
            start += size
        return {"intervals": intervals}

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Write files from shared farm chunks without returning a farm dataset."""
        write_nc_pars = collected_results.pop(self.var("write_nc_pars"))
        chunks = collected_results.get(self._results_key, {})
        ordered = []
        for index in range(n_chunks_states):
            key = (index, 0)
            if key not in chunks:
                raise ValueError(f"{self.name}: Missing result chunk {key}")
            ordered.append(chunks[key])

        futures: list[Any] = []
        engine = get_engine(error=False)
        if ordered and engine is None:
            raise RuntimeError(f"{self.name}: File writing requires an active engine")
        results = dict(
            chunks=[],
            index=0,
            next_chunk=0,
            futures=futures,
            last=False,
            last_state=None,
            write_nc_pars=write_nc_pars,
        )
        state_offset = 0
        for index, chunk in enumerate(ordered):
            results["next_chunk"] = index + 1
            results["last"] = results["next_chunk"] == n_chunks_states
            if self.aggregate_states:
                intervals = (
                    chunk
                    if "intervals" in chunk
                    else self._state_intervals(chunk, state_offset)
                )
                self._count_writer._append_intervals(algo, results, intervals)
            else:
                states = chunk["coords"][FC.STATE]
                if not len(states):
                    raise ValueError(f"{self.name}: Cannot write an empty state chunk")
                self._count_writer._validate_chunk(chunk, results["last_state"])
                results["last_state"] = states[-1]
                results["chunks"].append(chunk)
                if self._count_writer._ready(results["chunks"]) or results["last"]:
                    self._count_writer._flush(algo, results)
            state_offset += (
                sum(
                    interval["attrs"]["__interval_n_states"]
                    for interval in chunk["intervals"]
                )
                if "intervals" in chunk
                else len(chunk["coords"][FC.STATE])
            )

        if engine is not None:
            engine.await_results(futures)
        elif futures:
            raise RuntimeError(f"{self.name}: File writing requires an active engine")
        return Output.finalize_results(
            self, algo, n_chunks_states, n_chunks_targets, collected_results
        )

    def _submit_file(
        self,
        engine: Engine,
        algo: Algorithm,
        fpath: Path,
        payload: _Results,
        write_nc_pars: dict[str, Any],
    ) -> Any:
        if self.aggregate_states:
            payload = self._file_payload(algo, payload)
        payload = self._select_result_fields(payload)
        payload["attrs"]["base_name"] = str(self.base_name)
        return engine.submit(
            _data_to_nc,
            fpath,
            payload,
            *self._metadata(algo),
            {"verbosity": algo.verbosity, **write_nc_pars},
        )


class FarmResultsChunkWriter(FarmResultsOutput):
    """One NetCDF file per engine state chunk, without a returned dataset.

    Configure per-chunk farm files.
    """

    def __init__(
        self,
        base_name: str | Path,
        write_nc_pars: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        base_name
            File prefix; filenames append ``_<state chunk index:06d>.nc``.
        write_nc_pars
            Keyword arguments forwarded to ``foxes.utils.write_nc``.
            Verbosity defaults to the executing algorithm's level.
        kwargs
            Field selection, ``aggregate_turbines``, ``aggregate_states``,
            metadata and path options for ``FarmResultsOutput``.
        """
        # Retain independent file options for this writer.
        self.base_name = base_name
        self.write_nc_pars = {} if write_nc_pars is None else dict(write_nc_pars)
        super().__init__(**kwargs)

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Write this chunk's selected farm arrays and preserve shared results.

        Parameters
        ----------
        algo
            The calculation algorithm and farm metadata.
        mdata
            Chunk indices, counts and state coordinates.
        fdata
            Farm-ordered arrays to select and write.
        tdata
            Unused target data; may be ``None``.
        model_results
            Unused model return values.
        chunk_results
            Shared results, returned unchanged or created when ``None``.

        Returns
        -------
        chunk_results
            The shared mapping, without an additional in-memory farm dataset.

        Notes
        -----
        Write failures propagate from the worker. Files contain the base name,
        chunk indices and total chunk counts as attributes.
        """
        # Add this writer's fields to the shared farm payload.
        chunk_results = super().calculate(
            algo, mdata, fdata, tdata, model_results, chunk_results
        )
        if mdata.chunki_points not in (None, 0):
            return chunk_results
        payload = chunk_results[self._results_key]
        if self.aggregate_states:
            payload = self._file_payload(algo, payload)

        # Write only this writer's selected fields from the shared payload.
        payload = self._select_result_fields(payload)
        payload["attrs"].update(
            base_name=str(self.base_name),
            chunki_states=mdata.chunki_states,
            chunki_points=mdata.chunki_points,
            n_chunks_states=mdata.n_chunks_states,
            n_chunks_points=mdata.n_chunks_points,
        )

        # Write in the chunk worker before returning other outputs' payloads.
        if mdata.chunki_states is None:
            raise ValueError(f"{self.name}: Missing state chunk index")
        fpath = self.get_fpath(f"{self.base_name}_{mdata.chunki_states:06d}.nc")
        options = {"verbosity": algo.verbosity, **self.write_nc_pars}
        _data_to_nc(fpath, payload, *self._metadata(algo), options)
        return chunk_results

    collect_results = Output.collect_results
    finalize_results = Output.finalize_results


class FarmResultsPeriodWriter(FarmResultsCountWriter):
    """Farm files grouped by calendar day, ISO week, month or year."""

    def __init__(
        self,
        base_name: str | Path,
        *,
        period: Literal["day", "week", "month", "year"],
        write_nc_pars: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        base_name
            File prefix followed by a calendar date or period.
        period
            Calendar boundary used to partition files.
        write_nc_pars
            Options forwarded to ``foxes.utils.write_nc``.
        kwargs
            Field selection, aggregation and path options for
            ``FarmResultsOutput``.
        """
        self.period = period
        super().__init__(
            base_name,
            n_states_per_file=1,
            write_nc_pars=write_nc_pars,
            **kwargs,
        )

    def _make_count_writer(
        self, base_name: str | Path, n_states_per_file: int
    ) -> _ResultsCountWriter:
        """Create the calendar-period interval policy used by this output."""
        return _ResultsPeriodWriter(self, period=self.period, base_name=base_name)
