"""Engine-chunk and calendar-period NetCDF point writer policies."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from xarray import Dataset

import foxes.constants as FC
import foxes.variables as FV
from foxes.core import Output
from foxes.utils import Dict, write_nc

from ._aggregation import _merge_statistics
from ._result_data import _Results, _combine_chunks
from ._result_writers import _ResultsCountWriter, _ResultsPeriodWriter
from ._units import _set_units
from .point_results import PointResultsOutput

if TYPE_CHECKING:
    from foxes.core import Algorithm, Engine, FData, MData, TData


def _point_data_to_nc(
    fpath: Path, payload: _Results, write_nc_pars: dict[str, Any]
) -> None:
    """Write selected point fields with every retained target-point position."""
    dataset = Dataset(
        data_vars=payload["data_vars"], coords=payload["coords"], attrs=payload["attrs"]
    ).set_coords([FV.X, FV.Y, FV.H])
    _set_units(dataset)
    write_nc(ds=dataset, fpath=fpath, **write_nc_pars)


class PointResultsWriter(PointResultsOutput):
    """Selected point results written to one NetCDF file.

    The writer uses the collector's field selection and aggregation and writes
    during parent-side finalization. Files retain the target-point axis rather
    than selecting its first position. It shares the aggregation-specific
    intermediate key with other point outputs and returns no dataset.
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
            Field selection, metadata, ``aggregate_points``,
            ``aggregate_states`` and path options for ``PointResultsOutput``.
        """
        # Retain file options before configuring the inherited collector.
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
        """Retain NetCDF options for parent-side finalization.

        Parameters
        ----------
        algo
            Executing algorithm.
        model_data
            Initial model dataset passed to the base output hook.
        farm_data
            Initial farm fields.
        point_data
            Initial target dataset.
        extra_data
            Additional non-array calculation inputs.

        Returns
        -------
        output_results
            Run-local results containing this writer's NetCDF options.
        """
        # Keep write options in run-local results for parent-side finalization.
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
        """Move parent-only NetCDF options into the lifecycle stash.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Lifecycle storage preserving writer options, or ``None``.
        sel
            Selected states for this calculation.
        verbosity
            Lifecycle reporting level.
        """
        # Keep NetCDF options off the output while workers run.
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
            Lifecycle storage containing the original writer options, or
            ``None``.
        sel
            Selected states for this calculation.
        verbosity
            Lifecycle reporting level.
        """
        # Restore the original options after execution.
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
        """Write selected point fields without consuming shared point chunks.

        Parameters
        ----------
        algo
            Algorithm supplying default writing verbosity.
        n_chunks_states
            Total state chunks assembled by the inherited collector.
        n_chunks_targets
            Total target chunks assembled by the inherited collector.
        collected_results
            Run-local results. This writer removes only its private write options.

        Returns
        -------
        output_results
            An empty mapping; this writer returns no dataset.
        """
        # Borrow the collector's chunks without consuming another output's fields.
        data = self._create_dataset(
            collected_results[self._results_key],
            n_chunks_states,
            n_chunks_targets,
            public=False,
        )
        options = {
            "verbosity": algo.verbosity,
            **collected_results.pop(self.var("write_nc_pars")),
        }
        write_nc(ds=data, fpath=self.get_fpath(self.file_name), **options)
        return Output.finalize_results(
            self, algo, n_chunks_states, n_chunks_targets, collected_results
        )


class PointResultsCountWriter(PointResultsOutput):
    """Point files with a fixed state limit, containing every engine target tile.

    Unaggregated files retain ``(state, target, target_point)`` coordinates and fields,
    including every target point rather than selecting target point zero.
    Complete files are submitted once their last state's target tiles have
    arrived and finished before the calculation returns.
    A second count or calendar write to the same resolved path in one run
    raises ``ValueError`` before it can overwrite the first file.

    Configure count-limited point files.

    Raises
    ------
    ValueError
        If the state limit is not a positive integer.
    """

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
            Positive integer state limit, except for the final file.
        write_nc_pars
            Options for ``foxes.utils.write_nc``, inheriting algorithm verbosity.
        kwargs
            Field selection, ``aggregate_points``, ``aggregate_states`` and
            path options for ``PointResultsOutput``.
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
            Initial target data.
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

    def _submit_file(
        self,
        engine: Engine,
        algo: Algorithm,
        fpath: Path,
        payload: _Results,
        write_nc_pars: dict[str, Any],
    ) -> Any:
        payload = self._file_payload(payload)
        payload = self._select_result_fields(payload)
        return engine.submit(
            _point_data_to_nc,
            fpath,
            payload,
            {"verbosity": algo.verbosity, **write_nc_pars},
        )

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Extend shared point data with the fields needed by this file policy.

        Parameters
        ----------
        algo
            Executing algorithm.
        mdata
            State labels, offsets and engine chunk indices.
        fdata
            Farm inputs used only when point calculation is required.
        tdata
            Supplied target data, or ``None`` to reuse or evaluate configured points.
        model_results
            Point model returns when targets are supplied.
        chunk_results
            Shared chunk-result mapping, or ``None`` to create it.

        Returns
        -------
        chunk_results
            Shared point data extended with this writer's fields. Standalone
            means retain file-interval statistics; mixed consumers share the
            state histories needed for their independent reductions.
        """
        results = Output.calculate(
            self, algo, mdata, fdata, tdata, model_results, chunk_results
        )
        if tdata is None:
            model_results = {}
        targets = self._get_point_data(algo, mdata, fdata, tdata)
        existing = results.get(self._results_key)
        payload = self._collect_chunk(
            mdata,
            targets,
            model_results,
            existing,
            reduce_states=False,
        )
        if self.aggregate_states and existing is None:
            payload = self._count_writer._state_intervals(
                self._as_result_data({(0, 0): payload}, 1, 1),
                mdata.states_i0(counter=True),
            )
        results[self._results_key] = payload
        return results

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Submit ready file intervals once their state chunks have all targets.

        Parameters
        ----------
        algo
            Executing algorithm supplying the default write verbosity.
        n_chunks_states
            Total state chunks; the last chunk closes any unfinished interval.
        n_chunks_targets
            Number of target tiles required for each state chunk.
        new_chunk_results
            Pending results; this writer removes its point result key.
        collected_results
            Run-local tile and interval buffers and outstanding file jobs.

        Raises
        ------
        ValueError
            If a target tile has an invalid index or is out of order.
        """
        additions = new_chunk_results.pop(self._results_key, None)
        if additions is None:
            return
        slab = collected_results.setdefault(
            self.var("file_tiles"), dict(state=0, tiles=[])
        )
        tiles = slab["tiles"]
        for index, tile in additions.items():
            if index != (slab["state"], len(tiles)) or index[0] >= n_chunks_states:
                raise ValueError(f"{self.name}: Unexpected point chunk {index}")
            tiles.append(tile)
            if len(tiles) == n_chunks_targets:
                payload = self._file_slab(
                    tiles, self._count_writer.state_offset(collected_results)
                )
                self._count_writer.collect_states(
                    algo, n_chunks_states, slab["state"], payload, collected_results
                )
                slab["state"] += 1
                tiles.clear()

    def _file_slab(
        self, tiles: list[Any], offset: int
    ) -> _Results | dict[str, list[_Results]]:
        """Assemble a state chunk's target tiles with this writer's selected fields."""
        if self.aggregate_states:
            # A sibling may need histories for only some of these tiles.
            intervals = [
                tile["intervals"]
                if "intervals" in tile
                else self._count_writer._state_intervals(
                    self._as_result_data(
                        {(0, 0): self._select_chunk_fields(tile)}, 1, 1
                    ),
                    offset,
                )["intervals"]
                for tile in tiles
            ]
            return dict(
                intervals=[
                    _combine_chunks(
                        [self._select_statistic_fields(tile) for tile in interval],
                        FC.TARGET,
                    )
                    for interval in zip(*intervals, strict=True)
                ]
            )
        if self.aggregate_points:
            payload = _merge_statistics(
                [self._select_statistic_fields(tile) for tile in tiles]
            )
        else:
            payload = self._as_result_data(
                {
                    (0, i): self._select_chunk_fields(tile)
                    for i, tile in enumerate(tiles)
                },
                1,
                len(tiles),
            )
        payload["attrs"]["base_name"] = str(self.base_name)
        return payload

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Finish file jobs without consuming sibling results.

        Parameters
        ----------
        algo
            Executing algorithm.
        n_chunks_states
            Total engine state chunks.
        n_chunks_targets
            Total target tiles per state chunk.
        collected_results
            Run-local writer buffers and outstanding file jobs.

        Returns
        -------
        output_results
            An empty mapping; files are the only final results.

        Raises
        ------
        ValueError
            If a required state/target tile is missing.
        """
        slab = collected_results.pop(self.var("file_tiles"), None)
        if n_chunks_states and (slab is None or slab["state"] != n_chunks_states):
            raise ValueError(f"{self.name}: Missing point result chunks")
        self._count_writer.finalize_results(n_chunks_states, collected_results)
        return Output.finalize_results(
            self, algo, n_chunks_states, n_chunks_targets, collected_results
        )


class PointResultsChunkWriter(PointResultsOutput):
    """One file per engine-supplied state/target chunk, written in its worker.

    Filenames end in ``_<state chunk:06d>_<target chunk:06d>.nc``. Fields and
    geometry retain every target-point position without rechunking. Requested
    aggregation removes the corresponding state/target dimensions of this tile.

    Configure engine-chunk point files.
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
            Filename prefix followed by both six-digit engine chunk indices.
        write_nc_pars
            Options for ``foxes.utils.write_nc``, inheriting algorithm verbosity.
        kwargs
            Field selection, ``aggregate_points``, ``aggregate_states`` and
            path options for ``PointResultsOutput``.
        """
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
        """Write selected fields from the supplied chunk and preserve shared results.

        Parameters
        ----------
        algo
            Executing algorithm, supplying inherited write verbosity.
        mdata
            Engine-supplied state and target chunk indices and totals.
        fdata
            Farm data, unused by this writer.
        tdata
            Required engine-supplied target chunk, read without mutation.
        model_results
            Calculated point fields.
        chunk_results
            Shared output mapping or ``None``.

        Returns
        -------
        chunk_results
            Shared mapping without any additional in-memory point dataset.

        Raises
        ------
        ValueError
            If target data or either engine chunk index is missing.

        Notes
        -----
        Worker write exceptions propagate directly.
        """
        # Keep worker-written arrays out of the parent transport.
        results = super().calculate(algo, mdata, fdata, tdata, model_results)
        if mdata.chunki_states is None or mdata.chunki_points is None:
            raise ValueError(f"{self.name}: Missing state or target chunk index")
        payload = results[self._results_key]
        if "values" in payload:
            payload = self._as_result_data({(0, 0): payload}, 1, 1)
        payload = self._file_payload(payload)
        payload = self._select_result_fields(payload)
        payload["attrs"].update(
            base_name=str(self.base_name),
            chunki_states=mdata.chunki_states,
            chunki_points=mdata.chunki_points,
            n_chunks_states=mdata.n_chunks_states,
            n_chunks_points=mdata.n_chunks_points,
        )
        path = self.get_fpath(
            f"{self.base_name}_{mdata.chunki_states:06d}_{mdata.chunki_points:06d}.nc"
        )
        _point_data_to_nc(
            path, payload, {"verbosity": algo.verbosity, **self.write_nc_pars}
        )
        return Dict() if chunk_results is None else chunk_results

    collect_results = Output.collect_results
    finalize_results = Output.finalize_results


class PointResultsPeriodWriter(PointResultsCountWriter):
    """Point files grouped by calendar day, ISO week, month or year.

    Each file contains every target tile for its states, preserving all target
    points and state-dependent geometry. Chronology and filenames follow the
    same calendar policy as farm-result writers. A period is submitted when
    a later period arrives or the run ends.
    A second count or calendar write to the same resolved path in one run
    raises ``ValueError`` before it can overwrite the first file.
    """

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
            ``PointResultsOutput``.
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
