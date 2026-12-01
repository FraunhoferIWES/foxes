"""Engine-chunk and calendar-period NetCDF point writer policies."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from xarray import Dataset

import foxes.constants as FC
import foxes.variables as FV
from foxes.core import Output
from foxes.utils import Dict, write_nc

from ._aggregation import _merge_statistics, _point_spatial_statistics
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

    The writer assembles the same dataset as ``PointResultsOutput`` and writes it
    during parent-side finalization. Unaggregated results retain every target
    point. Its output-private collection key keeps its chunks independent from
    point collectors, and file-writing errors propagate to the caller.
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

    @property
    def _collection_key(self) -> str:
        """Keep this writer's chunks separate from point collectors."""
        return self.var(FC.POINT_RESULTS)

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
        """Write the assembled point dataset and consume this writer's results.

        Parameters
        ----------
        algo
            Algorithm supplying default writing verbosity.
        n_chunks_states
            Total state chunks assembled by the inherited collector.
        n_chunks_targets
            Total target chunks assembled by the inherited collector.
        collected_results
            Run-local results. This writer removes its private options and
            dataset while leaving other outputs unchanged.

        Returns
        -------
        output_results
            Results from other outputs; this writer returns no dataset.
        """
        # Assemble the selected result and write it once on the parent.
        results = super().finalize_results(
            algo, n_chunks_states, n_chunks_targets, collected_results
        )
        options = {
            "verbosity": algo.verbosity,
            **collected_results.pop(self.var("write_nc_pars")),
        }
        data = results.pop(self._public_key)
        write_nc(ds=data, fpath=self.get_fpath(self.file_name), **options)
        return results


class PointResultsCountWriter(PointResultsOutput):
    """Point files with a fixed state limit, containing every engine target tile.

    Unaggregated files retain ``(state, target, target_point)`` coordinates and fields,
    including every target point rather than selecting target point zero.

    Configure count-limited point files.

    Raises
    ------
    ValueError
        If the state limit is not a positive integer.
    """

    _RESULTS = FC.POINT_RESULTS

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
        self._tiles_key = self.var("point_tiles")

    def _make_count_writer(
        self, base_name: str | Path, n_states_per_file: int
    ) -> _ResultsCountWriter:
        """Create the count-interval policy used by this output."""
        return _ResultsCountWriter(self, base_name, n_states_per_file)

    @property
    def _result_key(self) -> str:
        """Return the private point payload key."""
        return self.var(self._RESULTS)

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

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Collect an independent payload from the engine's target-data chunk.

        Parameters
        ----------
        algo
            Executing algorithm.
        mdata
            Engine state and target chunk metadata.
        fdata
            Farm fields, unused by this point writer.
        tdata
            Required target data, read without mutation.
        model_results
            Calculated point fields.
        chunk_results
            Shared output mapping or ``None``.

        Returns
        -------
        chunk_results
            Shared results with this writer's private point payload.

        Raises
        ------
        ValueError
            If target data is missing.
        """
        if tdata is None:
            raise ValueError(f"{self.name}: Point output requires target data")
        results = Output.calculate(
            self, algo, mdata, fdata, tdata, model_results, chunk_results
        )
        raw = self._collect_chunk(mdata, tdata, model_results)
        if self.aggregate_points or self.aggregate_states:
            payload = self._as_result_data({(0, 0): raw}, 1, 1)
            payload["attrs"]["base_name"] = str(self.base_name)
            results[self._result_key] = (
                self._count_writer._state_intervals(mdata, payload)
                if self.aggregate_states
                else _point_spatial_statistics(payload)
            )
        else:
            results[self._result_key] = raw
        return results

    def _join_target_blocks(
        self, blocks: list[Any]
    ) -> _Results | dict[str, list[_Results]]:
        """Assemble a complete point slab without losing interval statistics."""
        if self.aggregate_states:
            return dict(
                intervals=[
                    _combine_chunks(
                        [block["intervals"][i] for block in blocks], FC.TARGET
                    )
                    for i in range(len(blocks[0]["intervals"]))
                ]
            )
        if self.aggregate_points:
            return _merge_statistics(blocks)
        payload = self._as_result_data(
            {(0, target): block for target, block in enumerate(blocks)},
            1,
            len(blocks),
        )
        payload["attrs"]["base_name"] = str(self.base_name)
        return payload

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Join complete target slabs before applying the shared interval policy.

        Parameters
        ----------
        algo
            Executing algorithm.
        n_chunks_states
            Total engine state chunks.
        n_chunks_targets
            Total engine target chunks per state slab.
        new_chunk_results
            Pending engine chunks under this writer's private key.
        collected_results
            Run-local target tiles, interval buffers and write futures.

        Raises
        ------
        ValueError
            If a target chunk is duplicated or its indices are invalid.
        """
        tiles = collected_results.setdefault(self._tiles_key, {})
        state = collected_results.get(self._result_key, {}).get("next_chunk", 0)
        for key, payload in new_chunk_results.pop(self._result_key, {}).items():
            if (
                key in tiles
                or not state <= key[0] < n_chunks_states
                or not 0 <= key[1] < n_chunks_targets
            ):
                raise ValueError(f"{self.name}: Unexpected point chunk {key}")
            tiles[key] = payload

        # File intervals span complete point slabs, never a partial target tile.
        slabs: Dict[tuple[int, int], Any] = Dict()
        while state < n_chunks_states and all(
            (state, target) in tiles for target in range(n_chunks_targets)
        ):
            blocks = [tiles.pop((state, target)) for target in range(n_chunks_targets)]
            slabs[(state, 0)] = self._join_target_blocks(blocks)
            state += 1
        self._count_writer.collect_results(
            algo,
            n_chunks_states,
            n_chunks_targets,
            Dict({self._result_key: slabs}),
            collected_results,
        )

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Reject incomplete target slabs, then await writes and remove buffers.

        Parameters
        ----------
        algo
            Executing algorithm.
        n_chunks_states
            Expected engine state chunks.
        n_chunks_targets
            Expected engine target chunks.
        collected_results
            Shared results, retaining only unrelated outputs after success.

        Raises
        ------
        ValueError
            If any target slab or state chunk is incomplete.
        """
        if collected_results.pop(self._tiles_key, {}):
            collected_results.pop(self.var("write_nc_pars"))
            raise ValueError(f"{self.name}: Missing point result chunks")
        self._count_writer.finalize_results(n_chunks_states, collected_results)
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
        payload = self._file_payload(payload)
        return engine.submit(
            _point_data_to_nc,
            fpath,
            payload,
            {"verbosity": algo.verbosity, **write_nc_pars},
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
        if tdata is None:
            raise ValueError(f"{self.name}: Point output requires target data")
        if mdata.chunki_states is None or mdata.chunki_points is None:
            raise ValueError(f"{self.name}: Missing state or target chunk index")
        payload = self._as_result_data(
            {(0, 0): self._collect_chunk(mdata, tdata, model_results)}, 1, 1
        )
        payload = self._file_payload(payload)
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
        return Output.calculate(
            self, algo, mdata, fdata, tdata, model_results, chunk_results
        )

    collect_results = Output.collect_results
    finalize_results = Output.finalize_results


class PointResultsPeriodWriter(PointResultsCountWriter):
    """Point files grouped by calendar day, ISO week, month or year.

    Each file contains every target tile for its states, preserving all target
    points and state-dependent geometry. Chronology and filenames follow the
    same calendar policy as farm-result writers.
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
