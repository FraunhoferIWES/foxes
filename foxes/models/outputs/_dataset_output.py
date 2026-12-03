"""Shared farm-dataset collection for constructor-defined output operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import foxes.constants as FC
from foxes.utils import Dict

from ._aggregation import _merge_statistics
from ._result_data import _combine_chunks
from ._units import _normalize_farm_power, _set_units
from .farm_results import FarmResultsOutput

if TYPE_CHECKING:
    from xarray import Dataset

    from foxes.core import Algorithm, FData, MData, TData


def _farm_fields(
    fdata: FData, requested: tuple[str, ...] | None, previous: Dataset | None
) -> dict[str, Any]:
    """Copy selected farm fields while restoring precomputed dimensions.

    Parameters
    ----------
    fdata
        Chunk-local farm data, which may broadcast static fields over states.
    requested
        Selected variable names, or ``None`` for all available scientific fields.
    previous
        Precomputed dataset defining original scalar/state/turbine dimensions,
        or ``None`` when fields were calculated by this run.

    Returns
    -------
    fields
        Variable-to-``(dimensions, copied values)`` mapping without coordinate
        entries. Scalar and single-axis precomputed fields are not expanded.
    """
    fields = {}
    for variable, dims in fdata.dims.items():
        if variable in fdata.sizes:
            continue
        if requested is not None and variable not in requested:
            continue
        if previous is not None and variable in previous:
            original = previous[variable].dims
            if original == (FC.TURBINE,) and dims == (FC.STATE, FC.TURBINE):
                fields[variable] = (original, fdata[variable][0].copy())
                continue
            if original == (FC.STATE,) and dims == (FC.STATE, FC.TURBINE):
                fields[variable] = (original, fdata[variable][:, 0].copy())
                continue
            if original == ():
                fields[variable] = (original, fdata[variable][0, 0].copy())
                continue
        if dims in ((FC.STATE,), (FC.TURBINE,), (FC.STATE, FC.TURBINE)):
            fields[variable] = (
                dims,
                np.broadcast_to(
                    fdata[variable], tuple(fdata.sizes[d] for d in dims)
                ).copy(),
            )
    return fields


class DatasetOutput(FarmResultsOutput):
    """Collect farm chunks under a private key before a final output operation.

    Configure private farm collection without retaining datasets.
    """

    def __init__(self, result_name: str | None = None, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        result_name
            Public result key; ``None`` uses this output's model name.
        kwargs
            Farm-result selection and common output constructor options.
        """
        # Retain only selection and naming configuration, never result buffers.
        super().__init__(**kwargs)
        self.result_name = result_name or self.name

    def get_result_key(self, result_name: str) -> str:
        default = self.result_name if result_name == "result" else self.var(result_name)
        return self._result_name_map.get(result_name, default)

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Collect selected fields once per state slab or supplied target tile.

        Parameters
        ----------
        algo
            Algorithm supplying scientific models, farm metadata and verbosity.
        mdata
            Chunk metadata with state coordinates and optional run-owned locations.
        fdata
            Farm fields with leading dimensions ``(FC.STATE, FC.TURBINE)``.
        tdata
            Supplied target data, or ``None`` for a farm-only calculation.
        model_results
            Scientific calculation returns; fields are read from the data containers.
        chunk_results
            Shared chunk-result mapping to extend, or ``None`` to create it.

        Returns
        -------
        chunk_results
            The extended mapping, containing a private farm payload.
            Farm fields preserve original scalar, turbine-only and state dimensions;
            repeated farm fields in later point tiles are not transported again.
        """
        # Farm fields repeat across point tiles; collect each state slab once.
        results = Dict() if chunk_results is None else chunk_results
        if mdata.chunki_points in (None, 0):
            requested = self._farm_variables()
            if requested == ():
                return results
            if self.aggregate_turbines or self.aggregate_states:
                results[self.var("data")] = self._collect_chunk(algo, mdata, fdata)
                return results
            previous = algo.prev_farm_results(mdata=mdata)
            results[self.var("data")] = {
                "coords": {FC.STATE: mdata[FC.STATE], FC.TURBINE: fdata[FC.TURBINE]},
                "data_vars": _farm_fields(fdata, requested, previous),
                "attrs": {},
            }
            _normalize_farm_power(results[self.var("data")], algo, previous)
        return results

    def _farm_variables(self) -> tuple[str, ...] | None:
        """Select scientific fields transported by this consumer.

        Returns
        -------
        variables
            Farm field names, an empty tuple for metadata-only results, or
            ``None`` for all available fields. Collection preserves declared
            scalar, turbine-only and state-dependent dimensions.
        """
        return None

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Transfer private chunk payloads into engine-owned accumulation buffers.

        Parameters
        ----------
        algo
            Algorithm supplying scientific models, farm metadata and verbosity.
        n_chunks_states
            Total engine state chunks.
        n_chunks_targets
            Total engine target chunks.
        new_chunk_results
            New chunk payloads indexed by state/target chunk; the private entry is consumed.
        collected_results
            Run-local mapping that owns output buffers.
            Other outputs' entries must remain untouched.
        """
        # Keep buffers in the engine-owned mapping, separate from returned values.
        key = self.var("data")
        if key in new_chunk_results:
            collected_results.setdefault(key, {}).update(new_chunk_results.pop(key))

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Assemble a parent-side dataset and apply the configured final operation.

        Parameters
        ----------
        algo
            Algorithm supplying scientific models, farm metadata and verbosity.
        n_chunks_states
            Total number of engine state chunks.
        n_chunks_targets
            Total number of engine target chunks.
        collected_results
            Run-local mapping that owns output buffers.
            Other outputs' entries must remain untouched.

        Returns
        -------
        output_results
            The transformed dataset or other configured public result.

        Notes
        -----
        The private buffer is consumed. The public result is stored under
        ``result_name``; scientific arrays and datasets are never attached to the
        output model. Point data uses ``(FC.STATE, FC.POINT)`` dimensions.
        """
        from xarray import Dataset

        # Construct xarray only on the parent, after all scientific chunks finish.
        chunks = collected_results.pop(self.var("data"), {})
        if chunks:
            ordered = [chunks[(s, 0)] for s in range(n_chunks_states)]
            payload = (
                _merge_statistics(ordered)
                if self.aggregate_states
                else _combine_chunks(ordered)
            )
            if self.aggregate_states:
                payload = self._file_payload(algo, payload)
            data = Dataset(**payload)
        else:
            data = Dataset()

        _set_units(data)
        result = self.process(algo, data, collected_results)
        return Dict({self.get_result_key("result"): result}, _name="output_results")

    def process(
        self, algo: Algorithm, data: Dataset, output_results: Dict[str, Any]
    ) -> Any:
        """Transform a collected dataset into the configured public output.

        Parameters
        ----------
        algo
            Algorithm supplying scientific models, farm metadata and verbosity.
        data
            Parent-side farm or point dataset, borrowed only for this operation.
        output_results
            Run-owned initial results. Concrete consumers explicitly retrieve
            and remove their own rendering or formatting inputs.

        Returns
        -------
        result
            Public output value stored under ``result_name``.

        Raises
        ------
        NotImplementedError
            If a concrete consumer does not implement its final transformation.
        """
        raise NotImplementedError
