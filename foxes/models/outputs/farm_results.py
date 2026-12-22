"""Chunk-local farm result collection and physical aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

import foxes.constants as FC
import foxes.variables as FV
from foxes.core import Output
from foxes.utils import Dict

from ._aggregation import (
    _farm_groups,
    _finish,
    _finish_states,
    _merge_statistics,
    _requirements,
    _spatial,
    _state_statistics,
)
from ._result_data import (
    _Results,
    _combine_chunks,
    _create_dataset,
)
from ._units import _normalize_farm_power

if TYPE_CHECKING:
    from foxes.core import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.model import LoadedData


_FARM_COORDINATES = frozenset(
    {FC.STATE, FC.TURBINE, FC.FARM, FC.CLUSTER, FC.XYH, FV.TXYH, FC.TNAME}
)


def _shared_farm_variables(results: Mapping[str, Any]) -> list[str]:
    """Return fields already represented by a shared farm payload."""
    if "intervals" in results:
        return list(
            dict.fromkeys(
                variable
                for interval in results["intervals"]
                for variable in interval["attrs"]["__aggregation_fields"]
            )
        )
    return results.get("attrs", {}).get("__aggregation_fields", [])


class FarmResultsOutput(Output):
    """Farm results collected from NumPy chunks into one xarray dataset.

    Configure the farm result selection and metadata.

    Dataset keys are ``FC.FARM_RESULTS``, ``FC.FARMS_RESULTS``,
    ``FC.CLUSTER_RESULTS`` or ``FC.TOTAL_FARM_RESULTS`` according to turbine
    grouping. State reduction uses the corresponding ``FC.MEAN_*`` key.

    Raises
    ------
    ValueError
        If ``aggregate_turbines`` is not a supported grouping or
        ``aggregate_states`` is not a boolean.
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        ambient_vars: bool = True,
        waked_vars: bool = True,
        add_turbine_names: bool = True,
        add_farm_names: bool = True,
        add_cluster_names: bool = True,
        aggregate_turbines: Literal["wind_farm", "cluster", "all"] | None = None,
        aggregate_states: bool = False,
        include_wake_frame_vars: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        variables
            Farm variables to collect, or ``None`` for all available fields.
            Physical fields must have dimensions ``(FC.STATE, FC.TURBINE)``.
            An empty list selects no fields. Metadata-only execution without
            chunks returns an empty dataset without input coordinates.
        ambient_vars
            Include requested ambient fields such as ``FV.AMB_P``.
        waked_vars
            Include requested ordinary fields that have ambient counterparts.
        add_turbine_names
            Attach turbine names along ``FC.TURBINE``.
        add_farm_names
            Attach wind-farm names when the farm contains named memberships.
        add_cluster_names
            Attach cluster names when the farm contains named memberships.
        aggregate_turbines
            Group turbines by wind farm, cluster, or all turbines. ``None``
            retains individual turbines. Unassigned memberships form an explicit
            ``<unassigned>`` group. Extensive fields are summed, intensive
            fields averaged and directions circularly averaged. Ratios are
            recomputed from reduced power. Power fields are converted to the
            smallest unit used by the farm's turbine types before reduction.
            Dataset attribute ``n_turbines`` records the input turbine count.
        aggregate_states
            Reduce states using weights normalized independently per turbine,
            before grouping turbines. Workers return sufficient statistics,
            not full state histories. Zero-weight samples do not propagate NaNs.
            Dataset attribute ``n_states`` records the selected input count.
        include_wake_frame_vars
            Retain the active wake frame's declared farm fields alongside the
            configured selection.
        kwargs
            Additional parameters for :class:`foxes.core.Output`.
        """
        if aggregate_turbines not in (None, "wind_farm", "cluster", "all"):
            raise ValueError(f"Invalid farm aggregation: {aggregate_turbines!r}")
        if not isinstance(aggregate_states, bool):
            raise ValueError("Farm aggregation: aggregate_states must be a boolean")
        self.aggregate_turbines = aggregate_turbines
        self.aggregate_states = aggregate_states

        # Declare the chunk input requirements and retain selection flags.
        super().__init__(
            mdata_variables=[FC.STATE],
            fdata_variables=variables,
            tdata_variables=[],
            **kwargs,
        )
        self.ambient_vars = ambient_vars
        self.waked_vars = waked_vars
        self.add_turbine_names = add_turbine_names
        self.add_farm_names = add_farm_names
        self.add_cluster_names = add_cluster_names
        self.include_wake_frame_vars = include_wake_frame_vars
        self._wake_frame_vars: list[str] = []

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """Resolve the active wake frame's requested farm fields.

        Parameters
        ----------
        algo
            The calculation algorithm.
        loaded_data
            Model data loaded by earlier initializers.
        force
            Reload model data if already initialized.
        verbosity
            The output initialization verbosity.

        Returns
        -------
        loaded_data
            Model data after output initialization.
        """
        self._wake_frame_vars = (
            algo.wake_frame.output_farm_vars(algo)
            if self.include_wake_frame_vars
            else []
        )
        return super().initialize(algo, loaded_data, force, verbosity)

    def _selected_farm_vars(self) -> list[str] | None:
        variables = super().fdata_variables
        if variables is not None and self._wake_frame_vars:
            return list(dict.fromkeys([*variables, *self._wake_frame_vars]))
        return variables

    @property
    def fdata_variables(self) -> list[str] | None:
        """Farm input fields, including reduction dependencies.

        Returns
        -------
        variables
            Selected fields, required power inputs and per-turbine state weights;
            ``None`` retains all available fields.
            Without aggregation, the configured list remains directly editable
            before initialization.
        """
        if not self.aggregate_turbines and not self.aggregate_states:
            return self._selected_farm_vars()
        return _requirements(
            self._selected_farm_vars(),
            self.aggregate_turbines,
            self.aggregate_states,
            self.ambient_vars,
            self.waked_vars,
        )

    @property
    def _results_key(self) -> str:
        """Key shared by chunk, collected and finalized farm results."""
        keys = {
            None: (FC.FARM_RESULTS, FC.MEAN_FARM_RESULTS),
            "wind_farm": (FC.FARMS_RESULTS, FC.MEAN_FARMS_RESULTS),
            "cluster": (FC.CLUSTER_RESULTS, FC.MEAN_CLUSTER_RESULTS),
            "all": (FC.TOTAL_FARM_RESULTS, FC.MEAN_TOTAL_FARM_RESULTS),
        }
        return keys[self.aggregate_turbines][self.aggregate_states]

    def _collect_chunk(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        existing_results: _Results | None = None,
        reduce_states: bool = True,
        variables: list[str] | None = None,
    ) -> _Results:
        """Collect selected farm fields with explicit state/turbine coordinates.

        Parameters
        ----------
        algo
            Algorithm supplying original-order group and turbine-type metadata.
        mdata
            Chunk metadata supplying state coordinates when available.
        fdata
            Farm-ordered arrays, read without mutation.
        existing_results
            Previously collected results for this chunk, if any.
        reduce_states
            Reduce state histories now; interval writers defer reduction until
            this worker's samples have been partitioned at exact file boundaries.
        variables
            Override the output's field selection when rebuilding a shared
            unaggregated payload.

        Returns
        -------
        payload
            Selected coordinates, fields and attributes. Raw fields have
            ``(state, turbine)`` dimensions and may share input storage;
            requested spatial/state reductions remove the corresponding axes.

        Raises
        ------
        KeyError
            If a requested physical field is missing.
        ValueError
            If a selected field has dimensions other than state/turbine.
        """
        payload = self._collect_fields(mdata, fdata, variables)
        _normalize_farm_power(payload, algo, mdata.extra_data.get(FC.PREV_FARM_RESULTS))

        # Reduce this output's fields before adding them to a shared payload.
        if self.aggregate_states and reduce_states:
            payload = _state_statistics(payload)
        elif self.aggregate_turbines and not self.aggregate_states:
            payload = self._file_payload(algo, payload)

        # Preserve earlier fields when another output uses the same fixed key.
        if existing_results is not None:
            payload = self._merge_chunk_results(existing_results, payload)

        return payload

    def _collect_fields(
        self, mdata: MData, fdata: FData, variables: list[str] | None = None
    ) -> _Results:
        """Select dimensioned fields without converting or reducing their values.

        Solver-owned iteration history reuses this raw collection boundary,
        retaining native power and the incoming turbine order.
        """
        # Retain dimensions even when all physical fields are filtered out.
        coords = {
            FC.STATE: mdata[FC.STATE] if FC.STATE in mdata else fdata[FC.STATE],
            FC.TURBINE: fdata[FC.TURBINE],
        }
        data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
        if variables is None:
            selection = self._selected_farm_vars()
            variables = _requirements(
                list(fdata) if selection is None else selection,
                self.aggregate_turbines,
                self.aggregate_states,
                self.ambient_vars,
                self.waked_vars,
            )
        else:
            variables = list(dict.fromkeys(variables))
        assert variables is not None

        # Filter physical variables without changing chunk-local weight dimensions.
        for variable in variables:
            if variable in _FARM_COORDINATES:
                continue
            if variable not in fdata:
                raise KeyError(
                    f"{self.name}: Missing requested farm variable '{variable}'"
                )
            dims = fdata.dims[variable]
            if dims != (FC.STATE, FC.TURBINE):
                raise ValueError(
                    f"{self.name}: Expecting dimensions {(FC.STATE, FC.TURBINE)} "
                    f"for '{variable}', got {dims}"
                )
            # Expand broadcast farm fields before creating dimensioned output arrays.
            shape = (len(coords[FC.STATE]), len(coords[FC.TURBINE]))
            data_vars[variable] = (dims, np.broadcast_to(fdata[variable], shape))

        return dict(coords=coords, data_vars=data_vars, attrs={})

    def _merge_chunk_results(self, existing: _Results, additions: _Results) -> _Results:
        """Add fields to this output's chunk payload without replacing existing data."""
        # Shared outputs must agree on every retained coordinate.
        for coordinate, values in additions["coords"].items():
            previous = existing["coords"].get(coordinate)
            if previous is None or not np.array_equal(
                values, previous, equal_nan=values.dtype.kind in "fcMm"
            ):
                raise ValueError(
                    f"{self.name}: Coordinate '{coordinate}' differs in shared "
                    "farm results"
                )
        if existing["coords"].keys() != additions["coords"].keys():
            raise ValueError(f"{self.name}: Shared farm result coordinates differ")

        # Add new fields and reject conflicting values for duplicate fields.
        data_vars = existing["data_vars"].copy()
        for variable, (dimensions, values) in additions["data_vars"].items():
            previous = data_vars.get(variable)
            if previous is not None:
                if dimensions != previous[0] or not np.array_equal(
                    values,
                    previous[1],
                    equal_nan=values.dtype.kind in "fcMm",
                ):
                    raise ValueError(
                        f"{self.name}: Conflicting shared farm variable '{variable}'"
                    )
                continue
            data_vars[variable] = (dimensions, values)

        # Keep the full set of fields represented by aggregation statistics.
        attrs = {**existing["attrs"], **additions["attrs"]}
        aggregation_fields = list(
            dict.fromkeys(
                existing["attrs"].get("__aggregation_fields", [])
                + additions["attrs"].get("__aggregation_fields", [])
            )
        )
        if aggregation_fields:
            attrs["__aggregation_fields"] = aggregation_fields

        # Return a new payload so sibling outputs retain their own mapping.
        return dict(
            coords=existing["coords"],
            data_vars=data_vars,
            attrs=attrs,
        )

    def _file_payload(self, algo: Algorithm, payload: _Results) -> _Results:
        """Finish one collector or file interval using the same physical reductions."""
        if not self.aggregate_turbines and not self.aggregate_states:
            return payload
        if self.aggregate_states:
            if FC.STATE in payload["coords"]:
                payload = _state_statistics(payload)
            payload = _finish_states(payload)
        if self.aggregate_turbines:
            groups, dimension, labels = _farm_groups(
                algo,
                self.aggregate_turbines,
                payload["coords"][FC.TURBINE],
            )
            payload = _spatial(payload, FC.TURBINE, groups, dimension, labels)
            payload["attrs"]["aggregate_turbines"] = self.aggregate_turbines
        variables = _requirements(
            self._selected_farm_vars(), None, False, self.ambient_vars, self.waked_vars
        )
        return _finish(payload, variables, self.aggregate_states)

    def _metadata(
        self, algo: Algorithm
    ) -> tuple[
        Sequence[str] | None, Sequence[str | None] | None, Sequence[str | None] | None
    ]:
        """Select farm metadata consistently for datasets and files.

        Parameters
        ----------
        algo
            Algorithm supplying metadata in original turbine order.

        Returns
        -------
        turbine_names
            Turbine names, or ``None`` when disabled.
        wind_farm_names
            Wind-farm memberships, or ``None`` when disabled.
        cluster_names
            Cluster memberships, or ``None`` when disabled.
        """
        # Resolve metadata only when the corresponding output flag is enabled.
        return (
            algo.farm.turbine_names if self.add_turbine_names else None,
            algo.farm.wind_farm_list if self.add_farm_names else None,
            algo.farm.cluster_list if self.add_cluster_names else None,
        )

    def _select_result_fields(self, payload: _Results) -> _Results:
        """Return this output's selected fields without mutating shared payloads."""
        configured = self._selected_farm_vars()
        variables = _requirements(
            list(payload["data_vars"]) if configured is None else configured,
            None,
            False,
            self.ambient_vars,
            self.waked_vars,
        )
        return dict(
            coords=payload["coords"],
            data_vars={
                variable: value
                for variable, value in payload["data_vars"].items()
                if variables is None or variable in variables
            },
            attrs=payload["attrs"].copy(),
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
        """Collect the farm dataset payload for one chunk.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            Chunk metadata and state coordinates.
        fdata
            Farm-ordered data with leading state and turbine dimensions.
        tdata
            Target data, unused by this output; may be ``None``.
        model_results
            Model return values, unused because arrays are read from ``fdata``.
        chunk_results
            Shared output payloads to update, or ``None`` to create a mapping.

        Returns
        -------
        chunk_results
            Shared NumPy payloads under ``FC.FARM_RESULTS`` for raw collection,
            or a model-private key for reduced collection.

        Raises
        ------
        KeyError
            If a requested farm variable is unavailable.
        ValueError
            If a selected physical variable does not have state/turbine dimensions
            or another collector uses the same result key.
        """
        # Add the dataset payload without discarding other outputs' results.
        chunk_results = super().calculate(
            algo, mdata, fdata, tdata, model_results, chunk_results
        )

        # Farm output is independent of every target chunk after the first.
        if mdata.chunki_points not in (None, 0):
            return chunk_results

        # Extend this output's payload when another farm output shares its key.
        existing_results = chunk_results.get(self._results_key, None)
        if (
            self.aggregate_states
            and existing_results is not None
            and "intervals" in existing_results
        ):
            previous = _shared_farm_variables(existing_results)
            selected = (
                list(fdata) if self.fdata_variables is None else self.fdata_variables
            )
            variables = list(dict.fromkeys([*previous, *selected]))
            chunk_results[self._results_key] = self._collect_chunk(
                algo, mdata, fdata, reduce_states=False, variables=variables
            )
            return chunk_results

        reduce_states = not (
            self.aggregate_states
            and existing_results is not None
            and FC.STATE in existing_results.get("coords", {})
        )
        chunk_results[self._results_key] = self._collect_chunk(
            algo, mdata, fdata, existing_results, reduce_states
        )
        return chunk_results

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Retain new farm payloads by chunk index for final state-order assembly.

        Parameters
        ----------
        algo
            The calculation algorithm.
        n_chunks_states
            The total number of state chunks.
        n_chunks_targets
            The total number of target chunks.
        new_chunk_results
            Shared pending payloads. This output consumes only its result key.
        collected_results
            The overall collected result mapping updated with indexed farm payloads.
        """
        key = self._results_key
        if key in new_chunk_results:
            collected_results.setdefault(key, {}).update(new_chunk_results.pop(key))

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Replace collected farm payloads with one state-ordered dataset.

        Parameters
        ----------
        algo
            The algorithm supplying turbine, farm and cluster metadata.
        n_chunks_states
            The total number of state chunks.
        n_chunks_targets
            Number of point chunks. Farm data is collected from the first only.
        collected_results
            Run-local mapping from which this collector consumes its chunk buffer.

        Returns
        -------
        output_results
            Dataset keyed by its turbine grouping and state reduction. Unaggregated fields
            retain state/turbine dimensions and compress uniform weights to
            ``(FC.STATE,)``. State reduction
            removes states; spatial grouping replaces turbines with farm/cluster
            groups or removes that axis for ``all``.
            Known scientific fields have ``units`` attributes; power, ambient
            power, capacity and maximum power share the smallest turbine-type
            power unit, also recorded in dataset attribute ``power_unit``.
            Without chunks, an empty field requirement returns an empty dataset
            without borrowing any input coordinates.

        Raises
        ------
        ValueError
            If target chunks or farm payload schemas are incompatible.
        """

        results = super().finalize_results(
            algo, n_chunks_states, n_chunks_targets, collected_results
        )
        key = self._results_key
        selected_variables = _requirements(
            self._selected_farm_vars(),
            None,
            False,
            self.ambient_vars,
            self.waked_vars,
        )

        # An empty selection needs no chunks or supplied farm data.
        if n_chunks_states == 0 and selected_variables == []:
            results[key] = _create_dataset(
                dict(coords={}, data_vars={}, attrs={}), *self._metadata(algo)
            )
            return self._map_result_keys(results)

        # Assemble chunks in global state order rather than completion order.
        chunks = collected_results[self._results_key]
        ordered = [chunks[(index, 0)] for index in range(n_chunks_states)]
        if self.aggregate_states:
            has_states = [FC.STATE in chunk["coords"] for chunk in ordered]
            if any(has_states) and not all(has_states):
                raise ValueError(
                    f"{self.name}: Shared farm chunks mix raw and reduced states"
                )
            if all(has_states):
                ordered = [_state_statistics(chunk) for chunk in ordered]
            payload = _merge_statistics(ordered, variables=None)
        else:
            payload = _combine_chunks(ordered)
        if self.aggregate_states:
            payload = self._file_payload(algo, payload)
        payload = self._select_result_fields(payload)
        results[key] = _create_dataset(payload, *self._metadata(algo))
        return self._map_result_keys(results)
