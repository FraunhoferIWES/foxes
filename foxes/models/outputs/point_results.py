"""Chunk-local point result collection and physical aggregation."""

from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from xarray import Dataset

import foxes.constants as FC
import foxes.variables as FV
from foxes.core import Output
from foxes.utils import Dict

from ._aggregation import (
    _MASS,
    _finish,
    _finish_states,
    _merge_statistics,
    _point_spatial_statistics,
    _requirements,
    _spatial,
    _state_statistics,
)
from ._result_data import _Results, _combine_chunks
from ._units import _set_units

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from foxes.core import Algorithm, FData, MData, Model, PointDataModelList, TData


class PointResultsOutput(Output):
    """Unify state/target chunks without expanding static input coordinates.

    Select point fields to collect.

    The dataset key is ``FC.POINT_RESULTS`` for individual points or
    ``FC.TOTAL_POINT_RESULTS`` for all points. State reduction uses the
    corresponding ``FC.MEAN_*`` key. Collectors and derived outputs extend the
    same chunk and collected payload; only final datasets select their fields.
    ``result_name_map`` renames final results without changing shared keys.

    Raises
    ------
    ValueError
        If ``aggregate_points`` is neither ``None`` nor ``all``, or
        ``aggregate_states`` is not a boolean.
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        ambient_vars: bool = True,
        waked_vars: bool = True,
        aggregate_points: Literal["all"] | None = None,
        aggregate_states: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        variables
            Point result names, including weights when requested. ``None`` uses
            all available state/target fields that pass the ambient/waked filters.
        ambient_vars
            Include ambient point fields such as ``FV.AMB_WS``.
        waked_vars
            Include requested ordinary fields that have ambient counterparts.
        aggregate_points
            ``all`` averages all targets, retaining each target-point position.
            ``None`` retains targets. Point farm/cluster membership is not
            inferred from coordinates and is not supported.
            Dataset attribute ``n_points`` records the input target count.
        aggregate_states
            Use normalized state weights independently per target and target
            point. Workers retain only sufficient statistics for this reduction.
            Dataset attribute ``n_states`` records the selected input count.
        kwargs
            Common output configuration.
        """
        if aggregate_points not in (None, "all"):
            raise ValueError(
                f"Invalid point aggregation: {aggregate_points!r}; expected None or 'all'"
            )
        if not isinstance(aggregate_states, bool):
            raise ValueError("Point aggregation: aggregate_states must be a boolean")
        self.aggregate_points = aggregate_points
        self.aggregate_states = aggregate_states

        # Farm runs may provide a state-aligned coordinate array under FC.POINTS.
        super().__init__(
            mdata_variables=[FC.STATE, FC.POINTS],
            fdata_variables=[],
            tdata_variables=variables,
            **kwargs,
        )
        self.variables = None if variables is None else list(variables)
        self.ambient_vars = ambient_vars
        self.waked_vars = waked_vars
        self._point_models: PointDataModelList | None = None
        self._point_parameters: list[dict[str, Any]] = []
        self._chunk_size_points: int | None = None

    @property
    def tdata_variables(self) -> list[str] | None:
        """Target input fields, including reduction dependencies.

        Returns
        -------
        variables
            Selected fields and weights for independent normalized state means;
            ``None`` retains all available fields.
        """
        if not self.aggregate_points and not self.aggregate_states:
            return self.variables
        return _requirements(
            self.variables,
            self.aggregate_points,
            self.aggregate_states,
            self.ambient_vars,
            self.waked_vars,
        )

    def set_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Snapshot the engine's point-block limit before worker execution.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Lifecycle-owned model configuration stash.
        sel
            Engine state selection.
        verbosity
            Lifecycle verbosity.
        """
        # Generated points use the same chunk limit as engine-supplied targets.
        from foxes.core import get_engine

        if self.running:
            raise ValueError(f"{self.name}: Cannot set_running while running")
        engine = get_engine(error=False)
        self._chunk_size_points = None if engine is None else engine.chunk_size_points
        if self._chunk_size_points is not None and self._chunk_size_points <= 0:
            raise ValueError(f"{self.name}: chunk_size_points must be positive")
        super().set_running(algo, data_stash, sel, verbosity)

    def sub_models(self) -> list[Model]:
        """Return scientific point dependencies initialized by derived outputs.

        Returns
        -------
        models
            The configured point-model chain, if any.
        """
        return [] if self._point_models is None else [self._point_models]

    @property
    def _results_key(self) -> str:
        """Fixed chunk and collected key for the configured point aggregation."""
        keys = {
            None: (FC.POINT_RESULTS, FC.MEAN_POINT_RESULTS),
            "all": (FC.TOTAL_POINT_RESULTS, FC.MEAN_TOTAL_POINT_RESULTS),
        }
        return keys[self.aggregate_points][self.aggregate_states]

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Collect selected NumPy point fields for one state/target chunk.

        Parameters
        ----------
        algo
            Calculation algorithm.
        mdata
            Chunk metadata and state coordinates.
        fdata
            Farm fields used when evaluating a configured point source.
        tdata
            Supplied target data. ``None`` reuses the first generated source,
            or evaluates this output's configured points if none exists.
        model_results
            Point model return mapping.
        chunk_results
            Shared output mapping or ``None``.

        Returns
        -------
        chunk_results
            Shared mapping with requested point arrays and explicit chunk
            coordinates. Static coordinate payloads have a singleton state axis;
            final assembly restores full public coordinate dimensions.
            State reductions return per-entity sufficient statistics without
            state histories; spatial-only reductions return tile sums/counts.

        Raises
        ------
        ValueError
            If no point source exists or shared fields or coordinates disagree.
        KeyError
            If a requested point field is unavailable.
        """
        if tdata is None and chunk_results is None:
            prepared = self._prepare_farm_point_data(algo, mdata, fdata, (self,))
            if prepared is not None:
                return prepared
        if tdata is None:
            tdata = self._get_point_data(algo, mdata, fdata, tdata)
            model_results = {}
        results = super().calculate(
            algo, mdata, fdata, tdata, model_results, chunk_results
        )
        existing = results.get(self._results_key)
        results[self._results_key] = self._collect_chunk(
            mdata, tdata, model_results, existing
        )
        return results

    def _prepare_farm_point_data(
        self, algo: Algorithm, mdata: MData, fdata: FData, outputs: Sequence[Output]
    ) -> Dict[str, Any] | None:
        """Share generated targets or reduce compatible means one block at a time."""
        from .slice_data import SliceData

        if FC.POINT_RESULTS in mdata.extra_data:
            return None
        # Other calculation hooks can need complete histories or global target indices.
        if not all(
            isinstance(output, PointResultsOutput)
            and output.aggregate_states
            and type(output).calculate
            in (PointResultsOutput.calculate, SliceData.calculate)
            and (
                not isinstance(output, SliceData)
                or (output._selection is None and output.chunks == (None,))
            )
            for output in outputs
        ):
            self._get_point_data(algo, mdata, fdata, None)
            return None
        return self._reduce_farm_point_blocks(algo, mdata, fdata, outputs)

    def _reduce_farm_point_blocks(
        self, algo: Algorithm, mdata: MData, fdata: FData, outputs: Sequence[Output]
    ) -> Dict[str, Any]:
        """Join reduced tiles while keeping only one block's state history."""
        tiles: dict[str, list[_Results]] = {}
        extras: dict[str, dict[str, Any]] = {}
        points: dict[str, list[np.ndarray]] = {}
        arithmetic: dict[str, dict[str, list[np.ndarray]]] = {}
        offset = 0
        for targets in self._farm_point_blocks(algo, mdata, fdata):
            end = offset + targets.sizes[FC.TARGET]
            targets[FC.TARGET] = np.arange(offset, end)
            reduced: Dict[str, Any] = Dict()
            for output in outputs:
                reduced = output.calculate(algo, mdata, fdata, targets, {}, reduced)
            for key, payload in reduced.items():
                tiles.setdefault(key, []).append(
                    {
                        "coords": payload["coords"],
                        "data_vars": payload["data_vars"],
                        "attrs": payload["attrs"],
                    }
                )
                extras.setdefault(
                    key,
                    {
                        k: v
                        for k, v in payload.items()
                        if k
                        not in (
                            "coords",
                            "data_vars",
                            "attrs",
                            "points",
                            "arithmetic_values",
                        )
                    },
                )
                if "points" in payload:
                    points.setdefault(key, []).append(payload["points"])
                for field, values in payload.get("arithmetic_values", {}).items():
                    arithmetic.setdefault(key, {}).setdefault(field, []).append(values)
            offset = end

        results: Dict[str, Any] = Dict()
        for key, chunks in tiles.items():
            payload = {**_combine_chunks(chunks, FC.TARGET), **extras[key]}
            if key in points:
                payload["points"] = np.concatenate(points[key], axis=1)
            if key in arithmetic:
                payload["arithmetic_values"] = {
                    field: np.concatenate(parts, axis=1)
                    for field, parts in arithmetic[key].items()
                }
            results[key] = payload
        return results

    def _farm_point_blocks(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> Iterator[TData]:
        """Evaluate the selected grid in the engine's configured target blocks."""
        from ._point_calculation import point_blocks

        points = mdata.get(FC.POINTS, mdata.extra_data.get(FC.POINTS))
        if points is None:
            raise ValueError(f"{self.name}: Point output requires target data")
        if self._point_models is None:
            raise RuntimeError(
                f"{self.name}: Initialize point models before calculation"
            )
        return point_blocks(
            algo,
            mdata,
            fdata,
            points,
            self._point_models,
            self._point_parameters,
            self._chunk_size_points,
        )

    def _get_point_data(
        self, algo: Algorithm, mdata: MData, fdata: FData, tdata: TData | None
    ) -> TData:
        """Use supplied targets or the first chunk-local generated point source."""
        # Supplied points override all output coordinate configurations.
        if tdata is not None:
            return tdata
        if FC.POINT_RESULTS in mdata.extra_data:
            return mdata.extra_data[FC.POINT_RESULTS]

        # Keep generated scientific data local to the worker, never on a model.
        from foxes.core import TData

        points = mdata.get(FC.POINTS, mdata.extra_data.get(FC.POINTS))
        blocks = self._farm_point_blocks(algo, mdata, fdata)
        first = next(blocks)
        assert points is not None
        data = dict(first)
        data[FC.TARGETS] = np.broadcast_to(
            points[..., None, :],
            (first.sizes[FC.STATE], points.shape[-2], 1, 3),
        )
        for variable, dims in first.dims.items():
            if variable != FC.TARGETS and FC.TARGET in dims:
                shape = list(first[variable].shape)
                shape[dims.index(FC.TARGET)] = points.shape[-2]
                data[variable] = np.empty(shape, dtype=first[variable].dtype)

        # Fill one shared source without retaining a second list of full histories.
        start = 0
        for block in chain((first,), blocks):
            stop = start + block.sizes[FC.TARGET]
            for variable, dims in block.dims.items():
                if variable != FC.TARGETS and FC.TARGET in dims:
                    selection = [slice(None)] * block[variable].ndim
                    selection[dims.index(FC.TARGET)] = slice(start, stop)
                    data[variable][tuple(selection)] = block[variable]
            start = stop
        data[FC.TARGET] = np.arange(points.shape[-2])
        source = TData(data=data, dims=first.dims.copy())
        mdata.extra_data[FC.POINT_RESULTS] = source
        return source

    def _collect_chunk(
        self,
        mdata: MData,
        tdata: TData,
        model_results: Any,
        existing_results: Any = None,
        reduce_states: bool = True,
        variables: list[str] | None = None,
    ) -> Any:
        """Collect and merge fields under this aggregation's fixed point key."""
        # File boundaries and partial selections can require state-resolved fields.
        raw = self._collect_fields(mdata, tdata, model_results, variables)
        payload: Any
        existing = existing_results
        if self.aggregate_states and existing is not None and "intervals" in existing:
            previous = list(
                dict.fromkeys(
                    v
                    for interval in existing["intervals"]
                    for v in interval["attrs"]["__aggregation_fields"]
                    if v not in (FV.X, FV.Y, FV.H)
                )
            )
            fields, dims = self._field_arrays(tdata, model_results, previous)
            raw["values"].update(fields)
            raw["dims"].update(dims)
            existing = None
            reduce_states = False

        # A partial selection needs the earlier fields before their reduction.
        if (
            self.aggregate_states
            and existing is not None
            and "values" not in existing
            and not reduce_states
        ):
            previous = [
                v
                for v in existing["attrs"].get("__aggregation_fields", [])
                if v not in (FV.X, FV.Y, FV.H)
            ]
            fields, dims = self._field_arrays(tdata, model_results, previous)
            raw["values"].update(fields)
            raw["dims"].update(dims)
            raw.update(
                {
                    key: value
                    for key, value in existing.items()
                    if key not in ("coords", "data_vars", "attrs")
                }
            )
            existing = None

        # Once a sibling needs histories, extend them instead of reducing again.
        if self.aggregate_states and existing is not None and "values" in existing:
            reduce_states = False
        if (self.aggregate_points or self.aggregate_states) and (
            not self.aggregate_states or reduce_states
        ):
            payload = self._as_result_data({(0, 0): raw}, 1, 1)
            payload = (
                _state_statistics(payload)
                if self.aggregate_states
                else _point_spatial_statistics(payload)
            )
            if existing is not None:
                payload = self._merge_chunk_results(existing, payload)
        else:
            payload = raw if existing is None else self._merge_raw_chunks(existing, raw)
        return payload

    def _merge_raw_chunks(
        self, existing: dict[str, Any], additions: dict[str, Any]
    ) -> dict[str, Any]:
        """Extend raw point fields while retaining shared coordinates and arrays."""
        # A shared point payload must describe the same state and target tile.
        for coordinate in ("states", "targets", "tpoints", "points"):
            values = additions[coordinate]
            if not np.array_equal(
                existing[coordinate], values, equal_nan=values.dtype.kind in "fcMm"
            ):
                raise ValueError(f"{self.name}: Shared point {coordinate} differ")

        # Preserve existing arrays and reject inconsistent overlapping fields.
        values = existing["values"].copy()
        dims = existing["dims"].copy()
        for variable, array in additions["values"].items():
            if variable in values:
                if dims[variable] != additions["dims"][variable] or not np.array_equal(
                    values[variable], array, equal_nan=array.dtype.kind in "fcMm"
                ):
                    raise ValueError(
                        f"{self.name}: Conflicting shared point variable '{variable}'"
                    )
            else:
                values[variable] = array
                dims[variable] = additions["dims"][variable]
        return {**existing, "values": values, "dims": dims}

    def _merge_chunk_results(self, existing: Any, additions: _Results) -> _Results:
        """Extend reduced fields using the same merge contract as farm results."""
        # Coordinates and duplicate statistics must agree before extending fields.
        for coordinate, values in additions["coords"].items():
            if coordinate not in existing["coords"] or not np.array_equal(
                values,
                existing["coords"][coordinate],
                equal_nan=values.dtype.kind in "fcMm",
            ):
                raise ValueError(
                    f"{self.name}: Shared point coordinate '{coordinate}' differs"
                )
        if existing["coords"].keys() != additions["coords"].keys():
            raise ValueError(f"{self.name}: Shared point coordinates differ")

        # Add new fields while preserving arrays already present in the chunk.
        fields = existing["data_vars"].copy()
        for variable, (dimensions, values) in additions["data_vars"].items():
            previous = fields.get(variable)
            if previous is not None:
                if dimensions != previous[0] or not np.array_equal(
                    values, previous[1], equal_nan=values.dtype.kind in "fcMm"
                ):
                    raise ValueError(
                        f"{self.name}: Conflicting shared point variable '{variable}'"
                    )
            else:
                fields[variable] = (dimensions, values)

        # Keep every selected field represented by the shared statistics.
        attrs = {**existing["attrs"], **additions["attrs"]}
        fields_selected = list(
            dict.fromkeys(
                existing["attrs"].get("__aggregation_fields", [])
                + additions["attrs"].get("__aggregation_fields", [])
            )
        )
        if fields_selected:
            attrs["__aggregation_fields"] = fields_selected
        return {**existing, **additions, "data_vars": fields, "attrs": attrs}

    def _collect_fields(
        self,
        mdata: MData,
        tdata: TData,
        model_results: Any,
        variables: list[str] | None = None,
    ) -> dict[str, Any]:
        """Collect point fields and compact coordinates without changing inputs.

        Parameters
        ----------
        mdata
            Engine-supplied state labels and chunk dimensions.
        tdata
            Engine-supplied target data, read without mutation.
        model_results
            Calculated point fields taking precedence over target data.
        variables
            Fields to collect instead of the configured selection.

        Returns
        -------
        payload
            Selected values, dimensions, labels and singleton-state coordinates
            for static targets. State-dependent coordinates retain every state.
        """
        values, dims = self._field_arrays(tdata, model_results, variables)
        points = np.broadcast_to(
            tdata[FC.TARGETS],
            (mdata.n_states, tdata.n_targets, tdata.n_tpoints, 3),
        )
        if points.strides[0] == 0 or np.array_equal(
            points, np.broadcast_to(points[:1], points.shape)
        ):
            points = points[:1].copy()
        return dict(
            values=values,
            dims=dims,
            states=mdata[FC.STATE],
            targets=tdata[FC.TARGET],
            tpoints=np.arange(tdata.sizes[FC.TPOINT]),
            points=points,
        )

    def _field_arrays(
        self, tdata: TData, model_results: Any, variables: list[str] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, tuple[str, ...]]]:
        """Select requested point fields and expand their declared dimensions.

        Parameters
        ----------
        tdata
            Supplied target data, read without mutation.
        model_results
            Calculated fields taking precedence over values already in ``tdata``.
        variables
            Fields to collect instead of the configured selection.

        Returns
        -------
        values
            Selected arrays, possibly read-only broadcast views of input storage.
        dimensions
            Declared dimensions for each selected field.

        Raises
        ------
        KeyError
            If a selected point field is unavailable.
        """
        if model_results is None:
            model_results = {}
        values = {}
        dims = {}
        variables = (
            variables
            if variables is not None
            else (
                _requirements(
                    [
                        v
                        for v, dimensions in tdata.dims.items()
                        if FC.TARGET in dimensions
                        and v != FC.TARGETS
                        and v not in tdata.sizes
                    ],
                    self.aggregate_points,
                    self.aggregate_states,
                    self.ambient_vars,
                    self.waked_vars,
                )
                if self.variables is None
                else _requirements(
                    self.variables,
                    self.aggregate_points,
                    self.aggregate_states,
                    self.ambient_vars,
                    self.waked_vars,
                )
            )
        )
        assert variables is not None
        for variable in variables:
            values[variable] = model_results.get(variable, tdata.get(variable))
            if values[variable] is None:
                raise KeyError(f"{self.name}: Missing point variable '{variable}'")
            dims[variable] = tdata.dims.get(variable, (FC.STATE, FC.TARGET, FC.TPOINT))
            shape = tuple(tdata.sizes[dimension] for dimension in dims[variable])
            values[variable] = np.broadcast_to(values[variable], shape)
        return values, dims

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Retain indexed point chunks for deterministic final assembly.

        Parameters
        ----------
        algo
            Calculation algorithm.
        n_chunks_states
            Total state chunks.
        n_chunks_targets
            Total target chunks.
        new_chunk_results
            Pending result-name keyed chunks; this collector consumes its key.
        collected_results
            Run-local output buffers.

        Raises
        ------
        ValueError
            If a chunk index is outside the run or already holds a different tile.
        """
        # Keep buffers outside model instances so workers share no mutable state.
        key = self._results_key
        if key in new_chunk_results:
            chunks = collected_results.setdefault(key, {})
            additions = new_chunk_results.pop(key)
            # Siblings can collect the same tile, but not a different one at its index.
            for index, tile in additions.items():
                if (
                    (index in chunks and chunks[index] is not tile)
                    or not 0 <= index[0] < n_chunks_states
                    or not 0 <= index[1] < n_chunks_targets
                ):
                    raise ValueError(f"{self.name}: Unexpected point chunk {index}")
            chunks.update(additions)

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Assemble the point dataset, retaining axes not selected for reduction.

        Parameters
        ----------
        algo
            Calculation algorithm.
        n_chunks_states
            Total state chunks.
        n_chunks_targets
            Total target chunks.
        collected_results
            Run-local shared point chunks, retained for other finalizers.

        Returns
        -------
        output_results
            The dataset keyed by its point grouping and state reduction.
            Selects the first target point and renames retained targets to
            public points, independent of the final result key.
            Known scientific variables have ``units`` attributes, including
            metre units on ``FV.X``, ``FV.Y`` and ``FV.H``.
            Unaggregated static coordinates are read-only broadcast views.
        """
        # Concatenate target tiles before joining state slabs in global order.
        chunks = collected_results[self._results_key]
        dataset = self._create_dataset(chunks, n_chunks_states, n_chunks_targets)
        results = super().finalize_results(
            algo, n_chunks_states, n_chunks_targets, collected_results
        )
        results[self.get_result_key(self._results_key)] = dataset
        return results

    def _create_dataset(
        self,
        chunks: dict[tuple[int, int], Any],
        n_chunks_states: int,
        n_chunks_targets: int,
        public: bool = True,
    ) -> Dataset:
        """Assemble this output's dataset without consuming shared point buffers."""
        if self.aggregate_states:
            chunks = {
                key: _state_statistics(
                    self._as_result_data(
                        {(0, 0): self._select_chunk_fields(chunk)}, 1, 1
                    )
                )
                if "values" in chunk
                else self._select_statistic_fields(chunk)
                for key, chunk in chunks.items()
            }
            tiles = [
                _finish_states(
                    _merge_statistics([chunks[(s, t)] for s in range(n_chunks_states)])
                )
                for t in range(n_chunks_targets)
            ]
            payload = _combine_chunks(tiles, FC.TARGET)
            if self.aggregate_points:
                payload = _spatial(
                    payload,
                    FC.TARGET,
                    [np.arange(len(payload["coords"][FC.TARGET]))],
                    farm=False,
                )
            payload = self._finish_payload(payload)
        elif self.aggregate_points:
            chunks = {
                key: self._select_statistic_fields(chunk)
                for key, chunk in chunks.items()
            }
            slabs = [
                _finish_states(
                    _merge_statistics([chunks[(s, t)] for t in range(n_chunks_targets)])
                )
                for s in range(n_chunks_states)
            ]
            payload = self._finish_payload(_combine_chunks(slabs))
        else:
            payload = self._as_result_data(
                {
                    key: self._select_chunk_fields(chunk)
                    for key, chunk in chunks.items()
                },
                n_chunks_states,
                n_chunks_targets,
                first_tpoint_only=public,
            )
        payload = self._select_result_fields(payload)
        dataset = Dataset(
            data_vars=payload["data_vars"],
            coords=payload["coords"],
            attrs=payload["attrs"],
        ).set_coords([FV.X, FV.Y, FV.H])
        if public:
            if dataset.sizes[FC.TPOINT] > 1:
                # Copy only the retained position of reduced point arrays.
                dataset = dataset.isel({FC.TPOINT: [0]})
            dataset = dataset.isel({FC.TPOINT: 0}, drop=True)
            if FC.TARGET in dataset.dims:
                dataset = dataset.rename({FC.TARGET: FC.POINT})
        return _set_units(dataset)

    def _chunk_field_names(self, available: list[str]) -> set[str]:
        """Return the input fields and geometry this output needs for assembly."""
        variables = _requirements(
            available if self.variables is None else self.variables,
            self.aggregate_points,
            self.aggregate_states,
            self.ambient_vars,
            self.waked_vars,
        )
        assert variables is not None
        return {*variables, FV.X, FV.Y, FV.H}

    def _select_chunk_fields(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Borrow only this output's fields from a shared raw tile."""
        fields = self._chunk_field_names(list(chunk["values"]))
        return {
            **chunk,
            "values": {v: a for v, a in chunk["values"].items() if v in fields},
            "dims": {v: d for v, d in chunk["dims"].items() if v in fields},
        }

    def _select_statistic_fields(self, chunk: _Results) -> _Results:
        """Borrow reduced fields, retaining the mass and circular sums needed."""
        available = chunk["attrs"]["__aggregation_fields"]
        fields = self._chunk_field_names(available)
        statistics = {_MASS, *fields}
        statistics.update(f"__{part}_{v}" for v in fields for part in ("sin", "cos"))
        return dict(
            coords=chunk["coords"],
            data_vars={
                v: entry for v, entry in chunk["data_vars"].items() if v in statistics
            },
            attrs={
                **chunk["attrs"],
                "__aggregation_fields": [v for v in available if v in fields],
            },
        )

    def _select_result_fields(self, payload: _Results) -> _Results:
        """Filter this output's fields without modifying the shared point payload."""
        fields = payload["data_vars"]
        variables = _requirements(
            list(fields) if self.variables is None else self.variables,
            None,
            False,
            self.ambient_vars,
            self.waked_vars,
        )
        assert variables is not None
        return dict(
            coords=payload["coords"],
            data_vars={
                variable: entry
                for variable, entry in fields.items()
                if variable in (FV.X, FV.Y, FV.H) or variable in variables
            },
            attrs=payload["attrs"].copy(),
        )

    def _finish_payload(self, payload: _Results) -> _Results:
        """Retain geometry while removing private aggregation dependencies."""
        if self.aggregate_points:
            payload["attrs"]["aggregate_points"] = self.aggregate_points
        variables = (
            None
            if self.variables is None
            else [
                v
                for v in self.variables
                if (self.ambient_vars or v not in FV.amb2var)
                and (self.waked_vars or v not in FV.var2amb)
            ]
            + [FV.X, FV.Y, FV.H]
        )
        return _finish(payload, variables, self.aggregate_states)

    def _file_payload(self, payload: _Results) -> _Results:
        """Reduce one complete file interval without changing scientific chunking."""
        if self.aggregate_states:
            if FC.STATE in payload["coords"]:
                payload = _state_statistics(payload)
            payload = _finish_states(payload)
        elif self.aggregate_points and FC.TARGET not in payload["coords"]:
            payload = _finish_states(payload)
        if self.aggregate_points and FC.TARGET in payload["coords"]:
            payload = _spatial(
                payload,
                FC.TARGET,
                [np.arange(len(payload["coords"][FC.TARGET]))],
                farm=False,
            )
        return (
            self._finish_payload(payload)
            if self.aggregate_points or self.aggregate_states
            else payload
        )

    def _as_result_data(
        self,
        chunks: dict[tuple[int, int], Any],
        n_chunks_states: int,
        n_chunks_targets: int,
        first_tpoint_only: bool = False,
    ) -> _Results:
        """Assemble NumPy target tiles for collection or buffered file intervals.

        Parameters
        ----------
        chunks
            Complete state/target-indexed payloads in engine-defined chunks.
        n_chunks_states
            Number of state slabs being assembled.
        n_chunks_targets
            Number of target tiles per state slab.
        first_tpoint_only
            Assemble only the public target-point position. Static coordinates
            retain their logical state dimension as broadcast views.

        Returns
        -------
        payload
            Dimensioned fields and geometry, explicit dimension labels and an
            independent attributes mapping; no xarray objects are constructed.

        Raises
        ------
        ValueError
            If engine tiles disagree on fields, dimensions or shared coordinates.
        """
        first = chunks[(0, 0)]
        for (state, target), chunk in chunks.items():
            if (
                chunk["dims"] != first["dims"]
                or chunk["values"].keys() != first["values"].keys()
            ):
                raise ValueError(f"{self.name}: Point fields differ between chunks")
            for name, reference in (
                ("states", chunks[(state, 0)]["states"]),
                ("targets", chunks[(0, target)]["targets"]),
                ("tpoints", first["tpoints"]),
            ):
                if not np.array_equal(
                    chunk[name],
                    reference,
                    equal_nan=chunk[name].dtype.kind in "fcMm",
                ):
                    raise ValueError(f"{self.name}: Point {name} differ between chunks")
        coords = self._assembled_coordinates(
            chunks, n_chunks_states, n_chunks_targets, first_tpoint_only
        )
        fields = self._assembled_fields(
            chunks, n_chunks_states, n_chunks_targets, first_tpoint_only
        )
        fields.update({v: coords.pop(v) for v in (FV.X, FV.Y, FV.H)})
        return dict(coords=coords, data_vars=fields, attrs={})

    def _assembled_coordinates(
        self,
        chunks: dict[tuple[int, int], Any],
        n_chunks_states: int,
        n_chunks_targets: int,
        first_tpoint_only: bool,
    ) -> dict[str, Any]:
        """Restore full public point coordinates from compact worker payloads.

        Parameters
        ----------
        chunks
            State/target-indexed labels and static or state-dependent coordinates.
        n_chunks_states
            Number of state slabs in global order.
        n_chunks_targets
            Number of target tiles per slab.
        first_tpoint_only
            Retain one target-point position and broadcast static coordinates.

        Returns
        -------
        coordinates
            State, target and target-point labels plus ``X``, ``Y`` and ``H``
            with dimensions ``(FC.STATE, FC.TARGET, FC.TPOINT)``.
        """
        take = slice(1) if first_tpoint_only else slice(None)
        coords = {
            FC.TPOINT: chunks[(0, 0)]["tpoints"][take],
            FC.STATE: np.concatenate(
                [chunks[(state, 0)]["states"] for state in range(n_chunks_states)]
            ),
            FC.TARGET: np.concatenate(
                [chunks[(0, target)]["targets"] for target in range(n_chunks_targets)]
            ),
        }
        # A compact tile may still move between state slabs.
        static = first_tpoint_only
        if static:
            for (_, target), chunk in chunks.items():
                points = chunk["points"][:, :, take]
                first = chunks[(0, target)]["points"][:1, :, take]
                if not np.array_equal(
                    points, np.broadcast_to(first, points.shape), equal_nan=True
                ):
                    static = False
                    break
        slabs = range(1 if static else n_chunks_states)
        points = np.concatenate(
            [
                np.concatenate(
                    [
                        np.broadcast_to(
                            chunks[(s, t)]["points"][:, :, take],
                            (
                                1 if static else len(chunks[(s, t)]["states"]),
                                len(chunks[(s, t)]["targets"]),
                                len(coords[FC.TPOINT]),
                                3,
                            ),
                        )
                        for t in range(n_chunks_targets)
                    ],
                    axis=1,
                )
                for s in slabs
            ],
            axis=0,
        )
        if static:
            points = np.broadcast_to(points, (len(coords[FC.STATE]), *points.shape[1:]))
        for i, variable in enumerate((FV.X, FV.Y, FV.H)):
            coords[variable] = ((FC.STATE, FC.TARGET, FC.TPOINT), points[..., i])
        return coords

    def _assembled_fields(
        self,
        chunks: dict[tuple[int, int], Any],
        n_chunks_states: int,
        n_chunks_targets: int,
        first_tpoint_only: bool,
    ) -> dict[str, Any]:
        """Join target tiles before state slabs along each field's declared axes.

        Parameters
        ----------
        chunks
            Complete state/target-indexed point payloads with matching schemas.
        n_chunks_states
            Number of state slabs in global order.
        n_chunks_targets
            Number of target tiles per slab.
        first_tpoint_only
            Select the first target point before concatenating tiles.

        Returns
        -------
        fields
            Dimensioned arrays suitable for dataset construction. Static axes
            use the first slab/tile rather than duplicating their values.
        """
        data_vars = {}
        for variable in chunks[(0, 0)]["values"]:
            dims = chunks[(0, 0)]["dims"][variable]
            take = tuple(
                slice(1) if first_tpoint_only and dim == FC.TPOINT else slice(None)
                for dim in dims
            )
            slabs = []
            for state in range(n_chunks_states):
                tiles = [
                    chunks[(state, target)]["values"][variable][take]
                    for target in range(n_chunks_targets)
                ]
                slabs.append(
                    np.concatenate(tiles, axis=dims.index(FC.TARGET))
                    if FC.TARGET in dims
                    else tiles[0]
                )
            values = (
                np.concatenate(slabs, axis=dims.index(FC.STATE))
                if FC.STATE in dims
                else slabs[0]
            )
            if (
                first_tpoint_only
                and FC.TPOINT in dims
                and not (FC.STATE in dims or FC.TARGET in dims)
            ):
                values = values.copy()
            data_vars[variable] = (dims, values)
        return data_vars
