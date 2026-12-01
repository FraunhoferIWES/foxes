"""Constructor-defined horizontal and vertical slice data outputs."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from pandas import Index

import foxes.constants as FC
import foxes.variables as FV
from foxes.core import Output
from foxes.core.engine import get_engine
from foxes.utils import Dict, write_nc

from . import grids
from ._aggregation import (
    _finish,
    _finish_states,
    _merge_statistics,
    _requirements,
    _state_statistics,
)
from ._result_data import _combine_chunks as _combine_result_chunks
from ._units import _set_units

if TYPE_CHECKING:
    from xarray import Dataset

    from foxes.core import Algorithm, FData, MData, Model, PointDataModelList, TData
    from foxes.core.model import LoadedData


class SliceData(Output):
    """Collect configured point slices and optionally reduce their state axis.

    This numerical output owns slice formatting independently of rendering.
    Flow plots and animations specialize this contract.

    Configure all slice decisions without creating grids or result arrays.

    Raises
    ------
    ValueError
        If ``aggregate_states`` is not a boolean.
    """

    def __init__(
        self,
        plane: str = "xy",
        variables: list[str] | None = None,
        reduction: str = "states",
        data_format: str = "xarray",
        grid_pars: dict[str, Any] | None = None,
        normalize: dict[str, float] | None = None,
        normalize_v: dict[str, float] | None = None,
        label_map: dict[str, str] | None = None,
        vmin: dict[str, float] | None = None,
        vmax: dict[str, float] | None = None,
        to_file: str | None = None,
        write_pars: dict[str, Any] | None = None,
        ret_grid: bool = False,
        ret_states: bool = False,
        result_name: str | None = None,
        aggregate_states: bool = False,
        chunk: int | tuple[int, int] | list[int | tuple[int, int]] | None = None,
        states_sel: list[Any] | None = None,
        states_isel: list[int] | None = None,
        ambient: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        plane
            ``"xy"``, ``"xz"`` or ``"yz"``.
        variables
            Point fields to return; ``None`` selects wind speed.
        reduction
            ``"states"`` retains frames; ``"mean"`` applies state weights.
        data_format
            ``"xarray"``, ``"numpy"`` or ``"pandas"``.
        grid_pars
            Grid resolution/count, bounds, fixed plane coordinate and, for
            vertical planes, ``x_direction`` in degrees.
        normalize
            Coordinate divisors keyed by ``"x"``, ``"y"`` or ``"z"``.
            Coordinates divided by a non-unit factor have units ``1``.
        normalize_v
            Field divisors keyed by variable name. Fields divided by a non-unit
            factor have units ``1``.
        label_map
            Names for returned coordinates and fields.
        vmin
            Lower clipping limits keyed by field name.
        vmax
            Upper clipping limits keyed by field name.
        to_file
            Optional destination filename.
        write_pars
            Options for the selected file format.
            NetCDF verbosity defaults to the executing algorithm's level.
        ret_grid
            Append static grid metadata to returned data.
        ret_states
            Append retained state labels to returned data.
        result_name
            Mapping key for composed outputs; ``None`` uses this model's name.
        aggregate_states
            Select normalized state means independently per point, including
            partial state selections. This selects ``reduction="mean"`` and
            uses circular means for directions. Dataset attributes retain the
            number of contributing states.
        chunk
            State-chunk index, state/target chunk pair, or a list of either.
            ``None`` selects every chunk.
        states_sel
            State labels to retain, mutually exclusive with ``states_isel``.
        states_isel
            Nonnegative positions in the input states.
        ambient
            Skip wake calculations on generated grids.
        kwargs
            Common output paths and model options.
        """
        # Scientific dependencies and grids are deferred to normal initialization.
        fields = [FV.WS] if variables is None else list(variables)
        super().__init__(
            mdata_variables=None,
            fdata_variables=None,
            tdata_variables=None,
            **kwargs,
        )
        self.plane = plane
        self.variables = variables
        self.chunk = chunk
        self.states_sel = states_sel
        self.states_isel = states_isel
        self.grid_pars = grid_pars
        self.ambient = ambient
        self._point_models: PointDataModelList | None = None
        self._chunk_size_points: int | None = None
        self.fields = tuple(fields)
        if not isinstance(aggregate_states, bool):
            raise ValueError(f"{self.name}: aggregate_states must be a boolean")
        self.aggregate_states = aggregate_states
        self.reduction = "mean" if aggregate_states else reduction
        self.data_format = data_format
        self.normalize = {} if normalize is None else dict(normalize)
        self.normalize_v = {} if normalize_v is None else dict(normalize_v)
        self.label_map = {} if label_map is None else dict(label_map)
        self.vmin = {} if vmin is None else dict(vmin)
        self.vmax = {} if vmax is None else dict(vmax)
        self.to_file = to_file
        self.write_pars = {} if write_pars is None else dict(write_pars)
        self.ret_grid = ret_grid
        self.ret_states = ret_states
        self.result_name = result_name or self.name
        self._order_key = self.var("slice_order")

    def get_result_key(self, result_name: str) -> str:
        default = self.result_name if result_name == "result" else self.var(result_name)
        return self._result_name_map.get(result_name, default)

    def get_initial_collected_results(
        self,
        algo: Algorithm,
        model_data: Dataset | None = None,
        farm_data: Dataset | None = None,
        point_data: Dataset | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Retain exact formatting references for finalization.

        Parameters
        ----------
        algo
            Executing algorithm.
        model_data
            Initial model dataset before engine subset selection.
        farm_data
            Initial or previously calculated farm dataset.
        point_data
            Initial target dataset, or ``None`` for farm calculations.
        extra_data
            Non-array model inputs.

        Returns
        -------
        output_results
            Initial results with private normalization, labels, clipping and
            writing options, consumed after formatting.
        """
        results = super().get_initial_collected_results(
            algo, model_data, farm_data, point_data, extra_data
        )
        dict.update(
            results,
            {
                self.var("write_pars"): self.write_pars,
                self.var("normalize"): self.normalize,
                self.var("normalize_v"): self.normalize_v,
                self.var("label_map"): self.label_map,
                self.var("vmin"): self.vmin,
                self.var("vmax"): self.vmax,
            },
        )
        return results

    def set_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Stash slice formatting options outside running worker models.

        Parameters
        ----------
        algo
            Calculation algorithm.
        data_stash
            Lifecycle stash retaining exact options, or ``None`` to discard them.
        sel
            Engine state selection.
        verbosity
            Lifecycle verbosity.
        """
        # Refresh the limit for reused outputs before workers see the model.
        if self.running:
            raise ValueError(f"{self.name}: Cannot set_running while running")
        engine = get_engine(error=False)
        self._chunk_size_points = None if engine is None else engine.chunk_size_points
        if self._chunk_size_points is not None and self._chunk_size_points <= 0:
            raise ValueError(f"{self.name}: chunk_size_points must be positive")
        super().set_running(algo, data_stash, sel, verbosity)

        # Keep raw selections and unused input dictionaries out of worker models.
        configuration = {
            key: vars(self).pop(key)
            for key in (
                "chunk",
                "variables",
                "states_sel",
                "states_isel",
                "grid_pars",
            )
        }
        if data_stash is not None:
            data_stash[self.name]["configuration"] = configuration
            data_stash[self.name].update(
                write_pars=self.write_pars,
                normalize=self.normalize,
                normalize_v=self.normalize_v,
                label_map=self.label_map,
                vmin=self.vmin,
                vmax=self.vmax,
            )
        del self.write_pars, self.normalize, self.normalize_v
        del self.label_map, self.vmin, self.vmax

    def unset_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Restore slice formatting references after execution.

        Parameters
        ----------
        algo
            Calculation algorithm.
        data_stash
            Lifecycle stash, or ``None`` when configuration was discarded.
        sel
            Engine state selection.
        verbosity
            Lifecycle verbosity.
        """
        # Restore caller-owned configuration only after leaving running state.
        super().unset_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            vars(self).update(data_stash[self.name].pop("configuration"))
            self.write_pars = data_stash[self.name].pop("write_pars")
            self.normalize = data_stash[self.name].pop("normalize")
            self.normalize_v = data_stash[self.name].pop("normalize_v")
            self.label_map = data_stash[self.name].pop("label_map")
            self.vmin = data_stash[self.name].pop("vmin")
            self.vmax = data_stash[self.name].pop("vmax")

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """Validate numerical formatting before initializing point collection.

        Parameters
        ----------
        algo
            Algorithm supplying farm geometry and point models.
        loaded_data
            Shared initialization mapping to extend.
        force
            Reinitialize scientific dependencies and loaded configuration.
        verbosity
            Initialization verbosity.

        Returns
        -------
        loaded_data
            Shared data containing grids, optional selection masks and state ranks.

        Raises
        ------
        ValueError
            If reduction, format, normalization or point configuration is invalid,
            or initialization is attempted while running.
        """
        # Reject unsupported output shapes before loading scientific dependencies.
        if self.reduction not in ("states", "mean"):
            raise ValueError(f"{self.name}: Unknown reduction '{self.reduction}'")
        if self.data_format not in ("numpy", "pandas", "xarray"):
            raise ValueError(f"{self.name}: Unknown data format '{self.data_format}'")
        for value in [*self.normalize.values(), *self.normalize_v.values()]:
            if not np.isfinite(value) or value == 0:
                raise ValueError(
                    f"{self.name}: Normalization divisors must be finite and nonzero"
                )
        return self._initialize_grid(algo, loaded_data, force, verbosity)

    def load_data(
        self,
        algo: Algorithm,
        loaded_data: LoadedData,
        force: bool = False,
        verbosity: int = 0,
    ) -> None:
        """Load grids and state ordering as engine-owned model data.

        Parameters
        ----------
        algo
            Algorithm supplying input state labels and farm geometry.
        loaded_data
            Shared initialization data extended with a static point grid and
            integer ``(FC.STATE,)`` ranks for the requested state order.
        force
            Overwrite previously loaded model data.
        verbosity
            Initialization verbosity.
        """
        self._load_grid_data(algo, loaded_data, force, verbosity)
        states = np.asarray(algo.states.index())
        labels = self.states_sel
        if self.states_isel is not None:
            labels = states[self.states_isel]
        ranks = np.arange(len(states))
        if labels is not None:
            positions = Index(states).get_indexer(labels)
            ranks[positions] = np.arange(len(positions))
        loaded_data["data_vars"][self._order_key] = ((FC.STATE,), ranks)

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Collect numerical targets and their configured state ordering.

        Parameters
        ----------
        algo
            Executing algorithm supplying initialized scientific point models.
        mdata
            Chunk metadata including this output's loaded state ranks and mask.
        fdata
            Farm-ordered scientific inputs.
        tdata
            Supplied target data, or ``None`` to evaluate the configured grid.
        model_results
            Scientific calculation returns passed to the point collector.
        chunk_results
            Shared payload mapping to extend, or ``None`` to create one.

        Returns
        -------
        chunk_results
            Shared mapping extended under this output's private slice-chunk key.
            Supplied target data is cached under ``FC.SLICE_RESULTS``. State-
            resolved results retain fields and state ranks; means contain
            weighted sums of shape ``(1, n_points)`` and no per-state fields.
        """
        results = self._collect_chunk(
            algo, mdata, fdata, tdata, model_results, chunk_results
        )
        if self._result_key in results and results[self._result_key] is not None:
            ranks = mdata[self._order_key]
            selection = None if self._selection is None else mdata[self._selection]
            payload = results[self._result_key]
            ranks = ranks if selection is None else ranks[selection]
            if self.reduction == "mean":
                state_indices = (
                    tuple(range(len(mdata[FC.STATE])))
                    if selection is None
                    else tuple(np.flatnonzero(selection))
                )
                self._reduce_mean_chunk(
                    payload,
                    ranks,
                    results.get(FC.SLICE_RESULTS),
                    state_indices,
                )
            else:
                payload["order"] = ranks.copy()
        return results

    def _reduce_mean_chunk(
        self,
        payload: dict[str, Any],
        ranks: np.ndarray,
        shared: dict[str, Any] | None,
        state_indices: tuple[int, ...],
    ) -> None:
        """Replace state frames with weighted point sums before worker transport.

        Parameters
        ----------
        payload
            Mutable chunk payload. Fields become ``(1, point)`` weighted sums;
            coordinates and overlays retain only one state row. Raw weights
            and unused state labels are removed without renormalizing weights.
        ranks
            Original input-state positions, used to select the first overlay
            and preserve requested state-label ordering.
        shared
            Shared raw chunk data used to reuse weighted field sums, if supplied.
        state_indices
            Input positions identifying the selected states in this chunk.

        Raises
        ------
        ValueError
            If target coordinates change across states.
        """
        points = payload["points"]
        if not np.allclose(points, points[:1], rtol=0, atol=1e-10):
            raise ValueError(f"{self.name}: Slice targets must be static across states")
        if self.aggregate_states:
            payload["statistics"] = _state_statistics(
                dict(
                    coords={
                        FC.STATE: payload["states"],
                        FC.POINT: np.arange(points.shape[1]),
                    },
                    data_vars={
                        v: ((FC.STATE, FC.POINT), d)
                        for v, d in payload["values"].items()
                    },
                    attrs={},
                )
            )
            payload["values"] = {}
        else:
            weights = payload["values"][FV.WEIGHT]
            cache = (
                None
                if shared is None
                else shared.setdefault("mean_values", {}).setdefault(state_indices, {})
            )
            values = {}
            for variable in self.fields:
                if cache is not None and variable in cache:
                    values[variable] = cache[variable]
                    continue
                values[variable] = np.sum(
                    payload["values"][variable] * weights, axis=0, keepdims=True
                )
                if cache is not None:
                    cache[variable] = values[variable]
            payload["values"] = values
        first = int(np.argmin(ranks))
        payload["farm"] = {v: d[first : first + 1] for v, d in payload["farm"].items()}
        payload["points"] = points[:1]
        payload["first_rank"] = int(ranks[first])
        payload["order"] = ranks.copy() if self.ret_states else np.empty(0, dtype=int)
        if not self.ret_states:
            payload["states"] = np.array(["mean"])

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Combine point tiles and return the configured slice representation.

        Parameters
        ----------
        algo
            Executing algorithm.
        n_chunks_states
            Total state chunks.
        n_chunks_targets
            Total point chunks.
        collected_results
            Run-local chunk buffers and formatting options consumed by this output.
        """
        # Assemble numerical slices in their configured state order.
        chunks = collected_results.pop(self._result_key, {})
        selected = self._selected_chunks(chunks, n_chunks_states, n_chunks_targets)
        if not selected:
            raise ValueError(f"{self.name}: No selected slice data")
        payload = self._combine_chunks(selected)
        if self.reduction != "mean":
            first_tiles = [
                min(key for key in selected if key[0] == state)
                for state in sorted({key[0] for key in selected})
            ]
            indices = np.argsort(
                np.concatenate([selected[k]["order"] for k in first_tiles])
            )
            payload = {
                **payload,
                "states": payload["states"][indices],
                "points": payload["points"][indices],
                "farm": {v: d[indices] for v, d in payload["farm"].items()},
                "values": {v: d[indices] for v, d in payload["values"].items()},
            }
        result = self.format_payload(algo, payload, collected_results)

        # Consume only this slice's private formatting inputs.
        collected_results.pop(self.var("write_pars"))
        collected_results.pop(self.var("normalize"))
        collected_results.pop(self.var("normalize_v"))
        collected_results.pop(self.var("label_map"))
        collected_results.pop(self.var("vmin"))
        collected_results.pop(self.var("vmax"))
        return Dict({self.get_result_key("result"): result}, _name="output_results")

    def _join_mean_tiles(self, tiles: list[dict[str, Any]]) -> dict[str, Any]:
        """Join target tiles for one state slab, retaining reduced statistics."""
        if any(
            not np.array_equal(tile["states"], tiles[0]["states"]) for tile in tiles
        ):
            raise ValueError(f"{self.name}: Target tiles have inconsistent states")
        slab = {
            **tiles[0],
            "points": np.concatenate([tile["points"] for tile in tiles], axis=1),
            "values": {},
        }
        if self.aggregate_states:
            slab["statistics"] = _combine_result_chunks(
                [tile["statistics"] for tile in tiles],
                FC.POINT,
            )
        else:
            slab["values"] = {
                variable: np.concatenate(
                    [tile["values"][variable] for tile in tiles], axis=1
                )
                for variable in self.fields
            }
        return slab

    def _combine_chunks(
        self, chunks: dict[tuple[int, int], dict[str, Any]]
    ) -> dict[str, Any]:
        """Merge mean sums or state frames without recreating eliminated axes.

        Parameters
        ----------
        chunks
            Nonempty state/target-indexed payloads. Mean chunks already contain
            singleton-state weighted sums and input-order metadata.

        Returns
        -------
        payload
            Combined point fields, coordinates and overlay geometry. Mean fields
            keep one state row; returned labels retain original input order.

        Raises
        ------
        ValueError
            If target tiles disagree on states or mean chunks have different
            target coordinates.
        """
        if self.reduction != "mean":
            return self._combine_state_chunks(chunks)
        slabs = []
        for state in sorted({key[0] for key in chunks}):
            tiles = [chunks[key] for key in sorted(chunks) if key[0] == state]
            slabs.append(self._join_mean_tiles(tiles))
        points = slabs[0]["points"]
        if any(
            s["points"].shape != points.shape
            or not np.allclose(s["points"], points, rtol=0, atol=1e-10)
            for s in slabs[1:]
        ):
            raise ValueError(f"{self.name}: Slice targets must be static across states")
        first = min(slabs, key=lambda s: s["first_rank"])
        states = np.array(["mean"])
        if self.ret_states:
            order = np.concatenate([s["order"] for s in slabs])
            states = np.concatenate([s["states"] for s in slabs])[np.argsort(order)]
        attributes = {}
        if self.aggregate_states:
            reduced = _finish(
                _finish_states(_merge_statistics([s["statistics"] for s in slabs])),
                list(self.fields),
                True,
            )
            values = {v: d[None] for v, (_, d) in reduced["data_vars"].items()}
            attributes = reduced["attrs"]
        else:
            values = {
                v: np.sum([s["values"][v] for s in slabs], axis=0) for v in self.fields
            }
        return {
            "states": states,
            "farm": first["farm"],
            "points": points,
            "values": values,
            "attrs": attributes,
        }

    def _grid_data(self, payload: dict[str, Any]) -> tuple[Any, Any, Any, np.ndarray]:
        """Recover rectangular plane coordinates from actual supplied targets.

        Parameters
        ----------
        payload
            Selected points with shape ``(state, point, 3)``.

        Returns
        -------
        x
            Projected x coordinates, scalar when normal to the selected plane.
        y
            Projected y coordinates, scalar when normal to the selected plane.
        z
            Projected z coordinates, scalar when normal to the selected plane.
        points
            First state row in original world-coordinate target order.

        Raises
        ------
        ValueError
            If targets move across states or do not form one rectangular plane.
        """
        points = payload["points"]
        if not np.allclose(points, points[:1], rtol=0, atol=1e-10):
            raise ValueError(f"{self.name}: Slice targets must be static across states")
        points = points[0]
        projected = grids.project_points(
            points, self.plane, self._grid_options.get("x_direction", 270)
        )
        axes = [np.unique(np.round(projected[:, i], 10)) for i in range(3)]
        active = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[self.plane]
        a, b, c = active
        if (
            len(axes[c]) != 1
            or len(axes[a]) * len(axes[b]) != len(points)
            or len(np.unique(np.round(projected[:, (a, b)], 10), axis=0)) != len(points)
        ):
            raise ValueError(
                f"{self.name}: Targets do not form a rectangular {self.plane} plane"
            )
        return tuple(axes[i] if i != c else axes[i][0] for i in range(3)) + (points,)

    def format_payload(
        self,
        algo: Algorithm,
        payload: dict[str, Any],
        collected_results: Dict[str, Any],
    ) -> Any:
        """Format run-local values using constructor-defined reduction and names.

        Parameters
        ----------
        algo
            Executing algorithm, available to specialized renderers.
        payload
            Combined selected states, static target coordinates and point fields.
        collected_results
            Run-local results containing this slice's private formatting options.

        Returns
        -------
        data
            Data in the selected NumPy, pandas or xarray representation, reduced
            over states when configured. If requested, append state labels and
            then static grid metadata in a tuple. Write ``to_file`` when set.
        """
        result = self._format_data(payload, collected_results)
        if self.to_file is not None:
            self._write_data(
                result, algo.verbosity, collected_results[self.var("write_pars")]
            )
        returned = [result]
        if self.ret_states:
            returned.append(payload["states"])
        if self.ret_grid:
            returned.append(self._grid_data(payload))
        return returned[0] if len(returned) == 1 else tuple(returned)

    def _format_data(
        self, payload: dict[str, Any], collected_results: Dict[str, Any]
    ) -> Any:
        """Format fields without writing intermediate plane datasets.

        Parameters
        ----------
        payload
            Combined point fields, static coordinates and selected state labels.
        collected_results
            Run-local results containing private formatting options.

        Returns
        -------
        data
            NumPy, pandas or xarray representation with normalized plane
            coordinates. State means omit the state axis; state-resolved data
            retains it. Source coordinates and field arrays are not mutated.
        """
        # Select the actual point order and normalize independent coordinate copies.
        grid = self._grid_data(payload)
        positions = dict(zip("xyz", grid[:3]))
        a_name, b_name = self.plane[0], self.plane[1]
        c_name = next(c for c in "xyz" if c not in self.plane)
        normalize = collected_results[self.var("normalize")]
        label_map = collected_results[self.var("label_map")]
        a = positions[a_name] / normalize.get(a_name, 1)
        b = positions[b_name] / normalize.get(b_name, 1)
        c = positions[c_name] / normalize.get(c_name, 1)
        data = self._field_data(payload, collected_results)
        if self.reduction == "mean":
            data = {v: d[0] for v, d in data.items()}

        # Convert at finalization so workers never construct output datasets.
        suffix = "p" if self.reduction == "mean" else "sp"
        args = (data, a, b) if suffix == "p" else (data, payload["states"], a, b)
        if self.data_format == "numpy":
            return getattr(grids, f"np2np_{suffix}")(*args)
        if self.data_format == "pandas":
            return getattr(grids, f"np2pd_{suffix}")(*args, self.plane, label_map)
        result = getattr(grids, f"np2xr_{suffix}")(*args, c, self.plane, label_map)
        result.attrs.update(payload.get("attrs", {}))

        # Divisors change the represented quantity, not just its display label.
        _set_units(
            result,
            label_map=label_map,
            dimensionless=[
                key
                for options in (normalize, collected_results[self.var("normalize_v")])
                for key, value in options.items()
                if value != 1
            ],
        )

        return result

    def _field_data(
        self, payload: dict[str, Any], collected_results: Dict[str, Any]
    ) -> dict[str, np.ndarray]:
        """Order supplied targets and apply configured field transforms.

        Parameters
        ----------
        payload
            Combined point fields and coordinates in supplied target order.
        collected_results
            Run-local results containing private field scaling and clipping options.

        Returns
        -------
        values
            Selected ``(state, point)`` arrays in rectangular plane order, with
            configured field transforms applied to independent arrays.
        """
        projected = grids.project_points(
            payload["points"][0],
            self.plane,
            self._grid_options.get("x_direction", 270),
        )
        a, b = ("xyz".index(axis) for axis in self.plane)
        order = np.lexsort(
            (np.round(projected[:, b], 10), np.round(projected[:, a], 10))
        )
        data = {v: payload["values"][v][:, order] for v in self.fields}
        return {
            v: np.clip(
                d / collected_results[self.var("normalize_v")].get(v, 1),
                collected_results[self.var("vmin")].get(v, -np.inf),
                collected_results[self.var("vmax")].get(v, np.inf),
            )
            for v, d in data.items()
        }

    def _required_variables(self) -> tuple[str, ...]:
        """Request state weights only for weighted mean reductions."""
        variables = tuple(dict.fromkeys(self._variables))
        if self.aggregate_states:
            required = _requirements(list(variables), None, True)
            assert required is not None
            return tuple(required)
        if self.reduction == "mean":
            variables = tuple(dict.fromkeys([*variables, FV.WEIGHT]))
        return variables

    def _write_data(
        self, data: Any, verbosity: int, write_pars: dict[str, Any]
    ) -> None:
        """Write the selected representation without retaining the result.

        Parameters
        ----------
        data
            Final NumPy, pandas or xarray result. The configured format selects
            its writer, destination and ``write_pars`` options.
        verbosity
            Algorithm verbosity, used unless overridden in NetCDF write options.
        write_pars
            Parent-owned options for the selected writer.
        """
        if self.to_file is None:
            raise ValueError(f"{self.name}: No output filename configured")
        path = self.get_fpath(self.to_file)
        if self.data_format == "xarray":
            options = {"verbosity": verbosity, **write_pars}
            write_nc(data, path, **options)
        elif self.data_format == "pandas":
            self.write(str(self.to_file), data, **write_pars)
        else:
            data.tofile(path, **write_pars)

    def _initialize_grid(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """Validate configuration and prepare fields, selections and submodels.

        Parameters
        ----------
        algo
            Farm algorithm whose wake models calculate requested point fields.
        loaded_data
            Shared initialization data to extend.
        force
            Reinitialize the output and its point models.
        verbosity
            Initialization verbosity.

        Returns
        -------
        loaded_data
            Combined loaded model data.

        Raises
        ------
        ValueError
            If the plane, variables or selections are invalid,
            or initialization is attempted while running.
        """
        # Reject invalid configuration before loading scientific model data.
        if self.running:
            raise ValueError(f"{self.name}: Cannot initialize while running")
        if not self.initialized or force:
            self.chunks = tuple(self._validated_selections())
            self._variables = tuple(
                [FV.WS] if self.variables is None else self.variables
            )
            if not self._variables or any(
                not isinstance(v, str) or not v for v in self._variables
            ):
                raise ValueError(
                    f"{self.name}: variables must contain nonempty field names"
                )
            self._grid_options = deepcopy(self.grid_pars or {})
            self._result_key = self.var("slice_chunks")
            self._grid_key = self.var("slice_points")
            self._selection_key = self.var("slice_selection")
            self._chunk_size_points = None

            # Build scientific dependencies only during initialization.
            self._point_models, self._point_parameters = algo._collect_point_models(
                ambient=self.ambient
            )
        return super().initialize(algo, loaded_data, force, verbosity)

    def _validated_selections(self) -> list[int | tuple[int, int] | None]:
        """Validate plane, chunk selections and mutually exclusive state selectors.

        Returns
        -------
        selections
            Configured state-chunk indices or state/target pairs. A ``None``
            entry selects every chunk; the configuration itself is not mutated.

        Raises
        ------
        ValueError
            If the plane is unknown, both state selectors are supplied, or
            chunk/state positions are not nonnegative integers.
        """
        if self.plane not in ("xy", "xz", "yz"):
            raise ValueError(f"{self.name}: Unknown plane '{self.plane}'")
        if self.states_sel is not None and self.states_isel is not None:
            raise ValueError(f"{self.name}: Choose states_sel or states_isel")
        selections: list[int | tuple[int, int] | None] = (
            list(self.chunk) if isinstance(self.chunk, list) else [self.chunk]
        )
        for selection in selections:
            indices = selection if isinstance(selection, tuple) else (selection,)
            if selection is not None and (
                len(indices) not in (1, 2)
                or isinstance(selection, tuple)
                and len(indices) != 2
                or any(
                    isinstance(i, bool) or not isinstance(i, int) or i < 0
                    for i in indices
                )
            ):
                raise ValueError(f"{self.name}: Invalid chunk selection {selection!r}")
        if self.states_isel is not None and any(
            isinstance(i, bool) or not isinstance(i, int) or i < 0
            for i in self.states_isel
        ):
            raise ValueError(
                f"{self.name}: State positions must be nonnegative integers"
            )
        return selections

    def _load_grid_data(
        self,
        algo: Algorithm,
        loaded_data: LoadedData,
        force: bool = False,
        verbosity: int = 0,
    ) -> None:
        """Load shared grid coordinates and a partial state-selection variable.

        Parameters
        ----------
        algo
            Algorithm supplying all turbine positions and hub heights.
        loaded_data
            Initialization mapping extended with static points in ``extra_data``
            and, when needed, a boolean ``(FC.STATE,)`` selection in ``data_vars``.
        force
            Overwrite previously loaded model data.
        verbosity
            Initialization verbosity.
        """
        from . import grids
        from ._point_calculation import farm_bounds

        super().load_data(algo, loaded_data, force, verbosity)
        bounds = farm_bounds(algo, self.name)
        grid_pars = deepcopy(self.grid_pars or {})
        if grid_pars.get("n_img_points") is None:
            grid_pars.setdefault("resolution", 100.0)
        points = getattr(grids, f"get_grid_{self.plane}")(bounds, **grid_pars)[-1]
        points.setflags(write=False)
        loaded_data["extra_data"][self._grid_key] = points

        # Partial selections follow the state dimension and are sliced by engines.
        states = Index(algo.states.index())
        selection = None
        if self.states_sel is not None:
            positions = states.get_indexer(self.states_sel)
            if np.any(positions < 0):
                raise ValueError(f"{self.name}: Selected state labels are unavailable")
            selection = np.zeros(len(states), dtype=bool)
            selection[positions] = True
        elif self.states_isel is not None:
            if any(i >= len(states) for i in self.states_isel):
                raise ValueError(f"{self.name}: State position outside input states")
            selection = np.zeros(len(states), dtype=bool)
            selection[self.states_isel] = True
        self._selection = None
        loaded_data["data_vars"].pop(self._selection_key, None)
        if selection is not None and not np.all(selection):
            self._selection = self._selection_key
            loaded_data["data_vars"][self._selection_key] = ((FC.STATE,), selection)

    def get_calc_points(self, algo: Algorithm) -> np.ndarray | None:
        """Return the static flow grid used by ``calc_outputs``.

        Parameters
        ----------
        algo
            Initialized algorithm owning the grid in loaded extra data.

        Returns
        -------
        points
            Read-only grid coordinates with shape ``(n_points, 3)``.

        Raises
        ------
        ValueError
            If the output has not been initialized or is currently running.
        """
        if not self.initialized or self.running:
            raise ValueError(
                f"{self.name}: Calculation points require an initialized, "
                "non-running output"
            )
        return algo.loaded_data["extra_data"][self._grid_key]

    def sub_models(self) -> list[Model]:
        """Return point models participating in the normal model lifecycle.

        Returns
        -------
        models
            The initialized point-model chain, if present.
        """
        # Propagate initialization and running state to scientific dependencies.
        return [] if self._point_models is None else [self._point_models]

    def _collect_chunk(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Collect supplied targets or evaluate shared-grid blocks for one chunk.

        Parameters
        ----------
        algo
            Running farm algorithm.
        mdata
            Complete chunk model data in prepared farm order.
        fdata
            Complete chunk farm data in farm order.
        tdata
            Existing target coordinates and fields, or ``None`` for a farm run.
        model_results
            Scientific calculation returns, unused here.
        chunk_results
            Shared output payload mapping to extend.

        Returns
        -------
        chunk_results
            Mapping containing this output's private payload and, for supplied
            targets, shared slice data under ``FC.SLICE_RESULTS``.

        Raises
        ------
        KeyError
            If a required target field or shared grid is unavailable.
        """
        # Leave other outputs untouched and skip unselected chunk tasks.
        results = super().calculate(
            algo, mdata, fdata, tdata, model_results, chunk_results
        )
        key = (mdata.chunki_states, mdata.chunki_points)
        if not any(c is None or c == key or c == key[0] for c in self.chunks):
            return results
        selection = None if self._selection is None else mdata[self._selection]
        if selection is not None and not np.any(selection):
            results[self._result_key] = None
            return results

        # Reuse target arrays and matching weighted means from sibling outputs.
        if tdata is None:
            points, values = self._calculate_grid(algo, mdata, fdata)
            payload = self._create_chunk_payload(mdata, fdata, points, values)
        else:
            payload = self._collect_shared_targets(mdata, fdata, tdata, results)

        # Reuse selected arrays for outputs with the same state mask.
        if selection is not None and not np.all(selection):
            if tdata is None:
                payload = self._select_chunk_states(payload, selection)
            else:
                payload = self._select_shared_states(
                    payload, selection, results[FC.SLICE_RESULTS]
                )
        results[self._result_key] = payload
        return results

    def _create_chunk_payload(
        self,
        mdata: MData,
        fdata: FData,
        points: np.ndarray,
        values: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        """Create a private chunk payload for output-generated points."""
        # Keep generated coordinates and values together in this output's payload.
        return {
            "states": mdata[FC.STATE].copy(),
            "farm": self._collect_farm_data(fdata),
            "points": points,
            "values": values,
        }

    def _collect_shared_targets(
        self,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        results: Dict[str, Any],
    ) -> dict[str, Any]:
        """Reuse raw target arrays collected by sibling slice outputs."""
        # Build the shared source arrays only once for this target object.
        shared = results.get(FC.SLICE_RESULTS)
        if shared is None:
            shared = self._create_shared_targets(mdata, tdata)
            results[FC.SLICE_RESULTS] = shared
        elif (
            not isinstance(shared, dict)
            or shared.get("source_id") != id(tdata)
            or not np.array_equal(shared["states"], mdata[FC.STATE])
        ):
            raise ValueError(
                f"{self.name}: Shared slice data requires identical target and "
                "state chunks"
            )

        # Extend shared arrays with this output's additional requirements.
        self._extend_shared_targets(mdata, fdata, tdata, shared)

        # Keep output-specific mappings separate while borrowing shared arrays.
        return {
            "states": shared["states"],
            "farm": {
                v: shared["farm"][v]
                for v in self._farm_variables()
                if v in shared["farm"]
            },
            "points": shared["points"],
            "values": {v: shared["values"][v] for v in self._required_variables()},
        }

    def _create_shared_targets(self, mdata: MData, tdata: TData) -> dict[str, Any]:
        """Create shared coordinates and target fields for one chunk."""
        # Retain one copied source for later sibling outputs.
        points, values = self._collect_targets(mdata, tdata)
        return {
            "source_id": id(tdata),
            "states": mdata[FC.STATE].copy(),
            "farm": {},
            "points": points,
            "values": values,
        }

    def _extend_shared_targets(
        self,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        shared: dict[str, Any],
    ) -> None:
        """Add target fields and farm overlays missing from shared chunk data."""
        # Collect only target fields that earlier outputs did not already copy.
        missing = tuple(
            v for v in self._required_variables() if v not in shared["values"]
        )
        if missing:
            _, additions = self._collect_targets(
                mdata, tdata, variables=missing, include_points=False
            )
            shared["values"].update(additions)
        self._extend_farm_data(shared["farm"], fdata)

    def _collect_farm_data(self, fdata: FData) -> dict[str, np.ndarray]:
        """Copy configured farm overlays into an output chunk."""
        # Preserve farm ordering and avoid borrowing writable source arrays.
        farm: dict[str, np.ndarray] = {}
        self._extend_farm_data(farm, fdata)
        return farm

    def _select_chunk_states(
        self, payload: dict[str, Any], selection: np.ndarray
    ) -> dict[str, Any]:
        """Select states into output-owned arrays for nonshared grid data."""
        # Keep state, field and farm selections aligned within this output.
        return {
            "states": payload["states"][selection],
            "farm": {v: d[selection] for v, d in payload["farm"].items()},
            "points": (
                payload["points"]
                if payload["points"].shape[0] == 1
                else payload["points"][selection]
            ),
            "values": {v: d[selection] for v, d in payload["values"].items()},
        }

    def _select_shared_states(
        self,
        payload: dict[str, Any],
        selection: np.ndarray,
        shared: dict[str, Any],
    ) -> dict[str, Any]:
        """Share selected arrays across outputs with an identical state mask."""
        # Cache one selected array set per source-state index tuple.
        indices = tuple(np.flatnonzero(selection))
        selected = shared.setdefault("selected", {}).get(indices)
        if selected is None:
            selected = {
                "states": payload["states"][selection],
                "farm": {},
                "points": (
                    payload["points"]
                    if payload["points"].shape[0] == 1
                    else payload["points"][selection]
                ),
                "values": {},
            }
            shared["selected"][indices] = selected

        # Extend cached field mappings when siblings request additional variables.
        for key in ("farm", "values"):
            for variable, data in payload[key].items():
                if variable not in selected[key]:
                    selected[key][variable] = data[selection]

        # Keep each output's mapping mutable without copying numerical arrays.
        return {
            "states": selected["states"],
            "farm": selected["farm"].copy(),
            "points": selected["points"],
            "values": selected["values"].copy(),
        }

    def _extend_farm_data(self, farm: dict[str, np.ndarray], fdata: FData) -> None:
        """Add farm overlays requested by the current output to shared data."""
        # Keep a single broadcast copy for each farm overlay.
        for variable in self._farm_variables():
            if variable in farm or variable not in fdata:
                continue
            if fdata.dims[variable] == (FC.STATE, FC.TURBINE):
                farm[variable] = np.broadcast_to(
                    fdata[variable], (fdata.n_states, fdata.n_turbines)
                ).copy()

    def _collect_targets(
        self,
        mdata: MData,
        tdata: TData,
        variables: tuple[str, ...] | None = None,
        include_points: bool = True,
    ) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
        """Copy supplied coordinates and fields in target/target-point order.

        Parameters
        ----------
        mdata
            Metadata defining the current state count.
        tdata
            Supplied target data, read without mutation.
        variables
            Fields to copy; ``None`` selects this output's required fields.
        include_points
            Whether to copy coordinates along with fields.

        Returns
        -------
        points
            Flattened coordinates, with a singleton state axis when static, or
            ``None`` when only missing fields are collected.
        values
            Required fields as copied ``(state, target * tpoint)`` arrays.

        Raises
        ------
        KeyError
            If a required scientific point field is absent.
        """
        # Expand broadcast axes before flattening target/target-point dimensions.
        shape = (mdata.n_states, tdata.n_targets, tdata.n_tpoints)
        points = None
        if include_points:
            points = np.broadcast_to(tdata[FC.TARGETS], (*shape, 3))
            if np.array_equal(points, np.broadcast_to(points[:1], points.shape)):
                points = points[:1]
        values = {}
        for variable in self._required_variables() if variables is None else variables:
            if variable not in tdata:
                raise KeyError(f"{self.name}: Missing target field '{variable}'")
            values[variable] = (
                np.broadcast_to(tdata[variable], shape).reshape(shape[0], -1).copy()
            )
        if points is not None:
            points = points.reshape(points.shape[0], -1, 3).copy()
        return points, values

    def _calculate_grid(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Evaluate loaded grid points in bounded private target containers.

        Parameters
        ----------
        algo
            Running algorithm supplying scientific point-model context.
        mdata
            Chunk metadata and shared grid coordinates in ``extra_data``.
        fdata
            Farm-ordered scientific inputs, borrowed without mutation.

        Returns
        -------
        points
            Shared static coordinates with shape ``(1, point, 3)``.
        values
            Required field arrays with shape ``(state, point)``.

        Raises
        ------
        RuntimeError
            If scientific point dependencies were not initialized.
        """
        from ._point_calculation import point_blocks

        # Keep shared extra-data arrays out of expensive deep copies.
        if self._point_models is None:
            raise RuntimeError(f"{self.name}: Initialize output before calculating")
        points = mdata.extra_data[self._grid_key]
        variables = self._required_variables()
        blocks: dict[str, list[np.ndarray]] = {v: [] for v in variables}

        # Release each temporary target container before evaluating the next block.
        for target_data in point_blocks(
            algo,
            mdata,
            fdata,
            points,
            self._point_models,
            self._point_parameters,
            self._chunk_size_points,
        ):
            for variable in variables:
                blocks[variable].append(target_data[variable][:, :, 0].copy())
        return (
            points[None, :, :],
            {v: np.concatenate(parts, axis=1) for v, parts in blocks.items()},
        )

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Buffer private chunk payloads without rendering or writing.

        Parameters
        ----------
        algo
            Calculation algorithm; unused by buffering.
        n_chunks_states
            Number of state chunks.
        n_chunks_targets
            Number of target chunks.
        new_chunk_results
            Pending chunk payloads, including other outputs.
        collected_results
            Run-local buffers, keyed by this output's private result name.
        """
        # Discard the temporary shared cache after output payloads hold its arrays.
        new_chunk_results.pop(FC.SLICE_RESULTS, None)

        # Keep all run-local aggregation outside model instances.
        collected_results.setdefault(self._result_key, {}).update(
            new_chunk_results.pop(self._result_key, {})
        )

    def _selected_chunks(
        self,
        chunks: dict[tuple[int, int], Any],
        n_chunks_states: int,
        n_chunks_targets: int,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Validate selected chunk indices and discard empty state selections.

        Parameters
        ----------
        chunks
            Payloads keyed by state/target chunk index. ``None`` payloads denote
            chunks whose states were excluded by the configured selection.
        n_chunks_states
            Total number of engine state chunks.
        n_chunks_targets
            Total number of engine target chunks.

        Returns
        -------
        selected
            Nonempty payloads with unchanged chunk keys and borrowed arrays.

        Raises
        ------
        ValueError
            If an explicit chunk selection is absent or expected tiles are missing.
        """
        # Validate explicit chunk indices rather than silently ignoring mistakes.
        for selection in self.chunks:
            if selection is not None and not any(
                selection == key or selection == key[0] for key in chunks
            ):
                raise ValueError(
                    f"{self.name}: Selected chunk {selection} is unavailable"
                )
        expected = {
            (s, t)
            for s in range(n_chunks_states)
            for t in range(n_chunks_targets)
            if any(c is None or c == (s, t) or c == s for c in self.chunks)
        }
        if set(chunks) != expected:
            raise ValueError(
                f"{self.name}: Missing slice chunks {expected - set(chunks)}"
            )
        return {key: payload for key, payload in chunks.items() if payload is not None}

    def _combine_state_chunks(
        self,
        chunks: dict[tuple[int, int], dict[str, Any]],
    ) -> dict[str, Any]:
        """Assemble selected chunks in engine order, not result-arrival order.

        Parameters
        ----------
        chunks
            Nonempty state/target-indexed payloads with state coordinates,
            farm overlays, flattened target points and scientific fields.

        Returns
        -------
        payload
            State-ordered labels, overlays and ``(state, point)`` fields, with
            full ``(state, point, 3)`` coordinates. Source arrays are not mutated.

        Raises
        ------
        ValueError
            If target tiles disagree on states or state slabs have different
            point counts.
        """
        from ._point_calculation import join_point_tiles

        slabs = []
        for state in sorted({key[0] for key in chunks}):
            tiles = [chunks[key] for key in sorted(chunks) if key[0] == state]
            slabs.append(join_point_tiles(tiles, self.name))
        if len({s["points"].shape[1] for s in slabs}) != 1:
            raise ValueError(
                f"{self.name}: Selected chunks have different point counts"
            )

        # Concatenate identically shaped state slabs without sorting state labels.
        return dict(
            states=np.concatenate([s["states"] for s in slabs]),
            farm={
                v: np.concatenate([s["farm"][v] for s in slabs])
                for v in slabs[0]["farm"]
            },
            points=np.concatenate([s["points"] for s in slabs]),
            values={
                v: np.concatenate([s["values"][v] for s in slabs])
                for v in slabs[0]["values"]
            },
        )

    def _farm_variables(self) -> tuple[str, ...]:
        """Return farm metadata needed by final rendering, if any."""
        return ()
