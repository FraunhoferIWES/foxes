"""Constructor-defined horizontal and vertical slice data outputs."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from pandas import Index

import foxes.constants as FC
import foxes.variables as FV
from foxes.core import Output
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
from .point_results import PointResultsOutput

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xarray import Dataset

    from foxes.core import Algorithm, FData, MData, TData
    from foxes.core.model import LoadedData


class SliceData(PointResultsOutput):
    """Collect configured point slices and optionally reduce their state axis.

    This numerical output owns slice formatting independently of rendering.
    Flow plots and animations specialize this contract.
    Vertical grids are matched in the projected frame with a roundoff
    tolerance based on the magnitude of the world coordinates.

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
            variables=fields,
            aggregate_states=aggregate_states or reduction == "mean",
            **kwargs,
        )
        self._mdata_variables = None
        self._fdata_variables = None
        self.plane = plane
        self.variables = fields
        self.chunk = chunk
        self.states_sel = states_sel
        self.states_isel = states_isel
        self.grid_pars = grid_pars
        self.ambient = ambient
        self.fields = tuple(fields)
        if not isinstance(aggregate_states, bool):
            raise ValueError(f"{self.name}: aggregate_states must be a boolean")
        self._normalize_states = aggregate_states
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

    @property
    def _calc_points_ambient(self) -> bool:
        """Use the slice's ambient setting when it supplies the grid."""
        return self.ambient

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
        # The base prepares shared point dependencies and the engine block limit.
        super().set_running(algo, data_stash, sel, verbosity)

        # Keep raw selections and unused input dictionaries out of worker models.
        configuration = {
            key: vars(self).pop(key)
            for key in (
                "chunk",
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
            Shared data containing optional selection masks and state ranks.

        Raises
        ------
        ValueError
            If reduction, format, normalization or state selection is invalid,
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
        """Load state ordering and optional selection as model data.

        Parameters
        ----------
        algo
            Algorithm supplying input state labels.
        loaded_data
            Shared data extended with integer ``(FC.STATE,)`` ranks and an
            optional boolean selection mask. Grid coordinates are not loaded.
        force
            Overwrite previously loaded model data.
        verbosity
            Initialization verbosity.
        """
        super().load_data(algo, loaded_data, force, verbosity)
        self._load_state_selection(algo, loaded_data)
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
            Shared point payload under the aggregation-specific public key.
            Only slice ordering, selections and farm overlays use private
            metadata. Means retain sufficient statistics unless a partial
            selection requires shared state histories.
        """
        # Point fields are collected under the same aggregation key as siblings.
        if tdata is None and chunk_results is None:
            prepared = self._prepare_farm_point_data(algo, mdata, fdata, (self,))
            if prepared is not None:
                return prepared
        key = (mdata.chunki_states, mdata.chunki_points)
        results = Output.calculate(
            self, algo, mdata, fdata, tdata, model_results, chunk_results
        )
        if not any(c is None or c == key or c == key[0] for c in self.chunks):
            return results
        targets = self._get_point_data(algo, mdata, fdata, tdata)
        payload = PointResultsOutput._collect_chunk(
            self,
            mdata,
            targets,
            {},
            results.get(self._results_key),
            reduce_states=self._selection is None,
            variables=list(self._required_variables()),
        )

        # Only ordering, selections and farm overlays are private to the slice.
        points = np.broadcast_to(
            targets[FC.TARGETS],
            (mdata.n_states, targets.n_targets, targets.n_tpoints, 3),
        )
        if self.reduction == "mean" and not np.allclose(
            points, points[:1], rtol=0, atol=1e-10
        ):
            raise ValueError(f"{self.name}: Slice targets must be static across states")
        if np.array_equal(points, np.broadcast_to(points[:1], points.shape)):
            points = points[:1]
        payload.setdefault("points", points)
        metadata = dict(
            states=mdata[FC.STATE],
            order=mdata[self._order_key],
            farm=self._collect_farm_data(fdata),
            selection=None if self._selection is None else mdata[self._selection],
        )
        payload[self.var("slice_metadata")] = metadata
        if (
            self.reduction == "mean"
            and not self._normalize_states
            and "values" not in payload
        ):
            # Keep arithmetic direction sums alongside the circular point statistics.
            weighted = payload.setdefault("arithmetic_values", {})
            weights = targets[FV.WEIGHT]
            for variable in self.fields:
                if variable in payload["data_vars"] or variable in weighted:
                    continue
                weighted[variable] = np.sum(
                    np.where(weights == 0, 0, targets[variable]) * weights,
                    axis=0,
                    keepdims=True,
                )
        results[self._results_key] = payload
        return results

    def _reduce_mean_chunk(
        self,
        payload: dict[str, Any],
        ranks: np.ndarray,
    ) -> None:
        """Reduce retained histories after applying this slice's state selection.

        Parameters
        ----------
        payload
            Mutable chunk payload. Fields become ``(1, point)`` weighted sums;
            coordinates and overlays retain only one state row. Raw weights
            and unused state labels are removed without renormalizing weights.
        ranks
            Original input-state positions, used to select the first overlay
            and preserve requested state-label ordering.

        Raises
        ------
        ValueError
            If target coordinates change across states.
        """
        points = payload["points"]
        if not np.allclose(points, points[:1], rtol=0, atol=1e-10):
            raise ValueError(f"{self.name}: Slice targets must be static across states")
        if self._normalize_states:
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
            payload["values"] = {
                variable: np.sum(
                    np.where(weights == 0, 0, payload["values"][variable]) * weights,
                    axis=0,
                    keepdims=True,
                )
                for variable in self.fields
            }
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
            Shared point chunks, retained for siblings, and private formatting
            options consumed by this output.
        """
        # Assemble numerical slices in their configured state order.
        chunks = {
            key: self._slice_chunk(chunk)
            for key, chunk in collected_results.get(self._results_key, {}).items()
            if self.var("slice_metadata") in chunk
        }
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
        if self._normalize_states:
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
        if self._normalize_states:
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

    def _grid_data(
        self, payload: dict[str, Any], positions: Sequence[float] | None = None
    ) -> tuple[tuple[Any, Any, Any, np.ndarray], np.ndarray]:
        """Recover rectangular grid coordinates and point order from supplied targets.

        Parameters
        ----------
        payload
            Selected points with shape ``(state, point, 3)``.
        positions
            Configured normal coordinates for parallel planes in metres, or
            ``None`` to infer the normal coordinate of a single plane.

        Returns
        -------
        grid
            Projected x, y and z coordinates in metres and the first state row
            in original target order. The normal coordinate is scalar for a
            single plane and an ascending vector for parallel planes.
        order
            Point indices sorted by normal axis, then the two in-plane axes.

        Raises
        ------
        ValueError
            If targets move, do not form a common rectangular grid, or do not
            match the configured plane positions.
        """
        points = payload["points"]
        if not np.allclose(points, points[:1], rtol=0, atol=1e-10):
            raise ValueError(f"{self.name}: Slice targets must be static across states")
        points = points[0]
        projected = grids.project_points(
            points, self.plane, self._grid_options.get("x_direction", 270)
        )
        a, b = ("xyz".index(axis) for axis in self.plane)
        c = 3 - a - b
        error = (
            f"{self.name}: Targets do not form a common rectangular {self.plane} grid"
        )
        if not len(points) or not np.all(np.isfinite(projected)):
            raise ValueError(error)
        # A horizontal projection can differ by a few ulps of the world coordinates.
        tolerance = max(
            1.0e-10, 4 * np.finfo(float).eps * np.max(np.abs(points[:, :2]), initial=0)
        )
        axes, ranks = [], []
        for i, coordinates in enumerate(projected.T):
            if self.plane == "xy" or i == 2:
                axis, rank = np.unique(np.round(coordinates, 10), return_inverse=True)
            else:
                indices = np.argsort(coordinates)
                ordered = coordinates[indices]
                starts = np.r_[True, np.diff(ordered) > tolerance]
                groups = np.cumsum(starts) - 1
                axis = ordered[starts]
                if not np.all(ordered - axis[groups] <= tolerance):
                    raise ValueError(error)
                axis = np.round(axis, 10)
                rank = np.empty_like(indices)
                rank[indices] = groups
            axes.append(axis)
            ranks.append(rank)

        shape = (len(axes[c]), len(axes[a]), len(axes[b]))
        if np.prod(shape) != len(points):
            raise ValueError(error)
        cells = np.ravel_multi_index((ranks[c], ranks[a], ranks[b]), shape)
        order = np.argsort(cells)
        if np.any(np.diff(cells[order]) == 0):
            raise ValueError(error)
        if positions is None:
            if shape[0] != 1:
                raise ValueError(error)
            normal = axes[c][0]
        else:
            expected = np.sort(positions)
            matches = (
                np.array_equal(axes[c], np.round(expected, 10))
                if self.plane == "xy"
                else shape[0] == len(expected)
                and np.allclose(axes[c], expected, rtol=0, atol=tolerance)
            )
            if not matches:
                raise ValueError(
                    f"{self.name}: Target planes do not match configured {'xyz'[c]} positions"
                )
            normal = expected
        axes[c] = normal
        return (axes[0], axes[1], axes[2], points), order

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
        grid, order = self._grid_data(payload)
        result = self._format_data(payload, collected_results, grid[:3], order)
        if self.to_file is not None:
            self._write_data(
                result, algo.verbosity, collected_results[self.var("write_pars")]
            )
        returned = [result]
        if self.ret_states:
            returned.append(payload["states"])
        if self.ret_grid:
            returned.append(grid)
        return returned[0] if len(returned) == 1 else tuple(returned)

    def _format_data(
        self,
        payload: dict[str, Any],
        collected_results: Dict[str, Any],
        coordinates: tuple[Any, ...],
        order: np.ndarray,
    ) -> Any:
        """Format fields without writing intermediate plane datasets.

        Parameters
        ----------
        payload
            Combined point fields, static coordinates and selected state labels.
        collected_results
            Run-local results containing private formatting options.
        coordinates
            Projected x, y and z coordinates for this plane, in metres.
        order
            Indices putting the selected plane's points in rectangular order.

        Returns
        -------
        data
            NumPy, pandas or xarray representation with normalized plane
            coordinates. State means omit the state axis; state-resolved data
            retains it. Source coordinates and field arrays are not mutated.
        """
        # Select the actual point order and normalize independent coordinate copies.
        positions = dict(zip("xyz", coordinates))
        a_name, b_name = self.plane[0], self.plane[1]
        c_name = next(c for c in "xyz" if c not in self.plane)
        normalize = collected_results[self.var("normalize")]
        label_map = collected_results[self.var("label_map")]
        a = positions[a_name] / normalize.get(a_name, 1)
        b = positions[b_name] / normalize.get(b_name, 1)
        c = positions[c_name] / normalize.get(c_name, 1)
        data = self._field_data(payload, collected_results, order)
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
        self,
        payload: dict[str, Any],
        collected_results: Dict[str, Any],
        order: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Order supplied targets and apply configured field transforms.

        Parameters
        ----------
        payload
            Combined point fields and coordinates in supplied target order.
        collected_results
            Run-local results containing private field scaling and clipping options.
        order
            Indices putting the selected points in rectangular plane order.

        Returns
        -------
        values
            Selected ``(state, point)`` arrays in rectangular plane order, with
            configured field transforms applied to independent arrays.
        """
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
            self._selection_key = self.var("slice_selection")

            # Build scientific dependencies only during initialization.
            self._point_models, self._point_parameters = algo._collect_point_models(
                ambient=self._calc_points_ambient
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

    def _load_state_selection(self, algo: Algorithm, loaded_data: LoadedData) -> None:
        """Store a partial state selection as a state-aligned boolean mask."""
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

    def get_calc_points(self, algo: Algorithm) -> np.ndarray:
        """Build the static flow grid for a run without supplied targets.

        Parameters
        ----------
        algo
            Initialized algorithm supplying turbine positions and hub heights.

        Returns
        -------
        points
            Read-only grid coordinates with shape ``(n_points, 3)``.

        Raises
        ------
        ValueError
            If the output is uninitialized or running, or farm geometry is missing.
        """
        if not self.initialized or self.running:
            raise ValueError(
                f"{self.name}: Calculation points require an initialized, "
                "non-running output"
            )
        from ._point_calculation import farm_bounds

        bounds = farm_bounds(algo, self.name)
        grid_pars = dict(self._grid_options)
        if grid_pars.get("n_img_points") is None:
            grid_pars.setdefault("resolution", 100.0)
        points = getattr(grids, f"get_grid_{self.plane}")(bounds, **grid_pars)[-1]
        points.setflags(write=False)
        return points

    def _slice_chunk(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Borrow shared point fields in the shape required by slice formatters."""
        # Apply slice-specific state selection only to a private view of the payload.
        metadata = chunk[self.var("slice_metadata")]
        selection = metadata["selection"]
        if selection is not None and not np.any(selection):
            return None
        points = chunk["points"].reshape(chunk["points"].shape[0], -1, 3)
        payload = {
            **{key: metadata[key] for key in ("states", "farm", "order")},
            "points": points,
        }
        if "values" in chunk:
            n_states = len(chunk["states"])
            payload["values"] = {}
            for variable in self._required_variables():
                array = chunk["values"][variable]
                dims = chunk["dims"][variable]
                shape = tuple(
                    array.shape[dims.index(d)] if d in dims else 1
                    for d in (FC.STATE, FC.TARGET, FC.TPOINT)
                )
                payload["values"][variable] = np.broadcast_to(
                    array.reshape(shape),
                    (n_states, len(chunk["targets"]), len(chunk["tpoints"])),
                ).reshape(n_states, -1)
            if selection is not None and not np.all(selection):
                payload = self._select_chunk_states(payload, selection)
                payload["order"] = metadata["order"][selection]
            if self.reduction == "mean":
                self._reduce_mean_chunk(payload, payload["order"])
            return payload

        # Reduced chunks already contain the collector's sufficient statistics.
        ranks = metadata["order"]
        first = int(np.argmin(ranks))
        payload.update(
            states=metadata["states"] if self.ret_states else np.array(["mean"]),
            points=points[:1],
            farm={v: d[first : first + 1] for v, d in metadata["farm"].items()},
            order=ranks if self.ret_states else np.empty(0, dtype=int),
            first_rank=int(ranks[first]),
            values={},
        )
        if self._normalize_states:
            statistics = self._select_statistic_fields(
                {
                    "coords": chunk["coords"],
                    "data_vars": chunk["data_vars"],
                    "attrs": chunk["attrs"],
                }
            )
            payload["statistics"] = dict(
                coords={FC.POINT: np.arange(points.shape[1])},
                data_vars={
                    v: ((FC.POINT,), d.reshape(-1))
                    for v, (_, d) in statistics["data_vars"].items()
                    if v not in (FV.X, FV.Y, FV.H)
                },
                attrs=statistics["attrs"],
            )
        else:
            payload["values"] = {
                v: chunk["data_vars"][v][1].reshape(1, -1)
                if v in chunk["data_vars"]
                else chunk["arithmetic_values"][v].reshape(1, -1)
                for v in self.fields
            }
        return payload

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
