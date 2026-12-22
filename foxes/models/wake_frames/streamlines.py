from __future__ import annotations

import numpy as np
from scipy.interpolate import interpn
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree
from typing import TYPE_CHECKING, Any, cast

from foxes.core import WakeFrame
from foxes.core import TData
from foxes.utils import wd2uv
from foxes.config import config

import foxes.variables as FV
import foxes.constants as FC

from ._dependency_graph import in_sweep_order, repair_order, sweep_targets

if TYPE_CHECKING:
    from collections.abc import Callable

    from foxes.core.wake_frame import _WakeTargetBounds, _WakeTargetHits
    from numpy.typing import ArrayLike

    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData


_ORDER_TARGET_BLOCK = 256
_Envelope = tuple[np.ndarray | None, np.ndarray, np.ndarray]


class Streamlines2D(WakeFrame):
    """
    Streamline following wakes

    Notes
    -----
    Reference:
    "An investigation of spatial wind direction variability
    and its consideration in engineering models"
    Anna von Brandis et. al, 2023
    https://wes.copernicus.org/articles/8/589/2023/
    """

    def __init__(
        self,
        step: float,
        chunksize_steps: int = 100,
        cl_ipars: dict[str, Any] | None = None,
        intersection_error: bool = True,
        use_threshold_envelopes: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        step
            Positive, finite streamline step size in metres.
        chunksize_steps
            Maximum number of streamline segments projected per block.
        cl_ipars
            Interpolation parameters for centre line
            point interpolation
        intersection_error
            Whether to reject intersecting streamline segments.
        use_threshold_envelopes
            Allow finite, nondecreasing threshold envelopes (such as Gaussian
            contours) when ordering and screening farm wakes. Enabled by
            default. This can omit nonzero contributions outside the contour;
            point wakes are unchanged. Certified full-support envelopes are
            used in either mode. Set to ``False`` to disable threshold
            screening. Without certified full support, the farm calculation
            requires the ``Iterative`` solver.
        kwargs
            Additional parameters for the base class
        """
        super().__init__(**kwargs)
        if not np.isfinite(step) or step <= 0:
            raise ValueError(
                f"{self.name}: Streamline step must be positive and finite"
            )
        if not isinstance(chunksize_steps, (int, np.integer)) or chunksize_steps < 1:
            raise ValueError(f"{self.name}: chunksize_steps must be a positive integer")
        self.step = step
        self.chunksize_steps = chunksize_steps
        self.cl_ipars = {} if cl_ipars is None else cl_ipars
        self.intersection_error = intersection_error
        self.use_threshold_envelopes = use_threshold_envelopes

        self.WPOINTS = self.var("wpoints")

    def calc_order(self, algo: Algorithm, mdata: MData, fdata: FData) -> np.ndarray:
        """
        Order turbines by dependencies when wake support can be certified.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data

        Returns
        -------
        order
            Original turbine indices in evaluation order, shape
            ``(FC.STATE, FC.TURBINE)``.

        Raises
        ------
        ValueError
            If the graph contains a cycle, the hub geometry is invalid or
            controller-driven, or the configured wake support is not eligible for
            the solver.

        Notes
        -----
        For eligible configurations the sparse per-wake graphs are retained
        in worker-local model data for the farm sweep. Uncertified configurations
        with threshold envelopes disabled use a mean-direction order with the
        ``Iterative`` solver, which evaluates wakes in both turbine directions.

        """
        length = self._wake_length(algo)
        outputs = set(algo.farm_controller.output_farm_vars(algo))
        if algo.wake_models and outputs.intersection((FV.X, FV.Y, FV.H, FV.TXYH)):
            raise ValueError(
                f"{self.name}: Controller-driven hub motion during a farm "
                "calculation is unsupported. Supply hub positions before the solve."
            )
        envelopes = self._ordering_envelopes(algo, mdata, fdata, length)

        # Use the mean direction as a priority, not as the dependency geometry.
        order = self.calc_ambient_order(algo, mdata, fdata)
        key = self.var("ordered_hits")
        if envelopes is None:
            mdata.extra_data[key] = {}
            return order

        # Repair the order using the union, but keep hits separate for each wake.
        hits = self._hits(algo, mdata, fdata, envelopes, length)
        states = (
            mdata[FC.STATE]
            if FC.STATE in mdata
            else (fdata.states_i0(counter=True) or 0) + np.arange(len(order))
        )
        rank = repair_order(hits, order, states, self.name)
        mdata.extra_data[key] = {
            name: in_sweep_order(graph, rank) for name, graph in hits.items()
        }
        return order

    def calc_ambient_order(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> np.ndarray:
        """Return the mean-direction projection order without wake tests.

        A waked solve uses this projection as its initial ordering priority
        and enforces wake dependencies separately.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The chunk's model data.
        fdata
            Hub positions and ambient directions in farm order.

        Returns
        -------
        order
            Original turbine indices in evaluation order on ``(state, turbine)``.

        Raises
        ------
        ValueError
            If hub coordinates or directions are nonfinite.
        """
        hubs = fdata[FV.TXYH]
        wind = wd2uv(fdata[FV.WD])
        if not np.isfinite(hubs).all() or not np.isfinite(wind).all():
            raise ValueError(
                f"{self.name}: Turbine ordering requires finite hub coordinates and directions"
            )
        distance = np.einsum("std,sd->st", hubs[..., :2], wind.mean(axis=1))
        return np.lexsort((hubs[..., 2], hubs[..., 1], hubs[..., 0], distance)).astype(
            config.dtype_int, copy=False
        )

    def _wake_length(self, algo: Algorithm) -> float:
        """Return the finite axial limit in metres."""
        length = algo.max_wake_length_km * 1e3
        if not np.isfinite(length) or length < 0:
            raise ValueError(f"{self.name}: Wake length must be finite and nonnegative")
        return length

    def _unsupported_envelope(self, mdata: MData, reason: str) -> None:
        """Require a solver that can evaluate uncertified wakes in both directions."""
        if self.use_threshold_envelopes:
            raise ValueError(
                f"{self.name}: Threshold-envelope mode requires {reason}. "
                "Use Iterative with use_threshold_envelopes=False to evaluate "
                "uncertified wakes without clipping."
            )
        if not mdata.extra_data.get(FC.ITERATIVE_FARM_PASS, False):
            raise ValueError(
                f"{self.name}: One-pass streamline ordering requires {reason}. "
                "Use the Iterative solver for this unclipped configuration."
            )

    def _ordering_envelopes(
        self, algo: Algorithm, mdata: MData, fdata: FData, length: float
    ) -> dict[str, _Envelope] | None:
        """Validate geometry and collect endpoint bounds for spatial screening."""
        if not algo.wake_models:
            return {}
        deflection = algo.wake_deflection
        if deflection is None or not deflection.preserves_wake_support:
            self._unsupported_envelope(mdata, "support-preserving wake deflection")
            return None
        outputs = algo.farm_controller.output_farm_vars(algo)
        if FV.D in outputs:
            self._unsupported_envelope(mdata, "fixed rotor diameters")
            return None

        # With threshold contours disabled, require certified full support.
        bounds = {}
        for name, model in algo.wake_models.items():
            linear = model.has_linear_support_envelope
            if not model.affects_downwind or not (
                linear
                or (self.use_threshold_envelopes and model.envelope_is_nondecreasing)
            ):
                self._unsupported_envelope(
                    mdata, f"a certified downstream envelope for '{name}'"
                )
                return None
            if not algo.ground_models[name].preserves_wake_support:
                self._unsupported_envelope(
                    mdata, f"support-preserving ground for '{name}'"
                )
                return None
            if model.envelope_requires_zero_yawm and (
                FV.YAWM in outputs or getattr(model, FV.YAWM, None) != 0
            ):
                self._unsupported_envelope(mdata, f"zero yaw misalignment for '{name}'")
                return None
            extent = algo.partial_wakes[name].hub_wake_extent(algo, fdata)
            if extent is None:
                self._unsupported_envelope(
                    mdata, f"hub-based wake sampling for '{name}'"
                )
                return None
            extent = np.broadcast_to(extent, fdata[FV.D].shape)
            if not np.all(np.isfinite(extent) & (extent >= 0)):
                raise ValueError(f"{self.name}: Invalid hub wake extent for '{name}'")
            radius = self._bind_envelope(algo, mdata, fdata, name)
            end = radius(length)
            if not np.isfinite(end).all():
                self._unsupported_envelope(mdata, f"a finite wake radius for '{name}'")
                return None
            bounds[name] = (radius(0.0) if linear else None, end, extent)
        return bounds

    @staticmethod
    def _bind_envelope(
        algo: Algorithm, mdata: MData, fdata: FData, name: str
    ) -> Callable[[ArrayLike], np.ndarray]:
        """Bind the model's bound without substituting ambient for waked inputs."""
        return algo.wake_models[name].get_envelope(
            algo, mdata, fdata, ti_max=np.inf, k_max=np.inf, amb_ti_min=0.0
        )

    def _hits(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        envelopes: dict[str, _Envelope],
        length: float,
    ) -> dict[str, csr_matrix]:
        """Build farm-indexed sparse hits without dense state or pair products."""
        hubs = fdata[FV.TXYH]
        n_states, n_turbines = hubs.shape[:2]
        if not envelopes or not n_states or n_turbines < 2 or length == 0:
            shape = (n_states * n_turbines, n_turbines)
            return {name: csr_matrix(shape, dtype=bool) for name in envelopes}

        # Keep candidate searches state-local and reuse the tree for fixed layouts.
        paths = self._get_streamlines(algo, mdata, fdata)
        tree = cKDTree(hubs[0]) if np.all(hubs == hubs[:1]) else None
        hits: dict[str, list[csr_matrix]] = {name: [] for name in envelopes}
        for si, path in enumerate(paths):
            per_wake = self._state_hits(
                algo, mdata, fdata, si, path, envelopes, length, tree
            )
            for name, graph in per_wake.items():
                hits[name].append(graph)
        return {name: vstack(graphs, format="csr") for name, graphs in hits.items()}

    def _spatial_queries(
        self,
        hubs: np.ndarray,
        paths: np.ndarray,
        envelopes: dict[str, _Envelope],
        state: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Bound each source's possible hits by a sphere around its whole path."""
        # A sphere around the path box covers the full path plus the widest wake.
        lo = np.where(np.isfinite(paths), paths, np.inf).min(axis=1)
        hi = np.where(np.isfinite(paths), paths, -np.inf).max(axis=1)
        centres = hubs.copy()
        centres[:, :2] = lo + 0.5 * (hi - lo)
        width = np.maximum.reduce(
            [end[state] + extent[state].max() for _, end, extent in envelopes.values()]
        )
        reach = np.linalg.norm(0.5 * (hi - lo), axis=1) + width
        tolerance = (
            16
            * np.finfo(config.dtype_double).eps
            * max(1.0, np.abs(hubs).max(), np.abs(centres).max(), reach.max())
        )
        return centres, reach + tolerance, width, tolerance

    def _path_candidates(
        self,
        tree: cKDTree,
        path: np.ndarray,
        height: float,
        width: float,
    ) -> np.ndarray:
        """Find the union of hubs in wake-width-scale blocks along one path."""
        n_segments = len(path) - 1
        block_size = max(1, int(min(n_segments, width / self.step)))
        starts = np.arange(0, n_segments, block_size)

        # Bound each block by all its segment endpoints, including those on bends.
        lo = np.minimum.reduceat(np.minimum(path[:-1], path[1:]), starts, axis=0)
        hi = np.maximum.reduceat(np.maximum(path[:-1], path[1:]), starts, axis=0)
        half = 0.5 * (hi - lo)
        centres = np.column_stack((lo + half, np.full(len(starts), height)))
        reach = np.linalg.norm(half, axis=1) + width

        # Bound the joint query even when many blocks include the same hubs.
        batch = max(1, _ORDER_TARGET_BLOCK**2 // tree.n)
        candidates = np.empty(0, dtype=np.intp)
        for start in range(0, len(starts), batch):
            s = slice(start, start + batch)
            rows = tree.query_ball_point(centres[s], reach[s], return_sorted=False)
            found = np.concatenate(rows).astype(np.intp, copy=False)
            candidates = np.union1d(candidates, found)
        return candidates

    def _state_hits(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        state: int,
        paths: np.ndarray,
        envelopes: dict[str, _Envelope],
        length: float,
        tree: cKDTree | None,
    ) -> dict[str, csr_matrix]:
        """Collect sparse per-wake edges from one state and one source at a time."""
        hubs = fdata[FV.TXYH][state]
        if tree is None:
            tree = cKDTree(hubs)
        centres, reach, width, tolerance = self._spatial_queries(
            hubs, paths, envelopes, state
        )
        rows: dict[str, list[np.ndarray]] = {name: [] for name in envelopes}
        cols: dict[str, list[np.ndarray]] = {name: [] for name in envelopes}
        # Every sphere includes its own hub. Skip isolated sources in one query.
        counts = tree.query_ball_point(centres, reach, return_length=True)
        for source in np.flatnonzero(counts > 1):
            candidates = self._path_candidates(
                tree,
                paths[source],
                hubs[source, 2],
                width[source] + tolerance,
            )
            candidates = candidates[candidates != source]
            if not candidates.size:
                continue
            contours = self._source_contours(
                algo, mdata, fdata, envelopes, state, source
            )
            for start in range(0, len(candidates), _ORDER_TARGET_BLOCK):
                targets = candidates[start : start + _ORDER_TARGET_BLOCK]
                xy = self._project(
                    hubs[None, targets],
                    paths[None, source, None],
                    downstream_extension=False,
                    wake_length=length,
                )
                x, y = xy[0, 0].T
                radial = np.hypot(y, hubs[targets, 2] - hubs[source, 2])
                for name, (initial, end, extent) in envelopes.items():
                    eligible = (x > algo.wake_models[name].envelope_x_min) & (
                        x <= length
                    )
                    if not eligible.any():
                        continue
                    selected = targets[eligible]
                    station = x[eligible]
                    if initial is None:
                        radius = contours[name](station[None, None])[0, 0]
                    else:
                        r0 = initial[state, source]
                        radius = r0 + (station / length) * (end[state, source] - r0)
                    edge = radius + extent[state, selected]
                    selected = selected[radial[eligible] <= edge + tolerance]
                    if selected.size:
                        rows[name].append(np.full_like(selected, source))
                        cols[name].append(selected)

        # Compress edges before visiting the next state.
        shape = (len(hubs), len(hubs))
        return {
            name: csr_matrix(
                (
                    np.ones(sum(map(len, cols[name])), dtype=bool),
                    (np.concatenate(rows[name]), np.concatenate(cols[name])),
                ),
                shape=shape,
            )
            if cols[name]
            else csr_matrix(shape, dtype=bool)
            for name in envelopes
        }

    def _source_contours(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        envelopes: dict[str, _Envelope],
        state: int,
        source: int,
    ) -> dict[str, Callable[[ArrayLike], np.ndarray]]:
        """Bind non-affine queries without allocating entries for other sources."""
        names = [name for name, (initial, _, _) in envelopes.items() if initial is None]
        if not names:
            return {}

        # Affine bounds use endpoints; only contours require source data views.
        dims = (FC.STATE, FC.TURBINE)
        selection = (slice(state, state + 1), slice(source, source + 1))
        local_mdata = cast("MData", mdata.get_slice(dims, selection))
        local_mdata.extra_data.update(mdata.extra_data)
        local_fdata = cast("FData", fdata.get_slice(dims, selection))
        return {
            name: self._bind_envelope(algo, local_mdata, local_fdata, name)
            for name in names
        }

    def get_farm_wake_targets(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, tuple[_WakeTargetBounds, _WakeTargetHits]]:
        """Return disjoint target runs and hit masks for this worker's farm chunk.

        If an iterative pass starts without ordering metadata, rebuild the
        graphs from its already ordered farm data. Uncertified wakes in the
        ``Iterative`` solver do not supply masks. See
        `WakeFrame.get_farm_wake_targets` for dimensions.
        """
        n_states, n_turbines = fdata[FV.TXYH].shape[:2]
        hits = mdata.extra_data.get(self.var("ordered_hits"))
        if hits is None:
            length = self._wake_length(algo)
            envelopes = self._ordering_envelopes(algo, mdata, fdata, length)
            if envelopes is None:
                return {}
            rank = np.broadcast_to(np.arange(n_turbines), (n_states, n_turbines))
            hits = {
                name: in_sweep_order(graph, rank)
                for name, graph in self._hits(
                    algo, mdata, fdata, envelopes, length
                ).items()
            }
        return sweep_targets(hits, n_states, disjoint=True)

    def _get_streamlines(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int | None = None,
    ) -> np.ndarray:
        """Return task-local paths in farm data order, or just the named source."""
        centres = fdata[FV.TXYH]
        states = np.arange(len(centres))[:, None]
        cached = mdata.extra_data.get(self.WPOINTS)
        key = self.var("source_order")
        mapping = mdata.extra_data.get(key)

        # Reindex once when the sweep or an output changes the turbine order.
        if downwind_index is None or mapping is None or mapping[0] is not centres:
            order = np.lexsort((centres[..., 2], centres[..., 1], centres[..., 0]))
            hubs = centres[states, order]
            if cached is None or not np.array_equal(cached[0], hubs):
                wpoints = self._integrate_streamlines(algo, mdata, fdata, hubs, order)
                mdata.extra_data[self.WPOINTS] = (hubs, wpoints)
                mdata.extra_data.pop(key, None)
            else:
                wpoints = cached[1]
            source_order = np.argsort(order, axis=1)
            if downwind_index is not None:
                mdata.extra_data[key] = (centres, source_order)
        else:
            assert cached is not None
            wpoints, source_order = cached[1], mapping[1]

        if downwind_index is not None:
            source_order = source_order[:, downwind_index, None]
        return wpoints[states, source_order]

    def _integrate_streamlines(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        hubs: np.ndarray,
        order: np.ndarray,
    ) -> np.ndarray:
        """Integrate horizontal knots with only one height-bearing query buffer."""
        # A zero wake length still needs a first tangent for coordinate queries.
        length = self._wake_length(algo) or self.step
        n_segments = max(1, int(np.ceil(np.nextafter(length / self.step, -np.inf))))
        wpoints = np.empty(
            (*hubs.shape[:2], n_segments + 1, 2), dtype=config.dtype_double
        )
        wpoints[:, :, 0] = hubs[..., :2]
        query = hubs.astype(config.dtype_double, copy=True)
        rounding_error = np.zeros_like(wpoints[:, :, 0])
        for i_step in range(1, n_segments + 1):
            tdata = TData.from_points(points=query, mdata=mdata)
            directions = algo.states.calculate(algo, mdata, fdata, tdata)[FV.WD][..., 0]
            invalid = ~np.isfinite(directions)
            if invalid.any():
                state, source = np.argwhere(invalid)[0]
                label = mdata[FC.STATE][state] if FC.STATE in mdata else state
                raise ValueError(
                    f"{self.name}: Nonfinite wind direction at state {label!r}, "
                    f"turbine column {order[state, source]}, step {i_step - 1}"
                )
            # Compensate repeated additions and shorten the final step to the cutoff.
            ds = self.step if i_step < n_segments else length - (i_step - 1) * self.step
            previous = wpoints[:, :, i_step - 1]
            displacement = wd2uv(directions) * ds - rounding_error
            query[..., :2] = previous + displacement
            rounding_error = (query[..., :2] - previous) - displacement
            wpoints[:, :, i_step] = query[..., :2]

        if self.intersection_error:
            self._check_intersections(wpoints, mdata, order)
        return wpoints

    def _check_intersections(
        self, wpoints: np.ndarray, mdata: MData, order: np.ndarray
    ) -> None:
        """Skip monotone paths before looking for actual segment intersections."""
        n_steps = wpoints.shape[2]
        paths = wpoints.reshape(-1, n_steps, 2)
        for start in range(0, len(paths), _ORDER_TARGET_BLOCK):
            block = paths[start : start + _ORDER_TARGET_BLOCK]
            vec = np.diff(block, axis=1)
            monotone = ((vec > 0).all(axis=1) | (vec < 0).all(axis=1)).any(axis=1)
            for index in np.flatnonzero(~monotone):
                pair = self._intersecting_segments(block[index], vec[index])
                if pair is not None:
                    state, source = divmod(start + index, order.shape[1])
                    label = mdata[FC.STATE][state] if FC.STATE in mdata else state
                    raise RuntimeError(
                        f"{self.name}: Streamline self-intersection at state "
                        f"{label!r}, turbine column {order[state, source]}, "
                        f"segments {pair[0]} and {pair[1]}"
                    )

    def _intersecting_segments(
        self, path: np.ndarray, vec: np.ndarray
    ) -> tuple[int, int] | None:
        """Test segment pairs whose midpoint distance allows an intersection."""
        tol = 16 * np.finfo(path.dtype).eps * max(self.step, np.abs(path).max())
        radius = np.linalg.norm(vec, axis=-1).max() + tol
        midpoints = path[:-1] + 0.5 * vec
        tree = cKDTree(midpoints)
        normals = np.stack((-vec[:, 1], vec[:, 0]), axis=-1)
        lo = np.minimum(path[:-1], path[1:])
        hi = np.maximum(path[:-1], path[1:])
        for start in range(0, len(vec), _ORDER_TARGET_BLOCK):
            stop = min(start + _ORDER_TARGET_BLOCK, len(vec))
            neighbors = tree.query_ball_point(midpoints[start:stop], radius)
            i = np.repeat(np.arange(start, stop), list(map(len, neighbors)))
            j = np.concatenate(neighbors).astype(np.intp, copy=False)

            # A disjoint box cannot intersect, even for collinear segments.
            keep = (i < j) & (
                np.maximum(lo[i], lo[j]) <= np.minimum(hi[i], hi[j]) + tol
            ).all(axis=1)
            i, j = i[keep], j[keep]
            ab = np.einsum(
                "ij,ikj->ik",
                normals[i],
                np.stack((path[j], path[j + 1]), axis=1) - path[i, None],
            )
            ba = np.einsum(
                "ij,ikj->ik",
                normals[j],
                np.stack((path[i], path[i + 1]), axis=1) - path[j, None],
            )
            threshold = tol * radius
            hit = (ab.min(axis=1) <= threshold) & (ab.max(axis=1) >= -threshold)
            hit &= (ba.min(axis=1) <= threshold) & (ba.max(axis=1) >= -threshold)

            # Neighbors always touch at a knot; only overlap beyond it is an error.
            reverse = np.einsum("ij,ij->i", vec[i], vec[j]) < 0
            hit &= (j > i + 1) | (reverse & (np.abs(ab[:, 1]) <= threshold))
            if hit.any():
                k = np.argmax(hit)
                return int(i[k]), int(j[k])
        return None

    def get_wake_coos(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int | None = None,
    ) -> np.ndarray:
        """
        Calculate wake coordinates of rotor points.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        tdata
            The target point data
        downwind_index
            The index of the wake causing turbine
            in the downwind order, or all if None

        Returns
        -------
        wake_coos
            Axial, signed crosswind and vertical coordinates in metres,
            on ``(FC.STATE, FC.TARGET, FC.TPOINT, 3)``. For all sources, the
            second axis groups the target columns by source turbine.

        Raises
        ------
        KeyError
            If no maximum wake length is configured.
        ValueError
            If the wake length is not finite and nonnegative or a sampled
            segment has zero length.

        Notes
        -----
        Project onto the closest point of the piecewise-linear path in the
        horizontal plane, breaking ties in favour of earlier segments.
        The first segment extends upstream so induction is not limited by
        the integration step. Only the all-source projection extends the final
        segment downstream. A single-source projection returns NaN if the
        physical endpoint is closest and the target lies beyond it.
        Single-source coordinates pass through the configured wake deflection.
        Farm targets excluded by the ordered envelope mask get a negative
        axial coordinate; point calculations do not supply this mask.

        """
        # prepare:
        n_states, n_targets, n_tpoints = tdata[FC.TARGETS].shape[:3]
        n_points = n_targets * n_tpoints
        points = tdata[FC.TARGETS].reshape(n_states, n_points, 3)
        n_trbns = 1 if downwind_index is not None else algo.n_turbines

        states_ovars = algo.states.output_point_vars(algo)
        assert FV.WD in states_ovars and FV.WS in states_ovars, (
            f"Wake frame '{self.name}': Require '{FV.WD}' and '{FV.WS}' in states output, found {states_ovars}"
        )

        # Reuse trajectories only within this worker task.
        wpoints = self._get_streamlines(algo, mdata, fdata, downwind_index)

        # compute coordinates:
        coos = np.full(
            (n_states, n_trbns, n_points, 3), np.nan, dtype=config.dtype_double
        )
        heights = (
            fdata[FV.TXYH]
            if downwind_index is None
            else fdata[FV.TXYH][:, downwind_index, None]
        )
        hits = tdata.get(FC.FARM_WAKE_HITS) if downwind_index is not None else None
        wake_length = self._wake_length(algo)
        if hits is None or hits.all():
            self._project(
                points,
                wpoints,
                downstream_extension=downwind_index is None,
                wake_length=wake_length,
                out=coos[..., :2],
            )
        else:
            # Preserve the sweep slice layout while projecting only its actual hits.
            active = hits.reshape(n_states, n_points)
            for state in np.flatnonzero(active.any(axis=1)):
                selected = active[state]
                projected = self._project(
                    points[state : state + 1, selected],
                    wpoints[state : state + 1],
                    downstream_extension=False,
                    wake_length=wake_length,
                )
                coos[state, 0, selected, :2] = projected[0, 0]
        coos[:, :, :, 2] = points[:, None, :, 2] - heights[:, :, None, 2]

        if downwind_index is None:
            return coos.reshape(n_states, algo.n_turbines * n_targets, n_tpoints, 3)

        coos = coos[:, 0, :, :].reshape(n_states, n_targets, n_tpoints, 3)
        wdfl = algo.wake_deflection
        assert wdfl is not None, "Wake deflection model not initialized"
        coos = wdfl.calc_deflection(algo, mdata, fdata, tdata, downwind_index, coos)
        if hits is not None:
            np.copyto(coos[..., 0], -1, where=~hits)
        return coos

    def _project(
        self,
        points: np.ndarray,
        wpoints: np.ndarray,
        *,
        downstream_extension: bool,
        wake_length: float | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return axial and signed radial coordinates, optionally in a NaN-filled view."""
        n_segments = wpoints.shape[2] - 1
        path_length = wake_length or n_segments * self.step
        last_step = path_length - (n_segments - 1) * self.step
        tolerance = (
            16
            * np.finfo(wpoints.dtype).eps
            * np.maximum(path_length, np.abs(wpoints).max(axis=(2, 3)))[..., None]
        )
        coos = (
            np.full(
                (*wpoints.shape[:2], points.shape[1], 2),
                np.nan,
                dtype=config.dtype_double,
            )
            if out is None
            else out
        )
        best_dist2 = np.full(coos.shape[:-1], np.inf, dtype=coos.dtype)
        for start in range(0, n_segments, self.chunksize_steps):
            # Each block owns complete segments, including its ending knot.
            stop = min(start + self.chunksize_steps, n_segments)
            knots = wpoints[:, :, start : stop + 1]
            vec = np.diff(knots, axis=2)
            length = np.linalg.norm(vec, axis=-1)[:, :, None, :]
            if np.any(length == 0):
                raise ValueError(
                    f"{self.name}: Streamline contains a zero-length segment"
                )
            nx, ny = np.moveaxis(vec[:, :, None, :, :] / length[..., None], -1, 0)
            dx = points[:, None, :, None, 0] - knots[:, :, None, :-1, 0]
            dy = points[:, None, :, None, 1] - knots[:, :, None, :-1, 1]
            along = dx * nx + dy * ny
            cross = dy * nx - dx * ny
            del dx, dy

            # Compare finite segments, except for the explicitly supported rays.
            offset = np.clip(along, 0.0, length)
            if start == 0:
                np.minimum(along[..., 0], length[..., 0], out=offset[..., 0])
            beyond = None
            if stop == n_segments:
                if downstream_extension:
                    np.copyto(
                        offset[..., -1],
                        along[..., -1],
                        where=along[..., -1] > length[..., -1],
                    )
                else:
                    beyond = along[..., -1] > length[..., -1] + tolerance
            along -= offset
            np.square(along, out=along)
            along += cross**2
            np.copyto(along, np.inf, where=~np.isfinite(along))

            # Argmin picks the first tie; a later block only replaces a closer hit.
            nearest = along.argmin(axis=-1, keepdims=True)
            dist2 = np.take_along_axis(along, nearest, axis=-1)[..., 0]
            closer = dist2 < best_dist2
            if np.any(closer):
                distance = np.take_along_axis(offset, nearest, axis=-1)[..., 0]
                segment = nearest[..., 0]
                scale = np.take_along_axis(length, nearest, axis=-1)[..., 0]
                station = start + segment
                ds = np.where(station == n_segments - 1, last_step, self.step)
                axial = station * self.step + (distance / scale) * ds
                side = np.take_along_axis(cross, nearest, axis=-1)[..., 0]
                lateral = np.copysign(np.sqrt(dist2), side)
                if beyond is not None:
                    outside = beyond & (station == n_segments - 1)
                    axial[outside] = np.nan
                    lateral[outside] = np.nan
                if wake_length is not None and wake_length > 0:
                    np.copyto(
                        axial,
                        np.copysign(wake_length, axial),
                        where=np.abs(np.abs(axial) - wake_length) <= tolerance,
                    )
                np.copyto(coos[..., 0], axial, where=closer)
                np.copyto(coos[..., 1], lateral, where=closer)
                np.copyto(best_dist2, dist2, where=closer)
            del along, cross, offset

        return coos

    def get_centreline_points(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Gets the points along the centreline for given
        values of x.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        downwind_index
            The index in the downwind order
        x
            The wake frame x coordinates, shape: (n_states, n_points)

        Returns
        -------
        points
            The centreline points, shape: (n_states, n_points, 3)

        Notes
        -----
        Negative axial distances follow the first-segment tangent upstream.
        Distances beyond the downstream end return the last sampled point.

        """
        # get streamline points:
        n_states, n_points = x.shape
        wpoints = self._get_streamlines(algo, mdata, fdata, downwind_index)[:, 0]
        n_steps = wpoints.shape[1]
        xs = self.step * np.arange(n_steps)
        xs[-1] = self._wake_length(algo) or self.step

        # interpolate to x of interest:
        qts: np.ndarray = np.zeros((n_states, n_points, 2), dtype=config.dtype_double)
        qts[:, :, 0] = np.arange(n_states)[:, None]
        qts[:, :, 1] = np.clip(x, 0.0, xs[-1])
        qts_flat = qts.reshape(n_states * n_points, 2)
        ipars = dict(bounds_error=False, fill_value=0.0)
        ipars.update(self.cl_ipars)
        results = interpn((np.arange(n_states), xs), wpoints, qts_flat, **ipars)

        # add hub heights to results:
        results = results.reshape(n_states, n_points, 2)
        upstream = x < 0
        if np.any(upstream):
            state, point = np.where(upstream)
            first = wpoints[state, 0]
            results[state, point] = first + (
                (x[state, point] / xs[1])[:, None] * (wpoints[state, 1] - first)
            )
        heights = np.repeat(
            fdata[FV.TXYH][:, downwind_index, None, 2], n_points, axis=1
        )
        results = np.concatenate((results, heights[:, :, None]), axis=-1)

        return results
