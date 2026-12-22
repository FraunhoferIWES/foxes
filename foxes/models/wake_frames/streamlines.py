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
            Whether to check for streamline
            self-intersections
        use_threshold_envelopes
            Allow finite, nondecreasing threshold envelopes (such as Gaussian
            contours) when ordering and screening farm wakes. Enabled by
            default. This can omit nonzero contributions outside the contour;
            point wakes are unchanged. Certified full-support envelopes are
            used in either mode. Set to ``False`` to disable threshold
            screening and allow projection ordering when full support cannot
            be certified.
        kwargs
            Additional parameters for the base class

        Raises
        ------
        ValueError
            If the step size or segment block size is invalid.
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
        self.STEP = self.var("step")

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
            If the graph contains a cycle, its geometry is invalid, or the
            threshold-envelope mode cannot certify the configured geometry.

        Notes
        -----
        For eligible configurations the sparse per-wake graphs are retained
        in worker-local model data for the farm sweep. Other configurations
        fall back to lexicographic projection ordering only when threshold
        envelopes are disabled. The fallback does not guarantee that all
        dependencies are met.

        """
        length = self._wake_length(algo)
        envelopes = self._ordering_envelopes(algo, mdata, fdata, length)
        key = self.var("ordered_hits")
        if envelopes is None:
            mdata.extra_data[key] = {}
            return self._projection_order(algo, mdata, fdata)

        # Use the mean direction as a priority, not as the dependency geometry.
        hubs = fdata[FV.TXYH]
        wind = wd2uv(fdata[FV.WD])
        if not np.isfinite(hubs).all() or not np.isfinite(wind).all():
            raise ValueError(
                f"{self.name}: Wake ordering requires finite hub coordinates and directions"
            )
        distance = np.einsum("std,sd->st", hubs[..., :2], wind.mean(axis=1))
        order = np.lexsort((hubs[..., 2], hubs[..., 1], hubs[..., 0], distance)).astype(
            config.dtype_int, copy=False
        )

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

    def _wake_length(self, algo: Algorithm) -> float:
        """Return the finite axial limit in metres."""
        length = algo.max_wake_length_km * 1e3
        if not np.isfinite(length) or length < 0:
            raise ValueError(f"{self.name}: Wake length must be finite and nonnegative")
        return length

    def _unsupported_envelope(self, reason: str) -> None:
        """Reject an unsupported configuration in threshold-envelope mode."""
        if self.use_threshold_envelopes:
            raise ValueError(
                f"{self.name}: Threshold-envelope mode requires {reason}. "
                "Set use_threshold_envelopes=False to allow projection fallback."
            )

    def _ordering_envelopes(
        self, algo: Algorithm, mdata: MData, fdata: FData, length: float
    ) -> dict[str, _Envelope] | None:
        """Validate geometry and collect endpoint bounds for spatial screening."""
        if not algo.wake_models:
            return {}
        deflection = algo.wake_deflection
        if deflection is None or not deflection.preserves_wake_support:
            self._unsupported_envelope("support-preserving wake deflection")
            return None
        outputs = algo.farm_controller.output_farm_vars(algo)
        if {FV.X, FV.Y, FV.H, FV.TXYH, FV.D}.intersection(outputs):
            self._unsupported_envelope("fixed hub positions and diameters")
            return None

        # With threshold contours disabled, require certified full support.
        bounds = {}
        for name, model in algo.wake_models.items():
            linear = model.has_linear_support_envelope
            if not model.affects_downwind or not (
                linear
                or (self.use_threshold_envelopes and model.envelope_is_nondecreasing)
            ):
                self._unsupported_envelope(f"a downstream envelope for '{name}'")
                return None
            if not algo.ground_models[name].preserves_wake_support:
                self._unsupported_envelope(f"support-preserving ground for '{name}'")
                return None
            if model.envelope_requires_zero_yawm and (
                FV.YAWM in outputs or getattr(model, FV.YAWM, None) != 0
            ):
                self._unsupported_envelope(f"zero yaw misalignment for '{name}'")
                return None
            extent = algo.partial_wakes[name].hub_wake_extent(algo, fdata)
            if extent is None:
                self._unsupported_envelope(f"hub-based wake sampling for '{name}'")
                return None
            extent = np.broadcast_to(extent, fdata[FV.D].shape)
            if not np.all(np.isfinite(extent) & (extent >= 0)):
                raise ValueError(f"{self.name}: Invalid hub wake extent for '{name}'")
            radius = self._bind_envelope(algo, mdata, fdata, name)
            end = radius(length)
            if not np.isfinite(end).all():
                self._unsupported_envelope(f"a finite wake radius for '{name}'")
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
    ) -> tuple[np.ndarray, np.ndarray, float]:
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
        return centres, reach + tolerance, tolerance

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
        centres, reach, tolerance = self._spatial_queries(hubs, paths, envelopes, state)
        rows: dict[str, list[np.ndarray]] = {name: [] for name in envelopes}
        cols: dict[str, list[np.ndarray]] = {name: [] for name in envelopes}
        # Every sphere includes its own hub. Skip isolated sources in one query.
        counts = tree.query_ball_point(centres, reach, return_length=True)
        for source in np.flatnonzero(counts > 1):
            candidates = np.asarray(
                tree.query_ball_point(
                    centres[source], reach[source], return_sorted=False
                ),
                dtype=np.intp,
            )
            candidates = candidates[candidates != source]
            contours = self._source_contours(
                algo, mdata, fdata, envelopes, state, source
            )
            for start in range(0, len(candidates), _ORDER_TARGET_BLOCK):
                targets = candidates[start : start + _ORDER_TARGET_BLOCK]
                xy = self._project(
                    hubs[None, targets],
                    paths[None, source, None],
                    downstream_extension=False,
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
    ) -> dict[str, tuple[np.ndarray, np.ndarray | Callable[[int, slice], np.ndarray]]]:
        """Return ordered slice bounds and mask functions for this worker's farm chunk.

        If an iterative pass starts without ordering metadata, rebuild the
        graphs from its already ordered farm data. Projection fallback does
        not supply masks. See `WakeFrame.get_farm_wake_targets` for dimensions.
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
        # Cache the fixed-geometry permutation once for masked farm evaluations.
        if any(graph.nnz for graph in hits.values()):
            mdata.extra_data[self.var("source_order")] = np.argsort(
                self._source_order(fdata), axis=1
            )
        return sweep_targets(hits, n_states)

    @staticmethod
    def _source_order(fdata: FData) -> np.ndarray:
        """Return the cache's canonical list of source indices for each state."""
        centres = fdata[FV.TXYH]
        return np.lexsort((centres[..., 2], centres[..., 1], centres[..., 0]))

    def _projection_order(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> np.ndarray:
        """Retain lexicographic ordering without materializing its pair matrix."""
        hubs = fdata[FV.TXYH]
        n_states, n_turbines = hubs.shape[:2]
        order = np.broadcast_to(
            np.arange(n_turbines, dtype=config.dtype_int), hubs.shape[:2]
        )
        if n_turbines < 2:
            return order.copy()

        # Stable sorts apply lexsort keys in order from least to most significant.
        paths = self._get_streamlines(algo, mdata, fdata)
        states = np.arange(n_states)[:, None]
        x = np.empty(hubs.shape[:2], dtype=config.dtype_double)
        for source in range(n_turbines):
            for start in range(0, n_turbines, _ORDER_TARGET_BLOCK):
                targets = slice(start, start + _ORDER_TARGET_BLOCK)
                x[:, targets] = self._project(
                    hubs[states, order[:, targets]],
                    paths[:, source : source + 1],
                    downstream_extension=True,
                )[:, 0, :, 0]
            order = np.take_along_axis(order, x.argsort(axis=1, kind="stable"), axis=1)
        return order

    def _get_streamlines(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int | None = None,
        source_order: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return cached streamlines aligned with the supplied farm chunk.

        Cache sources in coordinate order so original-order point inputs and
        downwind-order farm inputs share the geometry without changing source
        identities. Return shape ``(state, turbine, step, xy)`` in ``fdata`` order,
        retaining only the requested source column when ``downwind_index`` is set.
        """

        cpoints = mdata.chunki_points
        assert cpoints is not None, "Missing points chunk index in mdata"

        # Canonical source order is independent of farm/downwind permutations.
        centres = fdata[FV.TXYH]
        ssel = np.arange(len(centres))[:, None]

        # check if already computed:
        wpoints = algo.get_from_chunk_store(
            name=self.WPOINTS, mdata=mdata, prev_t=cpoints, error=False
        )
        # compute chunk store
        if wpoints is None:
            assert cpoints == 0, (
                f"Wake frame '{self.name}': Streamlines can only be computed "
                f"from the start of the points chunk (chunki_points=0), "
                f"found (chunki_states, chunki_points)=({mdata.chunki_states}, {cpoints}). "
                f"Existing chunk store keys: {list(algo.chunk_store.keys())}"
            )

            # prepare:
            n_states = mdata.n_states
            n_turbines = algo.n_turbines
            max_wake_length_km = algo.max_wake_length_km
            if not np.isfinite(max_wake_length_km) or max_wake_length_km < 0:
                raise ValueError(
                    f"{self.name}: Wake length must be finite and nonnegative"
                )
            n_steps = max(1, int(np.ceil(max_wake_length_km * 1e3 / self.step))) + 1
            states_ovars = algo.states.output_point_vars(algo)
            assert FV.WD in states_ovars and FV.WS in states_ovars, (
                f"Wake frame '{self.name}': Require '{FV.WD}' and '{FV.WS}' in states output, found {states_ovars}"
            )

            # compute streamline points, starting at rotor centres:
            order = self._source_order(fdata)
            wpoints = np.full(
                (n_states, n_turbines, n_steps, 3), np.nan, dtype=config.dtype_double
            )
            wpoints[:, :, 0, :2] = centres[ssel, order, :2]
            wpoints[:, :, :, 2] = centres[ssel, order, None, 2]
            for i_step in range(1, n_steps):
                # get local wind vector directions:
                tdata = TData.from_points(
                    points=wpoints[:, :, i_step - 1, :], mdata=mdata
                )
                wpres = algo.states.calculate(algo, mdata, fdata, tdata)
                nx = wd2uv(wpres[FV.WD][:, :, 0])
                del tdata, wpres

                # advance point:
                wpoints[:, :, i_step, :2] = (
                    wpoints[:, :, i_step - 1, :2] + nx * self.step
                )

                # check for self-intersections:
                if self.intersection_error:
                    d = np.linalg.norm(
                        wpoints[:, :, i_step, None, :2] - wpoints[:, :, :i_step, :2],
                        axis=-1,
                    )
                    sel = d < 0.501 * self.step
                    if np.any(sel):
                        w = np.where(sel)
                        print("\n\nERROR: Streamline self-intersection detected")
                        for u in range(len(w[0])):
                            dd = d[w[0][u], w[1][u], w[2][u]]
                            m = f" State {w[0][u]}, Turbine {w[1][u]}, Step {i_step}, Close to step {w[2][u]} (dist={dd:.2f} m, length={i_step * self.step} m)"
                            print(m)

                            """
                            # DEBUG: plot self-intersecting streamline curve
                            import matplotlib.pyplot as plt
                            for i in range(n_turbines):
                                lbl = f"Turbine {i}" if i == w[1][u] else None
                                ls = "-" if i == w[1][u] else "--"
                                plt.plot(wpoints[w[0][u], i, :, 0], wpoints[w[0][u], i, :, 1], linestyle=ls, label=lbl)
                                if i == w[1][u]:
                                    plt.plot(wpoints[w[0][u], w[1][u], i_step, 0], wpoints[w[0][u], w[1][u], i_step, 1], 'ro', label=f"step {i_step}", zorder=10)
                                    plt.plot(wpoints[w[0][u], w[1][u], w[2][u], 0], wpoints[w[0][u], w[1][u], w[2][u], 1], 'o', c="black", label=f"step {w[2][u]}", zorder=10)
                                else:
                                    plt.plot(wpoints[w[0][u], w[1][u], :, 0], wpoints[w[0][u], w[1][u], :, 1], '.', c="gray")
                            plt.title(f"State {w[0][u]}, distance={dd:.2f} m")
                            plt.legend()
                            plt.show()
                            plt.close()
                            """

                        print()

                        raise RuntimeError(
                            f"Wake frame '{self.name}': Streamline self-intersection detected. {m}"
                        )

            # store in chunk store:
            wpoints = wpoints[..., :2]
            algo.add_to_chunk_store(
                self.WPOINTS,
                wpoints,
                dims=(FC.STATE, FC.TURBINE, self.STEP, FC.XY),
                mdata=mdata,
                copy=False,
            )
            if source_order is None:
                source_order = np.argsort(order, axis=1)

        # Select sources without permuting the full cache for every wake.
        if source_order is None:
            source_order = np.argsort(self._source_order(fdata), axis=1)
        if downwind_index is not None:
            source_order = source_order[:, downwind_index, None]
        return wpoints[ssel, source_order]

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
        the integration step. The final segment also extends downstream for
        ordering; a single-source projection onto that extension returns
        NaN for the axial and crosswind coordinates. Single-source
        coordinates pass through the configured wake deflection.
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

        # compute streamlines if not already done:
        if FC.FARM_WAKE_HITS in tdata:
            source_order = mdata.extra_data.get(self.var("source_order"))
            wpoints = self._get_streamlines(
                algo, mdata, fdata, downwind_index, source_order
            )
        else:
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
        self._project(
            points,
            wpoints,
            downstream_extension=downwind_index is None,
            out=coos[..., :2],
        )
        coos[:, :, :, 2] = points[:, None, :, 2] - heights[:, :, None, 2]

        if downwind_index is None:
            return coos.reshape(n_states, algo.n_turbines * n_targets, n_tpoints, 3)

        coos = coos[:, 0, :, :].reshape(n_states, n_targets, n_tpoints, 3)
        wdfl = algo.wake_deflection
        assert wdfl is not None, "Wake deflection model not initialized"
        coos = wdfl.calc_deflection(algo, mdata, fdata, tdata, downwind_index, coos)
        if FC.FARM_WAKE_HITS in tdata:
            np.copyto(coos[..., 0], -1, where=~tdata[FC.FARM_WAKE_HITS])
        return coos

    def _project(
        self,
        points: np.ndarray,
        wpoints: np.ndarray,
        *,
        downstream_extension: bool,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return axial and signed radial coordinates, optionally in a NaN-filled view."""
        n_segments = wpoints.shape[2] - 1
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

            # Allow the end rays to compete with the finite segments.
            if n_segments == 1:
                offset = along.copy()
            else:
                offset = np.clip(along, 0.0, length)
                if start == 0:
                    offset[..., 0] = np.minimum(along[..., 0], length[..., 0])
                if stop == n_segments:
                    offset[..., -1] = np.maximum(along[..., -1], 0.0)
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
                axial = (start + segment + distance / scale) * self.step
                side = np.take_along_axis(cross, nearest, axis=-1)[..., 0]
                lateral = np.copysign(np.sqrt(dist2), side)
                if not downstream_extension and stop == n_segments:
                    beyond = (segment == stop - start - 1) & (distance > scale)
                    axial[beyond] = np.nan
                    lateral[beyond] = np.nan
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
                (x[state, point] / self.step)[:, None] * (wpoints[state, 1] - first)
            )
        heights = np.repeat(
            fdata[FV.TXYH][:, downwind_index, None, 2], n_points, axis=1
        )
        results = np.concatenate((results, heights[:, :, None]), axis=-1)

        return results
