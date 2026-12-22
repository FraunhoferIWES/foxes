from __future__ import annotations

import numpy as np
from scipy.interpolate import interpn
from typing import TYPE_CHECKING, Any, cast

from foxes.core import WakeFrame
from foxes.core import TData
from foxes.utils import wd2uv
from foxes.config import config

import foxes.variables as FV
import foxes.constants as FC

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData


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

        self.WPOINTS = self.var("wpoints")
        self.STEP = self.var("step")

    def calc_order(self, algo: Algorithm, mdata: MData, fdata: FData) -> np.ndarray:
        """
        Calculate turbine evaluation order from forward streamline distances.

        This function is executed on a single chunk of data,
        all computations should be based on numpy arrays.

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
            ``(n_states, n_turbines)``.

        Notes
        -----
        Extend the sampled streamlines' end segments when projecting turbines
        for ordering, including turbines upstream or beyond the sampled length.

        """
        # prepare:
        n_states = fdata.n_states
        n_turbines = algo.n_turbines
        assert n_states is not None, "Missing n_states in fdata"
        assert n_turbines is not None, "Missing n_turbines in algorithm"
        tdata = cast(TData, TData.from_points(points=fdata[FV.TXYH], mdata=mdata))

        # calculate streamline x coordinates for turbines rotor centre points:
        # n_states, n_turbines_source, n_turbines_target
        coosx = self.get_wake_coos(algo, mdata, fdata, tdata, downwind_index=None)[
            :, :, 0, 0
        ].reshape(n_states, n_turbines, n_turbines)

        # derive turbine order:
        # TODO: Remove loop over states
        order: np.ndarray = np.zeros((n_states, n_turbines), dtype=config.dtype_int)
        for si in range(n_states):
            order[si] = np.lexsort(keys=coosx[si])

        return order

    def _get_streamlines(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int | None = None,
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
        order = np.lexsort((centres[..., 2], centres[..., 1], centres[..., 0]))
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

        # Select sources without permuting the full cache for every wake.
        source_order = np.argsort(order, axis=1)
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
        wpoints = self._get_streamlines(algo, mdata, fdata, downwind_index)
        n_segments = wpoints.shape[2] - 1

        # compute coordinates:
        coos = np.full(
            (n_states, n_trbns, n_points, 3), np.nan, dtype=config.dtype_double
        )
        heights = (
            fdata[FV.TXYH]
            if downwind_index is None
            else fdata[FV.TXYH][:, downwind_index, None]
        )
        coos[:, :, :, 2] = points[:, None, :, 2] - heights[:, :, None, 2]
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
                if downwind_index is not None and stop == n_segments:
                    beyond = (segment == stop - start - 1) & (distance > scale)
                    axial[beyond] = np.nan
                    lateral[beyond] = np.nan
                np.copyto(coos[..., 0], axial, where=closer)
                np.copyto(coos[..., 1], lateral, where=closer)
                np.copyto(best_dist2, dist2, where=closer)
            del along, cross, offset

        if downwind_index is None:
            coos = coos.reshape(n_states, algo.n_turbines * n_targets, n_tpoints, 3)
        else:
            coos = coos[:, 0, :, :].reshape(n_states, n_targets, n_tpoints, 3)

        if downwind_index is None:
            return coos

        wdfl = algo.wake_deflection
        assert wdfl is not None, "Wake deflection model not initialized"
        return wdfl.calc_deflection(algo, mdata, fdata, tdata, downwind_index, coos)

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
