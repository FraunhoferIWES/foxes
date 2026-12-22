from __future__ import annotations
# mypy: disable-error-code=override

from typing import TYPE_CHECKING, cast

import numpy as np

from foxes.core import FarmDataModel, TData
from foxes.core.wake_frame import _wake_target_radii
import foxes.constants as FC
import foxes.variables as FV

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData


class FarmWakesCalculation(FarmDataModel):
    """
    This model calculates wakes effects on farm data.
    """

    def output_farm_vars(self, algo: Algorithm) -> list[str]:
        """
        The variables which are being modified by the model.

        Parameters
        ----------
        algo
            The calculation algorithm

        Returns
        -------
        output_vars
            The output variable names

        """
        ovars = algo.rotor_model.output_farm_vars(
            algo
        ) + algo.farm_controller.output_farm_vars(algo)
        return list(dict.fromkeys(ovars))

    def calculate(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, np.ndarray]:
        """
        Calculate farm wakes for one state chunk.

        Each turbine receives the combined effects of all wake models before
        supplying source conditions to any of them.
        If a pre-rotor pose update changes the wake target points or their
        ambient data, incoming contributions are recalculated.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The model data for the chunk.
        fdata
            The farm data in downwind order, updated in place.

        Returns
        -------
        results
            Farm data keyed by output variable, with shape
            ``(n_states, n_turbines)``.

        """
        # A single turbine sweep requires all wake models to act in one direction.
        directions = {
            wmodel.affects_downwind: wname for wname, wmodel in algo.wake_models.items()
        }
        if not directions:
            return {v: fdata[v] for v in self.output_farm_vars(algo)}
        if len(directions) > 1:
            raise KeyError(
                f"Wake model '{directions[True]}' is a downwind model, "
                f"wake model '{directions[False]}' is an upwind model: "
                "Require iterative algorithm"
            )
        downwind = True in directions
        frame = algo.wake_frame
        max_length = algo.max_wake_length_km * 1e3 if algo.has_max_wake_length else None
        wake_targets = frame.get_farm_wake_targets(algo, mdata, fdata)

        # Reuse the rotor points, ambient samples and weights from the ambient pass.
        rotor = algo.rotor_model
        controller = algo.farm_controller
        rpts = algo.get_from_chunk_store(FC.ROTOR_POINTS, mdata=mdata)
        rwghts = algo.get_from_chunk_store(FC.ROTOR_WEIGHTS, mdata=mdata)
        amb_res = algo.get_from_chunk_store(FC.AMB_ROTOR_RES, mdata=mdata)
        weights = algo.get_from_chunk_store(FC.WEIGHT_RES, mdata=mdata)
        assert isinstance(weights, np.ndarray)
        n_turbines = mdata.n_turbines
        assert n_turbines is not None

        # Track only pose fields that the pre-rotor models can change.
        pose_vars: tuple[str, ...] = ()
        if controller.has_pre_rotor_models:
            pre_rotor = controller.pre_rotor_models
            assert pre_rotor is not None
            outputs = set(pre_rotor.output_farm_vars(algo))
            if outputs.intersection((FV.X, FV.Y, FV.H)):
                outputs.add(FV.TXYH)
            pose_vars = tuple(v for v in (FV.TXYH, FV.D, FV.YAW) if v in outputs)

        # Share target data across wake models that use the same partial-wake model.
        pwake2tdata = {}
        pwake2wmodels = {}
        target_radii = {}
        for wname in algo.wake_models:
            pwake = algo.partial_wakes[wname]
            if pwake not in pwake2tdata:
                wmodels = [
                    wm
                    for wn, wm in algo.wake_models.items()
                    if algo.partial_wakes[wn] is pwake
                ]
                pwake2tdata[pwake] = pwake.get_initial_tdata(
                    algo, mdata, fdata, amb_res, rwghts, wmodels
                )
                pwake2wmodels[pwake] = wmodels
            points = pwake2tdata[pwake][FC.TARGETS]
            if (
                max_length is not None
                and wname not in wake_targets
                and pwake not in target_radii
                and points.shape[2] > 1
            ):
                target_radii[pwake] = _wake_target_radii(points, fdata[FV.TXYH])

        # Keep each wake model's accumulated contributions separate until finalization.
        wake_deltas = {}
        for wname, wmodel in algo.wake_models.items():
            pwake = algo.partial_wakes[wname]
            wake_deltas[wname] = algo.ground_models[wname].new_farm_wake_deltas(
                algo, mdata, fdata, pwake2tdata[pwake], wmodel, pwake
            )

        def _contribute(wname: str, source_index: int, target_slice: slice) -> None:
            """Helper function for contribution of wake deltas to wake results"""

            pwake = algo.partial_wakes[wname]
            targets = pwake2tdata[pwake]
            selection = wake_targets.get(wname)
            hits = (
                None
                if selection is None
                else frame.farm_wake_target_mask(
                    selection[1], source_index, target_slice
                )
            )
            if max_length is not None:
                hubs = fdata[FV.TXYH]
                limited_slice = frame.limit_wake_slice(
                    target_slice,
                    targets[FC.TARGETS],
                    max_length,
                    algo,
                    fdata,
                    source_index,
                    wname,
                    (hubs, target_radii[pwake]) if pwake in target_radii else None,
                    hits,
                )
                if limited_slice is None:
                    return
                if hits is not None:
                    start = target_slice.start or 0
                    hits = hits[
                        :, limited_slice.start - start : limited_slice.stop - start
                    ]
                target_slice = limited_slice
            if hits is not None and not hits.any():
                return

            # Use the same target slice for evaluation and in-place accumulation.
            s = np.s_[:, target_slice]
            tdata = cast(TData, targets.get_slice([FC.STATE, FC.TARGET], s))
            if hits is not None:
                tdata.add(
                    FC.FARM_WAKE_HITS,
                    np.broadcast_to(hits[..., None], tdata[FC.TARGETS].shape[:3]),
                    (FC.STATE, FC.TARGET, FC.TPOINT),
                )
            wdelta = {v: d[s] for v, d in wake_deltas[wname].items()}

            algo.ground_models[wname].contribute_to_farm_wakes(
                algo,
                mdata,
                fdata,
                tdata,
                source_index,
                wdelta,
                algo.wake_models[wname],
                pwake,
            )

        def _refresh_rotor(oi: int) -> bool:
            """Refresh the selected rotor and report changes to wake target inputs."""
            nonlocal weights

            # Save the old pose and any hub-backed points the controller could move.
            pose = {v: fdata[v][:, oi].copy() for v in pose_vars}
            old_points = {
                partial: targets[FC.TARGETS][:, oi].copy()
                for partial, targets in pwake2tdata.items()
                if FV.TXYH in pose
                and np.shares_memory(targets[FC.TARGETS], fdata[FV.TXYH])
            }

            # Check whether the controller changed the pose before copying more data.
            fdata.update(
                controller.calculate(
                    algo, mdata, fdata, pre_rotor=True, downwind_index=oi
                )
            )
            pose_changed = any(
                not np.array_equal(before, fdata[v][:, oi], equal_nan=True)
                for v, before in pose.items()
            )

            # Snapshot this turbine's old wake inputs before refreshing shared arrays.
            previous = {}
            if pose_changed:
                for partial, targets in pwake2tdata.items():
                    previous[partial] = {
                        v: old_points[partial]
                        if v == FC.TARGETS and partial in old_points
                        else values[:, oi].copy()
                        for v, values in targets.items()
                        if (targets.dims[v] or ())[:2] == (FC.STATE, FC.TARGET)
                    }

            # Refresh ambient rotor results even if the cached wakes can be reused.
            fdata.update(
                rotor.calculate(
                    algo,
                    mdata,
                    fdata,
                    downwind_index=oi,
                    rpoint_weights=rwghts,
                    store=True,
                )
            )
            weights = algo.get_from_chunk_store(FC.WEIGHT_RES, mdata=mdata)

            # Refresh wake target data from the new geometry and ambient samples.
            for partial, targets in pwake2tdata.items():
                if pose_changed:
                    points, _ = partial.get_wake_points(algo, mdata, fdata)
                    targets[FC.TARGETS][:, oi] = points[:, oi]
                partial.update_tdata(
                    algo,
                    mdata,
                    fdata,
                    targets,
                    amb_res,
                    rwghts,
                    pwake2wmodels[partial],
                    oi,
                )
                if pose_changed and partial in target_radii:
                    s = slice(oi, oi + 1)
                    target_radii[partial][s] = _wake_target_radii(
                        targets[FC.TARGETS][:, s], fdata[FV.TXYH][:, s]
                    )

            # Replay only if the pose change altered points or other wake inputs.
            return any(
                not np.array_equal(
                    values,
                    pwake2tdata[partial][v][:, oi],
                    equal_nan=values.dtype.kind in "fc",
                )
                for partial, fields in previous.items()
                for v, values in fields.items()
            )

        def _evaluate(oi: int) -> None:
            """Evaluate the incoming wakes and turbine results for one target."""

            # Refresh this target before deciding whether its incoming wakes are stale.
            replay = controller.has_pre_rotor_models and _refresh_rotor(oi)
            hres = {
                v: d[:, oi, None] if d.shape[1] > 1 else d[:, 0, None]
                for v, d in amb_res.items()
            }
            for wname, wmodel in algo.wake_models.items():
                gmodel = algo.ground_models[wname]
                pwake = algo.partial_wakes[wname]
                tdata = pwake2tdata[pwake]
                deltas = wake_deltas[wname]
                if replay:
                    # Replace only this target's contributions, computed at old inputs.
                    for delta in deltas.values():
                        delta[:, oi] = 0.0
                    sources = range(oi) if downwind else range(n_turbines - 1, oi, -1)
                    for source_index in sources:
                        _contribute(wname, source_index, slice(oi, oi + 1))
                wres = gmodel.finalize_farm_wakes(
                    algo, mdata, fdata, tdata, rwghts, deltas, wmodel, oi, pwake
                )
                for v, d in wres.items():
                    if v in hres:
                        hres[v] = hres[v] + d[:, None]

            # Reduce the rotor-point flow after combining all wake effects.
            hdims: dict[str, tuple[str, ...]] = {
                v: (FC.STATE, FC.TARGET, FC.TPOINT) for v in hres.keys()
            }
            htdata = TData.from_tpoints(
                rpts[:, oi, None, :, :],
                tweights=rwghts,
                data=hres,
                dims=hdims,
            )
            weight_index = 0 if weights.shape[1] == 1 else oi
            htdata[FV.WEIGHT] = weights[:, weight_index : weight_index + 1, :]
            del hres, hdims

            rotor.eval_rpoint_results(
                algo, mdata, fdata, htdata, rwghts, downwind_index=oi
            )

            # Pass the waked rotor results to the post-rotor models.
            if controller.has_post_rotor_models:
                res = controller.calculate(
                    algo, mdata, fdata, pre_rotor=False, downwind_index=oi
                )
                fdata.update(res)

        # Finish each turbine's incoming wakes before using it as a wake source.
        order = range(n_turbines) if downwind else range(n_turbines - 1, -1, -1)
        for i, oi in enumerate(order):
            if i > 0:
                _evaluate(oi)
            if i < n_turbines - 1:
                # Batch this source's contributions using the current target inputs.
                for wname in algo.wake_models:
                    selection = wake_targets.get(wname)
                    if selection is None:
                        targets = slice(oi + 1, None) if downwind else slice(oi)
                    else:
                        bounds, _ = selection
                        slice_start, slice_stop = bounds[oi]
                        if slice_start == slice_stop:
                            continue
                        targets = slice(slice_start, slice_stop)
                    _contribute(wname, oi, targets)

        return {v: fdata[v] for v in self.output_farm_vars(algo)}
