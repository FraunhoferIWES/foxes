from __future__ import annotations
# mypy: disable-error-code=override

from copy import deepcopy
from typing import TYPE_CHECKING, cast

import numpy as np

from foxes.core import FarmDataModel, TData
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
        The main model calculation.

        This function is executed on a single chunk of data,
        all computations should be based on numpy arrays.

        If a pre-rotor pose update changes the wake target points or their
        ambient data, incoming contributions are recalculated. Completed
        passes reuse the source conditions from their original sweep, saved
        only when a pre-rotor model declares a pose output.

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
        results
            The resulting data, keys: output variable str.
            Values with shape (n_states, n_turbines)

        """
        # collect ambient rotor results and weights:
        rotor = algo.rotor_model
        controller = algo.farm_controller
        rpts = algo.get_from_chunk_store(FC.ROTOR_POINTS, mdata=mdata)
        rwghts = algo.get_from_chunk_store(FC.ROTOR_WEIGHTS, mdata=mdata)
        amb_res = algo.get_from_chunk_store(FC.AMB_ROTOR_RES, mdata=mdata)
        weights = algo.get_from_chunk_store(FC.WEIGHT_RES, mdata=mdata)
        assert isinstance(weights, np.ndarray)
        n_turbines = mdata.n_turbines
        assert n_turbines is not None

        pose_vars: tuple[str, ...] = ()
        if controller.has_pre_rotor_models:
            pre_rotor = controller.pre_rotor_models
            assert pre_rotor is not None
            outputs = set(pre_rotor.output_farm_vars(algo))
            if outputs.intersection((FV.X, FV.Y, FV.H)):
                outputs.add(FV.TXYH)
            pose_vars = tuple(v for v in (FV.TXYH, FV.D, FV.YAW) if v in outputs)

        # generate all wake evaluation points
        # (n_states, n_order, n_rpoints)
        pwake2tdata = {}
        pwake2wmodels = {}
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

        def _contribute(
            wname: str,
            wdeltas: dict[str, np.ndarray],
            source_fdata: FData,
            source_index: int,
            target_slice: slice,
        ) -> None:
            """Helper function for contribution of wake deltas to wake results"""

            # grab target slice:
            pwake = algo.partial_wakes[wname]
            s = np.s_[:, target_slice]
            tdata = cast(TData, pwake2tdata[pwake].get_slice([FC.STATE, FC.TARGET], s))
            wdelta = {v: d[s] for v, d in wdeltas.items()}

            # reduce to targets within max wake length, if applicable:
            if algo.has_max_wake_length:
                tpts = tdata[FC.TARGETS]
                opts = source_fdata[FV.TXYH][:, source_index]
                tsel = np.any(
                    np.linalg.norm(tpts - opts[:, None, None, :], axis=-1)
                    <= algo.max_wake_length_km * 1e3,
                    axis=(0, 2),
                )
                if not np.any(tsel):
                    return
                wdelta0 = wdelta
                tdata = tdata.get_targets_subset(tsel)
                wdelta = {v: d[:, tsel, ...] for v, d in wdelta0.items()}

            # compute contributions:
            algo.ground_models[wname].contribute_to_farm_wakes(
                algo,
                mdata,
                source_fdata,
                tdata,
                source_index,
                wdelta,
                algo.wake_models[wname],
                pwake,
            )

            # restore full data, if applicable:
            if algo.has_max_wake_length:
                for v in wdelta0.keys():
                    wdelta0[v][:, tsel, ...] = wdelta[v]

        def _refresh_rotor(wname: str, oi: int) -> bool:
            """Refresh the selected rotor and report changes to wake target inputs."""
            nonlocal weights

            # Centre targets can share hub storage and change during the controller call.
            pose = {v: fdata[v][:, oi].copy() for v in pose_vars}
            old_points = {
                partial: targets[FC.TARGETS][:, oi].copy()
                for partial, targets in pwake2tdata.items()
                if FV.TXYH in pose
                and np.shares_memory(targets[FC.TARGETS], fdata[FV.TXYH])
            }

            # Run the controller first so a stationary rotor takes the fast path.
            fdata.update(
                controller.calculate(
                    algo, mdata, fdata, pre_rotor=True, downwind_index=oi
                )
            )
            pose_changed = any(
                not np.array_equal(before, fdata[v][:, oi], equal_nan=True)
                for v, before in pose.items()
            )

            # Preserve only selected inputs, before updating any aliased rotor cache.
            previous = {}
            if pose_changed:
                for partial in {
                    algo.partial_wakes[n] for n in (*source_snapshots, wname)
                }:
                    targets = pwake2tdata[partial]
                    previous[partial] = {
                        v: old_points[partial]
                        if v == FC.TARGETS and partial in old_points
                        else values[:, oi].copy()
                        for v, values in targets.items()
                        if (targets.dims[v] or ())[:2] == (FC.STATE, FC.TARGET)
                    }

            # Refresh ambient rotor results even when wake inputs stay unchanged.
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
            active_partial = algo.partial_wakes[wname]
            for partial, targets in pwake2tdata.items():
                if pose_changed:
                    points, _ = partial.get_wake_points(algo, mdata, fdata)
                    targets[FC.TARGETS][:, oi] = points[:, oi]
                if pose_changed or partial is active_partial:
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
            return any(
                not np.array_equal(
                    values,
                    pwake2tdata[partial][v][:, oi],
                    equal_nan=values.dtype.kind in "fc",
                )
                for partial, fields in previous.items()
                for v, values in fields.items()
            )

        def _evaluate(wname: str, wdeltas: dict[str, np.ndarray], oi: int) -> None:
            """Evaluate the incoming wakes and turbine results for one target."""

            replay = controller.has_pre_rotor_models and _refresh_rotor(wname, oi)
            if replay:
                for delta in accumulated.values():
                    delta[:, oi] = 0.0
            passes = (*source_snapshots, wname) if replay else (wname,)
            for wake_name in passes:
                wmodel = algo.wake_models[wake_name]
                gmodel = algo.ground_models[wake_name]
                pwake = algo.partial_wakes[wake_name]
                tdata = pwake2tdata[pwake]
                deltas = wdeltas
                if replay:
                    if wake_name == wname:
                        for delta in deltas.values():
                            delta[:, oi] = 0.0
                    else:
                        deltas = gmodel.new_farm_wake_deltas(
                            algo, mdata, fdata, tdata, wmodel, pwake
                        )
                    source_fdata = source_snapshots.get(wake_name, fdata)
                    sources = (
                        range(oi)
                        if wmodel.affects_downwind
                        else range(n_turbines - 1, oi, -1)
                    )
                    for source_index in sources:
                        _contribute(
                            wake_name,
                            deltas,
                            source_fdata,
                            source_index,
                            slice(oi, oi + 1),
                        )
                wres = gmodel.finalize_farm_wakes(
                    algo, mdata, fdata, tdata, rwghts, deltas, wmodel, oi, pwake
                )
                for v, d in wres.items():
                    if v in amb_res:
                        if v not in accumulated:
                            accumulated[v] = np.zeros_like(rpts[..., 0])
                        accumulated[v][:, oi] += d
                del deltas, wres

            # apply wake effects:
            hres = {
                v: d[:, oi, None] if d.shape[1] > 1 else d[:, 0, None]
                for v, d in amb_res.items()
            }
            for v, d in accumulated.items():
                hres[v] = hres[v] + d[:, oi, None]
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

            # run post-rotor models, if applicable:
            if controller.has_post_rotor_models:
                res = controller.calculate(
                    algo, mdata, fdata, pre_rotor=False, downwind_index=oi
                )
                fdata.update(res)

        accumulated: dict[str, np.ndarray] = {}
        source_snapshots: dict[str, FData] = {}
        run_up = None
        run_down = None
        for pass_index, (wname, wmodel) in enumerate(algo.wake_models.items()):
            pwake = algo.partial_wakes[wname]
            gmodel = algo.ground_models[wname]
            tdatap = pwake2tdata[pwake]
            wdeltas = gmodel.new_farm_wake_deltas(
                algo, mdata, fdata, tdatap, wmodel, pwake
            )

            # downwind:
            if wmodel.affects_downwind:
                run_up = wname
                for oi in range(n_turbines):
                    if oi > 0:
                        _evaluate(wname, wdeltas, oi)

                    if oi < n_turbines - 1:
                        _contribute(wname, wdeltas, fdata, oi, slice(oi + 1, None))

            # upwind:
            else:
                run_down = wname
                for oi in range(n_turbines - 1, -1, -1):
                    if oi < n_turbines - 1:
                        _evaluate(wname, wdeltas, oi)

                    if oi > 0:
                        _contribute(wname, wdeltas, fdata, oi, slice(oi))

            if run_up is not None and run_down is not None:
                raise KeyError(
                    f"Wake model '{run_up}' is an upwind model, wake model '{run_down}' is a downwind model: Require iterative algorithm"
                )
            if pose_vars and pass_index + 1 < len(algo.wake_models):
                source_snapshots[wname] = deepcopy(fdata)

        return {v: fdata[v] for v in self.output_farm_vars(algo)}
