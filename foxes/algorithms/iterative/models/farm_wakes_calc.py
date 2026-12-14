from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

from foxes.core import FarmDataModel, TData
from foxes.core.wake_frame import _targets_within_wake_length, _wake_target_radii
import foxes.constants as FC
import foxes.variables as FV

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData
    from .urelax import URelax


class FarmWakesCalculation(FarmDataModel):
    """
    This model calculates wakes effects on farm data.
    """

    def __init__(
        self,
        urelax: URelax | None = None,
        reorder_mdata: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        urelax
            The under-relaxation model.
        reorder_mdata
            Reorder fresh model data to match downwind-ordered farm data.
        """
        super().__init__()
        self.urelax = urelax
        self.reorder_mdata = reorder_mdata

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
        ovars: list[str] = algo.rotor_model.output_farm_vars(
            algo
        ) + algo.farm_controller.output_farm_vars(algo)
        return list(dict.fromkeys(ovars))

    def sub_models(self) -> list[Any]:
        """
        List of all sub-models

        Returns
        -------
        smdls
            All sub models

        """
        return [] if self.urelax is None else [self.urelax]

    def calculate(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, np.ndarray]:
        """
        Calculate one farm wake iteration for a state chunk.

        Wake contributions use the same incoming farm data for every model.
        Accumulate one wake model at a time, then evaluate turbine results
        after combining all model contributions.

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

        if self.reorder_mdata:
            order = fdata[FV.ORDER]
            ssel = np.broadcast_to(np.arange(order.shape[0])[:, None], order.shape)
            for variable in mdata.keys():
                if tuple(mdata.dims[variable][:2]) == (FC.STATE, FC.TURBINE) and np.any(
                    mdata[variable] != mdata[variable][0, 0, None, None]
                ):
                    mdata[variable][:] = mdata[variable][ssel, order]

        # collect ambient rotor results and weights:
        rotor = algo.rotor_model
        controller = algo.farm_controller
        rwghts = algo.get_from_chunk_store(FC.ROTOR_WEIGHTS, mdata=mdata)
        amb_res = algo.get_from_chunk_store(FC.AMB_ROTOR_RES, mdata=mdata)
        weights = algo.get_from_chunk_store(FC.WEIGHT_RES, mdata=mdata)

        # generate all wake evaluation points
        # (n_states, n_order, n_rpoints)
        pwake2tdata = {}
        target_radii = {}
        for wname in algo.wake_models:
            pwake = algo.partial_wakes[wname]
            if pwake.name not in pwake2tdata:
                wmodels = [
                    wm
                    for wn, wm in algo.wake_models.items()
                    if algo.partial_wakes[wn] is pwake
                ]
                pwake2tdata[pwake.name] = pwake.get_initial_tdata(
                    algo, mdata, fdata, amb_res, rwghts, wmodels
                )
                points = pwake2tdata[pwake.name][FC.TARGETS]
                if algo.has_max_wake_length and points.shape[2] > 1:
                    target_radii[pwake.name] = _wake_target_radii(
                        points, fdata[FV.TXYH]
                    )

        def _contribute(
            wdeltas: dict[str, np.ndarray], oi: int, target_slice: slice
        ) -> None:
            """Accumulate one source's contribution for the current wake model."""

            tsel = None
            if algo.has_max_wake_length:
                hubs = fdata[FV.TXYH]
                tsel = _targets_within_wake_length(
                    tdatap[FC.TARGETS][:, target_slice],
                    hubs[:, oi],
                    algo.max_wake_length_km * 1e3,
                    (hubs[:, target_slice], radii[target_slice])
                    if radii is not None
                    else None,
                )
                if not tsel.any():
                    return
                if tsel.all():
                    tsel = None

            # Use views unless only some targets are within range.
            s = np.s_[:, target_slice]
            tdata = cast(TData, tdatap.get_slice([FC.STATE, FC.TARGET], s))
            wdelta0 = {v: d[s] for v, d in wdeltas.items()}
            wdelta = wdelta0
            if tsel is not None:
                tdata = tdata.get_targets_subset(tsel)
                wdelta = {v: d[:, tsel, ...] for v, d in wdelta0.items()}

            # compute contributions:
            gmodel.contribute_to_farm_wakes(
                algo, mdata, fdata, tdata, oi, wdelta, wmodel, pwake
            )

            # Copy updates from a partial selection back into the original buffer.
            if tsel is not None:
                for v in wdelta0.keys():
                    wdelta0[v][:, tsel, ...] = wdelta[v]

        def _refresh_rotor(oi: int) -> None:
            """Refresh the ambient rotor while preserving combined wake effects."""
            nonlocal weights

            res = controller.calculate(
                algo, mdata, fdata, pre_rotor=True, downwind_index=oi
            )
            if self.urelax is not None:
                res = self.urelax.calculate(algo, mdata, fdata, res)
            fdata.update(res)
            previous = {v: d[:, oi].copy() for v, d in amb_res.items()}
            res = rotor.calculate(
                algo,
                mdata,
                fdata,
                downwind_index=oi,
                rpoint_weights=rwghts,
                store=True,
            )
            fdata.update(res)
            for v, ambient in previous.items():
                refreshed = amb_res[v][:, oi]
                if not np.array_equal(ambient, refreshed, equal_nan=True):
                    wake_res[v][:, oi] = refreshed + (wake_res[v][:, oi] - ambient)
            weights = algo.get_from_chunk_store(FC.WEIGHT_RES, mdata=mdata)

        wake_res = deepcopy(amb_res)
        n_turbines = mdata.n_turbines
        assert n_turbines is not None

        # Reuse the incoming farm state and keep only one model's deltas at a time.
        for wname, wmodel in algo.wake_models.items():
            pwake = algo.partial_wakes[wname]
            gmodel = algo.ground_models[wname]
            tdatap = pwake2tdata[pwake.name]
            radii = target_radii.get(pwake.name)
            wdeltas = pwake.new_wake_deltas(algo, mdata, fdata, tdatap, wmodel)
            for oi in range(n_turbines):
                if oi > 0:
                    _contribute(wdeltas, oi, slice(oi))

                if oi < n_turbines - 1:
                    _contribute(wdeltas, oi, slice(oi + 1, None))

            for oi in range(n_turbines):
                wres = gmodel.finalize_farm_wakes(
                    algo,
                    mdata,
                    fdata,
                    tdatap,
                    rwghts,
                    wdeltas,
                    wmodel,
                    oi,
                    pwake,
                )
                for v in wres:
                    if v in wake_res:
                        wake_res[v][:, oi] += wres[v]
                del wres
            del wdeltas

        if algo.wake_models and controller.has_pre_rotor_models:
            for oi in range(n_turbines):
                _refresh_rotor(oi)

        wake_res[FV.WEIGHT] = weights
        rotor.eval_rpoint_results(algo, mdata, fdata, wake_res, rwghts, set_wd=False)

        if controller.has_post_rotor_models:
            res = algo.farm_controller.calculate(algo, mdata, fdata, pre_rotor=False)
            if self.urelax is not None:
                res = self.urelax.calculate(algo, mdata, fdata, res)
            fdata.update(res)

        return {v: fdata[v] for v in self.output_farm_vars(algo)}
