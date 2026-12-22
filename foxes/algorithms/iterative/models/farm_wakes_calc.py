from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

from foxes.core import FarmDataModel, TData
from foxes.core.wake_frame import _wake_target_radii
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

        frame = algo.wake_frame
        if self.reorder_mdata:
            order = fdata[FV.ORDER]
            ssel = np.broadcast_to(np.arange(order.shape[0])[:, None], order.shape)
            ordered_vars = frame.ordered_model_data_vars(algo)
            for variable in mdata.keys():
                if (
                    variable not in ordered_vars
                    and mdata.dims[variable][:2] == (FC.STATE, FC.TURBINE)
                    and np.any(mdata[variable] != mdata[variable][0, 0, None, None])
                ):
                    mdata[variable][:] = mdata[variable][ssel, order]

        wake_targets = frame.get_farm_wake_targets(algo, mdata, fdata)
        max_length = algo.max_wake_length_km * 1e3 if algo.has_max_wake_length else None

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
            if (
                max_length is not None
                and wname not in wake_targets
                and pwake.name not in target_radii
                and points.shape[2] > 1
            ):
                target_radii[pwake.name] = _wake_target_radii(points, fdata[FV.TXYH])

        def _contribute(
            wdeltas: dict[str, np.ndarray],
            oi: int,
            target_slice: slice,
            hits: np.ndarray | None = None,
        ) -> None:
            """Accumulate one source's contribution for the current wake model."""

            if max_length is not None:
                hubs = fdata[FV.TXYH]
                limited_slice = frame.limit_wake_slice(
                    target_slice,
                    tdatap[FC.TARGETS],
                    max_length,
                    algo,
                    fdata,
                    oi,
                    wname,
                    (hubs, radii) if radii is not None else None,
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

            # Use views of the same target slice for evaluation and accumulation.
            s = np.s_[:, target_slice]
            tdata = cast(TData, tdatap.get_slice([FC.STATE, FC.TARGET], s))
            if hits is not None:
                tdata.add(
                    FC.FARM_WAKE_HITS,
                    np.broadcast_to(hits[..., None], tdata[FC.TARGETS].shape[:3]),
                    (FC.STATE, FC.TARGET, FC.TPOINT),
                )
            wdelta = {v: d[s] for v, d in wdeltas.items()}

            # compute contributions:
            gmodel.contribute_to_farm_wakes(
                algo, mdata, fdata, tdata, oi, wdelta, wmodel, pwake
            )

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
            selection = wake_targets.get(wname)
            for oi in range(n_turbines):
                if selection is None:
                    if oi > 0:
                        _contribute(wdeltas, oi, slice(oi))
                    if oi < n_turbines - 1:
                        _contribute(wdeltas, oi, slice(oi + 1, None))
                else:
                    bounds, hits = selection
                    start, stop = bounds[oi]
                    if start != stop:
                        targets = slice(start, stop)
                        mask = frame.farm_wake_target_mask(hits, oi, targets)
                        _contribute(wdeltas, oi, targets, mask)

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
