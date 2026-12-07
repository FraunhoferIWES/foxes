from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, cast

from foxes.config import config
from foxes.utils import wd2uv, uv2wd, new_instance

import foxes.variables as FV
import foxes.constants as FC

from .data import TData
from .farm_data_model import FarmDataModel

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData


class RotorModel(FarmDataModel):
    """
    Abstract base class of rotor models.

    Rotor models calculate ambient farm data from
    states, and provide rotor points and weights
    for the calculation of rotor effective quantities.
    """

    def __init__(self, calc_vars: list[str] | None = None) -> None:
        """
        Parameters
        ----------
        calc_vars
            The variables calculated by the model. Their ambients are added
            automatically.
        """
        super().__init__()
        self.calc_vars = None if calc_vars is None else list(calc_vars)

    @abstractmethod
    def input_variables(self) -> list[str]:
        """
        Return the input variables required by the model.

        Returns
        -------
        input_vars
            The input variable names.

        """
        pass

    def output_farm_vars(self, algo: Algorithm) -> list[str]:
        """
        Return the variables modified by the model.

        Parameters
        ----------
        algo
            The calculation algorithm.

        Returns
        -------
        output_vars
            The output variable names.

        """
        if self.calc_vars is None:
            states = algo.states
            farm_controller = algo.farm_controller
            calc_vars: list[str]
            vrs = states.output_point_vars(algo)
            assert FV.WEIGHT not in vrs, (
                f"Rotor '{self.name}': States '{states.name}' output_point_vars contain '{FV.WEIGHT}', please remove"
            )

            if FV.WS in vrs:
                calc_vars = [FV.REWS] + [v for v in vrs if v != FV.WS]
            else:
                calc_vars = list(vrs)

            if farm_controller.needs_rews2() and FV.REWS2 not in calc_vars:
                calc_vars.append(FV.REWS2)
            if farm_controller.needs_rews3() and FV.REWS3 not in calc_vars:
                calc_vars.append(FV.REWS3)

            calc_vars = sorted(calc_vars)
        else:
            calc_vars = list(self.calc_vars)

        input_vars = self.input_variables()
        calc_vars = [v for v in calc_vars if v not in input_vars]

        if FV.WEIGHT not in calc_vars:
            calc_vars.append(FV.WEIGHT)

        return calc_vars

    @abstractmethod
    def n_rotor_points(self) -> int:
        """
        Return the number of rotor points.

        Returns
        -------
        n_rpoints
            The number of rotor points.

        """
        pass

    @abstractmethod
    def rotor_point_weights(self) -> np.ndarray:
        """
        Return the weights of the rotor points.

        Returns
        -------
        weights
            The rotor-point weights, which sum to one and have shape
            ``(n_rpoints,)``.

        """
        pass

    @abstractmethod
    def design_points(self) -> np.ndarray:
        """
        Return the rotor-model design points.

        Design points are formulated in rotor-plane ``(x, y, z)`` coordinates in
        the rotor frame, such that ``(0, 0, 0)`` is the center point,
        ``(1, 0, 0)`` is the point radius times ``n_rotor_axis``,
        ``(0, 1, 0)`` is the point radius times ``n_rotor_side``, and
        ``(0, 0, 1)`` is the point radius times ``n_rotor_up``.

        Returns
        -------
        dpoints
            The design points with shape ``(n_points, 3)``.

        """
        pass

    def get_rotor_points(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int | None = None,
    ) -> np.ndarray:
        """
        Calculate rotor points from design points.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The model data.
        fdata
            The farm data.
        downwind_index
            Select one turbine in downwind order. ``None`` selects all turbines.

        Returns
        -------
        points
            Rotor points with shape ``(n_states, n_turbines, n_rpoints, 3)`` or
            ``(n_states, 1, n_rpoints, 3)`` for a selected turbine.

        """

        # Slice before building the basis or allocating any rotor-point arrays.
        sel = np.s_[:] if downwind_index is None else np.s_[:, [downwind_index]]
        yaw = fdata[FV.YAW][sel]
        rax = np.zeros((*yaw.shape, 3, 3), dtype=config.dtype_double)
        rax[..., 0, :2] = wd2uv(yaw, axis=-1)
        rax[..., 1, 0] = -rax[..., 0, 1]
        rax[..., 1, 1] = rax[..., 0, 0]
        rax[..., 2, 2] = 1

        # Scale and translate in place to avoid a second full coordinate array.
        points = np.empty(
            (*yaw.shape, self.n_rotor_points(), 3), dtype=config.dtype_double
        )
        np.einsum("stad,pa->stpd", rax, self.design_points(), out=points)
        points *= 0.5 * fdata[FV.D][sel][..., None, None]
        points += fdata[FV.TXYH][sel][:, :, None, :]

        return points

    def _set_res(
        self,
        fdata: FData,
        v: str,
        res: np.ndarray,
        downwind_index: int | None,
    ) -> None:
        """
        Helper function for results setting
        """
        if downwind_index is None:
            fdata[v] = np.broadcast_to(res, (fdata.n_states, fdata.n_turbines)).copy()
        else:
            if not fdata[v].flags.writeable:
                fdata[v] = fdata[v].copy()
            source_index = 0 if res.shape[1] == 1 else downwind_index
            fdata[v][:, downwind_index] = res[:, source_index]

    def eval_rpoint_results(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        rpoint_weights: np.ndarray,
        downwind_index: int | None = None,
        copy_to_ambient: bool = False,
        set_wd: bool = False,
    ) -> None:
        """
        Evaluate rotor-point results.

        Modify all turbines, or one turbine per state when ``downwind_index``
        is given. The latter case requires a singleton target axis.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The model data.
        fdata
            The farm data.
        tdata
            The target-point data.
        rpoint_weights
            The rotor-point weights with shape ``(n_rpoints,)``.
        downwind_index
            The index in the downwind order.
        copy_to_ambient
            Copy the updated results to ambient variables, leaving unselected
            turbines unchanged.
        set_wd
            If ``True``, the wind direction is updated.

        Notes
        -----
        Reverse flow contributes signed axial moments. Negative aggregate
        moments are clipped to zero before taking the corresponding root.
        """
        # Resolve requested fields locally so running models remain read-only.
        calc_vars = [v for v in self.output_farm_vars(algo) if set_wd or v != FV.WD]
        calc_vars.extend(
            v for v in (FV.REWS2, FV.REWS3) if v in fdata and v not in calc_vars
        )

        # Evaluate wind-vector outputs before projecting onto the yaw direction.
        vector_vars = set(calc_vars).intersection((FV.WS, FV.WD, FV.YAW))
        rews_vars = set(calc_vars).intersection((FV.REWS, FV.REWS2, FV.REWS3))
        if vector_vars:
            uvp = wd2uv(tdata[FV.WD], tdata[FV.WS], axis=-1)
            uv = np.einsum("stpd,p->std", uvp, rpoint_weights)
            del uvp
            if FV.WS in vector_vars:
                self._set_res(fdata, FV.WS, np.linalg.norm(uv, axis=-1), downwind_index)
            for v in vector_vars.intersection((FV.WD, FV.YAW)):
                self._set_res(fdata, v, uv2wd(uv, axis=-1), downwind_index)

        if rews_vars:
            # Project directly without materializing a two-component point field.
            yaw = fdata[FV.YAW]
            if downwind_index is not None:
                yaw = yaw[:, downwind_index, None]
            dtype = np.result_type(tdata[FV.WD], tdata[FV.WS], yaw, np.float32)
            wsp = np.subtract(tdata[FV.WD], yaw[..., None], dtype=dtype)
            np.deg2rad(wsp, out=wsp)
            np.cos(wsp, out=wsp)
            wsp *= tdata[FV.WS]
            for v in (FV.REWS, FV.REWS2, FV.REWS3):
                if v not in rews_vars:
                    continue
                if v == FV.REWS2:
                    moment = np.abs(wsp)
                    moment *= wsp
                else:
                    if v == FV.REWS3:
                        np.power(wsp, 3, out=wsp)
                    moment = wsp
                res = np.einsum("stp,p->st", moment, rpoint_weights)
                del moment
                np.maximum(res, 0.0, out=res)
                if v == FV.REWS2:
                    np.sqrt(res, out=res)
                elif v == FV.REWS3:
                    np.cbrt(res, out=res)
                self._set_res(fdata, v, res, downwind_index)

        # Average scalar fields and copy only the evaluated ambient columns.
        for v in calc_vars:
            if (
                v not in vector_vars
                and v not in rews_vars
                and (fdata[v].shape[1] > 1 or downwind_index in (None, 0))
            ):
                res = np.einsum("stp,p->st", tdata[v], rpoint_weights)
                self._set_res(fdata, v, res, downwind_index)
            if copy_to_ambient and v in FV.var2amb:
                amb = FV.var2amb[v]
                if downwind_index is None:
                    fdata.add(amb, fdata[v].copy(), fdata.dims[v])
                else:
                    if amb not in fdata:
                        fdata.add(amb, np.full_like(fdata[v], np.nan), fdata.dims[v])
                    self._set_res(fdata, amb, fdata[v], downwind_index)

    def calculate(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        rpoints: np.ndarray | None = None,
        rpoint_weights: np.ndarray | None = None,
        store: bool = False,
        downwind_index: int | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Calculate ambient rotor-effective results.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The model data.
        fdata
            The farm data.
        rpoints
            The rotor points, or ``None`` for automatic selection for this rotor.
            Shape is ``(n_states, n_turbines, n_rpoints, 3)``.
        rpoint_weights
            The rotor-point weights, or ``None`` for automatic selection for this
            rotor. Shape is ``(n_rpoints,)``.
        store
            Store ambient rotor-point results in the chunk store. If
            ``downwind_index`` is given, update only that turbine's cached data.
        downwind_index
            Only compute for the selected index in the downwind order.

        Returns
        -------
        results
            A dictionary of results keyed by variable name. Values are NumPy
            arrays with shape ``(n_states, n_turbines)``.

        """
        self.ensure_output_vars(algo, fdata)

        # Reuse explicit or loaded coordinates without evaluating the fallback.
        if rpoints is None and FC.ROTOR_POINTS in mdata:
            rpoints = mdata[FC.ROTOR_POINTS]
        if rpoints is None:
            rpoints = self.get_rotor_points(algo, mdata, fdata, downwind_index)
        elif downwind_index is not None:
            rpoints = rpoints[:, downwind_index, None]
        if rpoint_weights is None:
            rpoint_weights = (
                mdata[FC.TWEIGHTS]
                if FC.TWEIGHTS in mdata
                else self.rotor_point_weights()
            )
        assert isinstance(rpoint_weights, np.ndarray)
        if store and downwind_index is None:
            algo.add_to_chunk_store(
                FC.ROTOR_WEIGHTS,
                rpoint_weights,
                dims=(FC.ROTOR_POINT,),
                mdata=mdata,
            )

        tdata = cast(TData, TData.from_tpoints(rpoints, rpoint_weights))
        states = algo.states
        svars = states.output_point_vars(algo)
        for v in svars:
            tdata.add(
                v,
                data=np.full_like(rpoints[..., 0], np.nan),
                dims=(FC.STATE, FC.TARGET, FC.TPOINT),
            )

        sres = states.calculate(algo, mdata, fdata, tdata)
        tdata.update(sres)
        if FV.WEIGHT not in tdata:
            raise KeyError(
                f"Rotor '{self.name}': States '{states.name}' failed to provide '{FV.WEIGHT}' in tdata"
            )

        if store:
            # Keep the turbine axis to match the single-turbine state results.
            s = None if downwind_index is None else np.s_[:, [downwind_index], ...]
            algo.add_to_chunk_store(
                FC.ROTOR_POINTS,
                rpoints,
                dims=(FC.STATE, FC.TURBINE, FC.ROTOR_POINT, FC.XYH),
                mdata=mdata,
                subset=s,
            )
            algo.add_to_chunk_store(
                FC.AMB_ROTOR_RES,
                sres,
                dims=(FC.STATE, FC.TURBINE, FC.ROTOR_POINT),
                mdata=mdata,
                subset=s,
            )
            if downwind_index is None or (
                (weight_res := algo.get_from_chunk_store(FC.WEIGHT_RES, mdata=mdata))
                is not None
                and weight_res.shape[1] > 1
            ):
                algo.add_to_chunk_store(
                    FC.WEIGHT_RES,
                    tdata[FV.WEIGHT],
                    dims=(FC.STATE, FC.TURBINE, FC.ROTOR_POINT),
                    mdata=mdata,
                    subset=s,
                )

        self.eval_rpoint_results(
            algo,
            mdata,
            fdata,
            tdata,
            rpoint_weights,
            downwind_index,
            copy_to_ambient=True,
        )

        return {v: fdata[v] for v in self.output_farm_vars(algo)}

    @classmethod
    def new(cls, rmodel_type: str, *args: Any, **kwargs: Any) -> RotorModel:
        """
        Run-time rotor model factory.

        Parameters
        ----------
        rmodel_type
            The selected derived class name
        args
            Additional parameters for constructor
        kwargs
            Additional parameters for constructor

        """
        return cast(RotorModel, new_instance(cls, rmodel_type, *args, **kwargs))
