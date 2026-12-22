from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
from typing import TYPE_CHECKING, cast

from foxes.core import FarmDataModel, TData
import foxes.variables as FV
import foxes.constants as FC
from foxes.config import config

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData


class InitFarmData(FarmDataModel):
    """
    Sets basic turbine data and applies downwind order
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
        variables = [
            FV.X,
            FV.Y,
            FV.H,
            FV.D,
            FV.WD,
            FV.YAW,
            FV.ORDER,
        ]
        variables.extend(algo.wake_frame.output_farm_vars(algo))
        return variables

    def calculate(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, np.ndarray]:
        """
        The main model calculation.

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
        results
            The resulting data, keys: output variable str.
            Values with shape (n_states, n_turbines)

        """

        # prepare:
        n_states = fdata.n_states
        assert n_states is not None
        n_turbines = algo.n_turbines

        # initialize with farm order, will be corrected later:
        order: np.ndarray = np.zeros((n_states, n_turbines), dtype=config.dtype_int)
        order[:] = np.arange(n_turbines)[None, :]
        fdata.add(
            FV.ORDER,
            order,
            (FC.STATE, FC.TURBINE),
        )

        # add and set X, Y, H, D:
        fdata.add(
            FV.TXYH,
            np.zeros((n_states, n_turbines, 3), dtype=config.dtype_double),
            (FC.STATE, FC.TURBINE, FC.XYH),
        )
        fdata.add(
            FV.D,
            np.zeros((n_states, n_turbines), dtype=config.dtype_double),
            (FC.STATE, FC.TURBINE),
        )
        turbine_types = algo.farm_controller.turbine_types
        assert turbine_types is not None

        for ti, t in enumerate(algo.farm.turbines):
            if len(t.xy.shape) == 1:
                fdata[FV.TXYH][:, ti, :2] = t.xy[None, :]
            else:
                i0 = fdata.states_i0(counter=True)
                assert i0 is not None
                assert fdata.n_states is not None
                s = np.s_[i0 : i0 + fdata.n_states]
                fdata[FV.TXYH][:, ti, :2] = t.xy[s]

            H = t.H
            if H is None:
                H = turbine_types[ti].H
            fdata[FV.TXYH][:, ti, 2] = H

            D = t.D
            if D is None:
                D = turbine_types[ti].D
            fdata[FV.D][:, ti] = D

        # calc WD at rotor centres:
        svrs = algo.states.output_point_vars(algo)
        tdata = cast(TData, TData.from_points(points=fdata[FV.TXYH], variables=svrs))
        sres = algo.states.calculate(algo, mdata, fdata, tdata)
        fdata.add(
            FV.WD,
            sres[FV.WD][:, :, 0],
            (FC.STATE, FC.TURBINE),
        )
        fdata.add(
            FV.AMB_WD,
            fdata[FV.WD].copy(),
            (FC.STATE, FC.TURBINE),
        )
        # Retain hub inflow for consumers that need it after rotor averaging.
        for hub_var, source_var in ((FV.AMB_HUB_WS, FV.WS), (FV.AMB_HUB_WD, FV.WD)):
            if hub_var in fdata:
                fdata.add(
                    hub_var, sres[source_var][:, :, 0].copy(), (FC.STATE, FC.TURBINE)
                )
        del tdata, sres, svrs

        # calculate downwind order:
        frame = algo.wake_frame
        order = frame.calc_order(algo, mdata, fdata)
        ssel = np.broadcast_to(np.arange(n_states)[:, None], order.shape)

        # Reindex farm-order data without disturbing the frame's ordered fields.
        for data, already_ordered in (
            (fdata, ()),
            (mdata, frame.ordered_model_data_vars(algo)),
        ):
            for k in data.keys():
                if (
                    k not in [FV.X, FV.Y, FV.H]
                    and k not in already_ordered
                    and tuple(data.dims[k][:2]) == (FC.STATE, FC.TURBINE)
                    and np.any(data[k] != data[k][0, 0, None, None])
                ):
                    data[k][:] = data[k][ssel, order]

        # add derived data:
        for i, v in enumerate([FV.X, FV.Y, FV.H]):
            fdata.add(
                v,
                fdata[FV.TXYH][:, :, i],
                (FC.STATE, FC.TURBINE),
            )
        fdata.add(
            FV.YAW,
            fdata[FV.WD].copy(),
            (FC.STATE, FC.TURBINE),
        )
        fdata[FV.ORDER] = order

        return {v: fdata[v] for v in self.output_farm_vars(algo)}
