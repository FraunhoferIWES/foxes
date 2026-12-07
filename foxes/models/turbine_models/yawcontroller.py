from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
from foxes.config import config
import foxes.variables as FV
from foxes.core import TurbineModel
from foxes.utils import wd2uv, uv2wd, delta_wd
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from foxes.algorithms.sequential.sequential import Sequential
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData
    from foxes.core.model import LoadedData


class YawController(TurbineModel):
    """
    A demonstration Sequential yaw controller driven by ambient hub wind.

    The controller follows a running mean of ambient wind vectors at the rotor
    centre, subject to the configured misalignment threshold and yaw rate.
    """

    def __init__(
        self,
        max_yaw_rate: float = 0.3,
        max_yawm: float = 7.5,
        avg_time: float = 60,
    ) -> None:
        """
        Parameters
        ----------
        max_yaw_rate : float, optional
            Maximum yaw rate change in degrees per second (default: 0.3).
        max_yawm : float, optional
            Maximum yaw misalignment of turbine relative the running mean wind direction in degrees (default: 7.5).
        avg_time : float, optional
            Averaging time window in seconds for running mean wind direction (default: 60).
        """
        super().__init__()
        self._max_yaw_rate = max_yaw_rate
        self._max_yawm = max_yawm
        self._avg_time = avg_time
        self._targetyaw: np.ndarray | None = None
        self._windowstart: np.ndarray | None = None
        self._last_counter: np.ndarray | None = None

    def output_farm_vars(self, algo: Algorithm) -> list[str]:
        """Return yaw, yaw misalignment and the retained hub wind fields."""
        return [FV.YAW, FV.YAWM, FV.AMB_HUB_WS, FV.AMB_HUB_WD]

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """
        Initialize the controller before iterations start.

        Parameters
        ----------
        algo : foxes.algorithms.sequential.Sequential
            The sequential algorithm instance
        loaded_data
            Data that has already been loaded, to be extended by this function.
            Keys are "coords", a dict with entries `dim_name_str -> dim_array`;
            "data_vars", a dict with entries `name_str -> (dim_tuple, data_ndarray)`;
            and "extra_data", a dict with non-array additional data.
        force
            Overwrite existing data
        verbosity
            The verbosity level, 0 = silent

        Returns
        -------
        loaded_data
            The loaded data, containing keys "coords", "data_vars", and "extra_data".
            Keys are "coords", a dict with entries `dim_name_str -> dim_array`;
            "data_vars", a dict with entries `name_str -> (dim_tuple, data_ndarray)`;
            and "extra_data", a dict with non-array additional data.
        """
        prepare = force or not self.initialized
        loaded_data = super().initialize(
            algo, loaded_data=loaded_data, force=force, verbosity=verbosity
        )
        if not prepare:
            return loaded_data

        n_turbines = algo.n_turbines
        assert n_turbines is not None, "Missing n_turbines in algorithm"

        delta_t = np.asarray(algo.states.index()[1] - algo.states.index()[0])
        self._dt = delta_t.astype("timedelta64[s]").astype(float)
        self._n = int(self._avg_time / self._dt)  # number of time steps to consider
        self._targetyaw = np.full((n_turbines), np.nan, dtype=config.dtype_double)
        self._windowstart = np.zeros((n_turbines), dtype=config.dtype_int)
        self._last_counter = np.full(n_turbines, -1, dtype=config.dtype_int)
        return loaded_data

    def calculate(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        st_sel: slice | np.ndarray = slice(None),
    ) -> dict[str, np.ndarray]:
        """
        The main model calculation.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        st_sel: slice or array of bool
            The state-turbine selection,
            for shape: (n_turbines)

        Returns
        -------
        results
            The resulting data, keys: output variable str.
            Values
        """
        assert fdata.n_states == 1, (
            "This controller only runs with the Sequential algorithm."
        )

        # Advance each physical turbine once, even if the wake pass calls again.
        n_turbines = fdata.n_turbines
        assert n_turbines is not None
        t_sel_2d = np.zeros((fdata.n_states, n_turbines), dtype=np.bool_)
        t_sel_2d[st_sel] = True
        order = fdata[FV.ORDER][0]
        assert self._last_counter is not None
        counter = cast(Any, algo.states).counter
        t_sel = t_sel_2d[0] & (self._last_counter[order] != counter)
        if not np.any(t_sel):
            return {v: fdata[v] for v in self.output_farm_vars(algo)}
        self._last_counter[order[t_sel]] = counter

        fresults = cast("Sequential", algo).farm_results
        wd = fdata[FV.AMB_HUB_WD][0, :]
        ws = fdata[FV.AMB_HUB_WS][0, :]
        yaw = fdata[FV.YAW][0, :]
        yawm = fdata[FV.YAWM][0, :]

        # special case of first time step:
        if counter == 0:
            yawm[t_sel] = 0.0
            return {v: fdata[v] for v in self.output_farm_vars(algo)}

        # Respect waiting time for window average:
        lastyaw = fresults[FV.YAW].to_numpy()[counter - 1, order]
        assert self._windowstart is not None and self._targetyaw is not None
        wstart = self._windowstart[order]
        targetyaw = self._targetyaw[order]
        sel = t_sel & (counter < wstart + self._n - 1)
        if np.any(sel):
            yaw[sel] = lastyaw[sel]

        # compute setpoint from last n time steps:
        sel = t_sel & (counter == wstart + self._n - 1)
        if np.any(sel):
            turbines = order[sel]
            s = np.s_[counter - self._n + 1 : counter + 1]
            wd_hist = fresults[FV.AMB_HUB_WD].to_numpy()
            wd_hist = wd_hist[s, turbines]
            wd_hist[-1] = wd[sel]
            ws_hist = fresults[FV.AMB_HUB_WS].to_numpy()
            ws_hist = ws_hist[s, turbines]
            ws_hist[-1] = ws[sel]
            uv_hist = wd2uv(wd_hist, ws_hist)
            targets = uv2wd(np.mean(uv_hist, axis=0))
            del wd_hist, ws_hist, uv_hist, s

            # set new setpoint only if exceeding max yaw misalignment:
            sel2 = np.abs(delta_wd(lastyaw[sel], targets)) >= self._max_yawm
            if np.any(sel2):
                targetyaw[sel] = np.where(sel2, targets, targetyaw[sel])
            if np.any(~sel2):
                yaw[sel] = np.where(~sel2, lastyaw[sel], yaw[sel])
                wsel = wstart[sel]
                wstart[sel] = np.where(~sel2, wsel + 1, wsel)

        # run controller logic:
        sel = t_sel & (counter >= wstart + self._n - 1) & ~np.isnan(targetyaw)
        if np.any(sel):
            # prepare:
            yaw0 = lastyaw[sel]
            wd_target = targetyaw[sel]
            delyaw = delta_wd(yaw0, wd_target)  # misalignment towards target yaw
            maxyaw = self._max_yaw_rate * self._dt  # max yaw maneuver during time step

            # set new yaw:
            reached = maxyaw >= np.abs(delyaw)
            yaw[sel] = np.where(reached, wd_target, yaw0 + maxyaw * np.sign(delyaw))

            # reset window if target yaw is reached:
            if np.any(reached):
                wstart[sel] = np.where(reached, counter + 1, wstart[sel])

        yawm[t_sel] = delta_wd(wd[t_sel], yaw[t_sel])
        self._windowstart[order[t_sel]] = wstart[t_sel]
        self._targetyaw[order[t_sel]] = targetyaw[t_sel]

        return {v: fdata[v] for v in self.output_farm_vars(algo)}
