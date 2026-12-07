from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
import pandas as pd
from typing import TYPE_CHECKING, Any

from foxes.core import TurbineType
from foxes.utils import PandasFileHelper
from foxes.data import PCTCURVE, parse_Pct_file_name
from foxes.config import config, get_input_path
import foxes.constants as FC
import foxes.variables as FV

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData
    from foxes.core.model import LoadedData


class PCtFile(TurbineType):
    """
    Calculate power and ct by interpolating
    from power-ct-curve data file (or pandas DataFrame).
    """

    def __init__(
        self,
        data_source: str | pd.DataFrame,
        col_ws: str = "ws",
        col_P: str = "P",
        col_ct: str = "ct",
        rho: float | None = None,
        var_ws_ct: str = FV.REWS,
        var_ws_P: str = FV.REWS,
        pd_file_read_pars: dict[str, Any] = {},
        **parameters: Any,
    ) -> None:
        """
        Parameters
        ----------
        data_source
            The file path, static name, or data
        col_ws
            The wind speed column
        col_P
            The power column
        col_ct
            The ct column
        rho
            The air density for which the data is valid
            or None for no correction
        var_ws_ct
            The wind speed variable for ct lookup
        var_ws_P
            The wind speed variable for power lookup
        pd_file_read_pars
            Additional parameters for reading the pandas file
        parameters
            Additional parameters for TurbineType class
        """
        if not isinstance(data_source, pd.DataFrame):
            pars = parse_Pct_file_name(
                data_source, power_unit=parameters.get("P_unit", "kW")
            )
            pars.update(parameters)
        else:
            pars = parameters

        super().__init__(**pars)

        self.source = data_source
        self.col_ws = col_ws
        self.col_P = col_P
        self.col_ct = col_ct
        self.rho = rho
        self.WSCT = var_ws_ct
        self.WSP = var_ws_P
        self.rpars = pd_file_read_pars

    def __repr__(self) -> str:
        a = f"D={self.D}, H={self.H}, P_nominal={self.P_nominal}, P_unit={self.P_unit}, rho={self.rho}"
        a += f", var_ws_ct={self.WSCT}, var_ws_P={self.WSP}"
        return f"{type(self).__name__}({a})"

    def needs_rews2(self) -> bool:
        """
        Returns flag for requiring REWS2 variable

        Returns
        -------
        flag
            True if REWS2 is required

        """
        return self.WSCT == FV.REWS2 or self.WSP == FV.REWS2

    def needs_rews3(self) -> bool:
        """
        Returns flag for requiring REWS3 variable

        Returns
        -------
        flag
            True if REWS3 is required

        """
        return self.WSCT == FV.REWS3 or self.WSP == FV.REWS3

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
        return [FV.P, FV.CT]

    def _read_curve(
        self, algo: Algorithm, verbosity: int
    ) -> tuple[pd.DataFrame, float | None]:
        """Read the source and its rated power, if provided by the file format."""
        if isinstance(self.source, pd.DataFrame):
            return self.source, None

        fpath = get_input_path(self.source)
        if not fpath.is_file():
            static_path = algo.dbook.get_file_path(
                PCTCURVE, self.source, check_raw=False
            )
            if static_path is None:
                raise FileNotFoundError(
                    f"Curve file '{self.source}' not found in context '{PCTCURVE}'"
                )
            fpath = static_path
        if verbosity > 0:
            print(f"Turbine type '{self.name}': Reading file", fpath)
        return PandasFileHelper.read_file(fpath, **self.rpars), None

    def load_data(
        self,
        algo: Algorithm,
        loaded_data: LoadedData,
        force: bool = False,
        verbosity: int = 0,
    ) -> None:
        """
        Load the static power and thrust curves.

        Parameters
        ----------
        algo
            The calculation algorithm
        loaded_data
            Data that has already been loaded, to be extended by this function.
            Keys are "coords", a dict with entries `dim_name_str -> dim_array`;
            "data_vars", a dict with entries `name_str -> (dim_tuple, data_ndarray)`;
            and "extra_data", a dict with non-array additional data.
        force
            Flag to force reloading of data
        verbosity
            The verbosity level, 0 = silent

        """
        super().load_data(algo, loaded_data, force=force, verbosity=verbosity)
        data, nominal = self._read_curve(algo, verbosity)

        # Store each static curve once; smoothing can change either speed axis.
        columns = [self.col_ws, self.col_P, self.col_ct]
        curve = data[columns].astype(config.dtype_double).sort_values(self.col_ws)
        if curve.empty or not np.isfinite(curve.to_numpy()).all():
            raise ValueError(f"Turbine type '{self.name}': Expected finite curve data")
        if curve[self.col_ws].duplicated().any():
            raise ValueError(
                f"Turbine type '{self.name}': Duplicate wind speeds in curve data"
            )
        self._ws_P = self._ws_ct = curve[self.col_ws].to_numpy()
        self.data_P = curve[self.col_P].to_numpy()
        self.data_ct = curve[self.col_ct].to_numpy()
        if self._P_nominal is None:
            self._inferred_P_nominal = (
                float(np.max(self.data_P)) if nominal is None else nominal
            )

    def modify_cutin(
        self,
        modify_ct: bool,
        modify_P: bool,
        steps: int = 20,
        iterations: int = 100,
        a: float = 0.55,
        b: float = 0.55,
        *,
        loaded_data: LoadedData | None = None,
    ) -> None:
        """
        Smooth the selected curves below their respective cut-in speeds.

        Parameters
        ----------
        modify_ct
            Flag for modification of the ct curve
        modify_P
            Flag for modification of the power curve
        steps
            The number of wind speed steps between 0 and
            the cutin wind speed
        iterations
            The number of iterations
        a
            Coefficient for iterative mixing
        b
            Coefficient for iterative mixing
        loaded_data
            Destination for algorithm-owned curves. If omitted, update this model.

        """
        if modify_ct:
            ws, values = self._smooth_cutin(
                self._ws_ct, self.data_ct, 1e-5, steps, iterations, a
            )
            if loaded_data is None:
                self._ws_ct, self.data_ct = ws, values
            else:
                self._store_cutin(loaded_data, FV.CT, ws, values)

        if modify_P:
            threshold = 100.0 / FC.P_UNITS[self.P_unit]
            ws, values = self._smooth_cutin(
                self._ws_P, self.data_P, threshold, steps, iterations, b
            )
            if loaded_data is None:
                self._ws_P, self.data_P = ws, values
            else:
                self._store_cutin(loaded_data, FV.P, ws, values)

    def calculate(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        st_sel: slice | np.ndarray = slice(None),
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
        st_sel
            The state-turbine selection,
            shape: (n_states, n_turbines)

        Returns
        -------
        results
            The resulting data, keys: output variable str.
            Values

        """
        self.ensure_output_vars(algo, fdata)
        rews2 = fdata[self.WSCT][st_sel]
        rews3 = fdata[self.WSP][st_sel]

        # compute air density and yaw misalignment corrections:
        corrects_rho = (
            FV.RHO in fdata
            and self.rho is not None
            and (self.rho_corr_P is not None or self.rho_corr_ct is not None)
        )
        corrects_yawm = FV.YAWM in fdata and (
            self.yawm_corr_P is not None or self.yawm_corr_ct is not None
        )
        rews3, rews2, factor_P, factor_ct = self.get_rho_yawm_corrections(
            rews_P=rews3,
            rews_ct=rews2,
            rho=fdata[FV.RHO][st_sel] if corrects_rho else None,
            rho_ref=self.rho,
            yawm=fdata[FV.YAWM][st_sel] if corrects_yawm else None,
        )

        # Use the algorithm's smoothed curves only when supplied.
        out = {FV.P: fdata[FV.P], FV.CT: fdata[FV.CT]}
        for target, rews, factor, ws, values in (
            (FV.P, rews3, factor_P, self._ws_P, self.data_P),
            (FV.CT, rews2, factor_ct, self._ws_ct, self.data_ct),
        ):
            name = self.var(f"cutin_{target}")
            out[target][st_sel] = factor * np.interp(
                rews,
                mdata.get(f"{name}_ws", ws),
                mdata.get(name, values),
                left=0.0,
                right=0.0,
            )

        return out

    def finalize(self, algo: Algorithm, verbosity: int = 0) -> None:
        if self.initialized:
            super().finalize(algo, verbosity=verbosity)
            del self._ws_P, self._ws_ct, self.data_P, self.data_ct
