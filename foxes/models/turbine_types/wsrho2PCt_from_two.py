from __future__ import annotations
# mypy: disable-error-code=override

from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

from foxes.core import TurbineType
from foxes.utils import PandasFileHelper
from foxes.data import PCTCURVE, parse_Pct_two_files
from foxes.config import config, get_input_path
import foxes.variables as FV

from ._interpolation import _prepare_2d_interpolator

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData
    from foxes.core.model import LoadedData


class WsRho2PCtFromTwo(TurbineType):
    """
    Calculate air density dependent power
    and ct values, as given by two individual
    files.

    The structure of each file is:
    ws,1.225,0.950,0.975,...,1.275

    The first column represents wind speed in m/s
    and the subsequent columns are air density values
    (not neccessarily in order).
    """

    def __init__(
        self,
        data_source_P: str | pd.DataFrame,
        data_source_ct: str | pd.DataFrame,
        var_ws_ct: str = FV.REWS,
        var_ws_P: str = FV.REWS,
        pd_file_read_pars_P: dict[str, Any] | None = None,
        pd_file_read_pars_ct: dict[str, Any] | None = None,
        interpn_pars_P: dict[str, Any] | None = None,
        interpn_pars_ct: dict[str, Any] | None = None,
        **parameters: Any,
    ) -> None:
        """
        Parameters
        ----------
        data_source_P
            The file path for the power curve, static name, or data
        data_source_ct
            The file path for the ct curve, static name, or data
        var_ws_ct
            The wind speed variable for ct lookup and its wind speed bounds
        var_ws_P
            The wind speed variable for power lookup
        pd_file_read_pars_P
            Parameters for pandas power file reading
        pd_file_read_pars_ct
            Parameters for pandas ct file reading
        interpn_pars_P
            Parameters for scipy.interpolate.interpn
        interpn_pars_ct
            Parameters for scipy.interpolate.interpn
        parameters
            Additional parameters for TurbineType class
        """
        pars = parse_Pct_two_files(
            None if isinstance(data_source_P, pd.DataFrame) else data_source_P,
            None if isinstance(data_source_ct, pd.DataFrame) else data_source_ct,
            power_unit=parameters.get("P_unit", "kW"),
            parameters=parameters,
        )
        for option in ("rho_corr_P", "rho_corr_ct"):
            if pars.pop(option, None) is not None:
                raise ValueError(f"WsRho2PCtFromTwo does not support '{option}'")
        super().__init__(rho_corr_P=None, rho_corr_ct=None, **pars)

        self.source_P = data_source_P
        self.source_ct = data_source_ct
        self.WSCT = var_ws_ct
        self.WSP = var_ws_P
        self.rpars_P = {} if pd_file_read_pars_P is None else pd_file_read_pars_P
        self.rpars_ct = {} if pd_file_read_pars_ct is None else pd_file_read_pars_ct
        defaults = dict(method="linear", bounds_error=True, fill_value=0.0)
        self.ipars_P = defaults.copy() if interpn_pars_P is None else interpn_pars_P
        self.ipars_ct = defaults.copy() if interpn_pars_ct is None else interpn_pars_ct

        self._P: np.ndarray | None = None
        self._ct: np.ndarray | None = None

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

    def load_data(
        self,
        algo: Algorithm,
        loaded_data: LoadedData,
        force: bool = False,
        verbosity: int = 0,
    ) -> None:
        """
        Load and/or create all model data that is subject to chunking.

        Such data should not be stored under self, for memory reasons. The
        data returned here will automatically be chunked and then provided
        as part of the mdata object during calculations.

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
            Overwrite existing data
        verbosity
            The verbosity level, 0 = silent

        """
        # read power curve:
        if isinstance(self.source_P, pd.DataFrame):
            data = self.source_P
        else:
            fpath = get_input_path(self.source_P)
            if not fpath.is_file():
                fpath2 = algo.dbook.get_file_path(
                    PCTCURVE, self.source_P, check_raw=False
                )
                if fpath2 is None:
                    raise FileNotFoundError(
                        f"Power curve file '{self.source_P}' not found in context '{PCTCURVE}'"
                    )
                fpath = fpath2
            pars = {"index_col": 0}
            pars.update(self.rpars_P)
            data = PandasFileHelper.read_file(fpath, **pars)

        data = (
            data.set_axis(data.index.astype(config.dtype_double))
            .set_axis(data.columns.astype(config.dtype_double), axis=1)
            .sort_index()
            .sort_index(axis=1)
        )
        self._ws_P = data.index.to_numpy()
        self._rho_P = data.columns.to_numpy()
        self._P = data.to_numpy(config.dtype_double)

        # read ct curve:
        if isinstance(self.source_ct, pd.DataFrame):
            data = self.source_ct
        else:
            fpath = get_input_path(self.source_ct)
            if not fpath.is_file():
                fpath2 = algo.dbook.get_file_path(
                    PCTCURVE, self.source_ct, check_raw=False
                )
                if fpath2 is None:
                    raise FileNotFoundError(
                        f"Ct curve file '{self.source_ct}' not found in context '{PCTCURVE}'"
                    )
                fpath = fpath2
            pars = {"index_col": 0}
            pars.update(self.rpars_ct)
            data = PandasFileHelper.read_file(fpath, **pars)

        data = (
            data.set_axis(data.index.astype(config.dtype_double))
            .set_axis(data.columns.astype(config.dtype_double), axis=1)
            .sort_index()
            .sort_index(axis=1)
        )
        self._ws_ct = data.index.to_numpy()
        self._rho_ct = data.columns.to_numpy()
        self._ct = data.to_numpy(config.dtype_double)

        # Validate the tables and prepare reusable interpolators.
        assert self._P is not None and self._ct is not None
        interpolators: list[Callable[[np.ndarray], np.ndarray]] = []
        for target, ws, rho, values, options in (
            (FV.P, self._ws_P, self._rho_P, self._P, self.ipars_P),
            (FV.CT, self._ws_ct, self._rho_ct, self._ct, self.ipars_ct),
        ):
            if not values.size or not all(
                np.isfinite(a).all() for a in (ws, rho, values)
            ):
                raise ValueError(f"{self.name}: Expected finite {target} table data")
            if np.any(np.diff(ws) <= 0) or np.any(np.diff(rho) <= 0):
                raise ValueError(
                    f"{self.name}: Duplicate coordinates in {target} table"
                )
            interpolators.append(_prepare_2d_interpolator(ws, rho, values, **options))
        self._interp_P, self._interp_ct = interpolators

        if self._P_nominal is None:
            self._inferred_P_nominal = float(np.max(self._P))
        super().load_data(algo, loaded_data, force=force, verbosity=verbosity)

    def _bounds_info(self, target: str, qts: np.ndarray) -> None:
        """Helper function for printing bounds info"""

        print(f"\nBOUNDS INFO FOR TARGET {target}")
        WS = self.WSP if target == FV.P else self.WSCT
        ws = self._ws_P if target == FV.P else self._ws_ct
        rho = self._rho_P if target == FV.P else self._rho_ct
        print(f"  {WS}: min = {np.min(ws):.4f}, max = {np.max(ws):.4f}")
        print(f"  {FV.RHO}: min = {np.min(rho):.4f}, max = {np.max(rho):.4f}")

        print(f"DATA INFO FOR TARGET {target}")
        ws = qts[:, 0]
        rho = qts[:, 1]
        print(f"  {WS}: min = {np.min(ws):.4f}, max = {np.max(ws):.4f}")
        print(f"  {FV.RHO}: min = {np.min(rho):.4f}, max = {np.max(rho):.4f}")
        print()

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
        # Correct the selected lookup speeds before checking table support.
        self.ensure_output_vars(algo, fdata)
        assert self._P is not None and self._ct is not None
        rho = fdata[FV.RHO][st_sel]
        rews_P, rews_ct, factor_P, factor_ct = self.get_rho_yawm_corrections(
            fdata[self.WSP][st_sel],
            fdata[self.WSCT][st_sel],
            yawm=fdata[FV.YAWM][st_sel] if FV.YAWM in fdata else None,
        )

        # Speeds outside either curve give zero; density uses the SciPy options.
        for target, rews, factor, ws_grid, interpolate in (
            (FV.P, rews_P, factor_P, self._ws_P, self._interp_P),
            (FV.CT, rews_ct, factor_ct, self._ws_ct, self._interp_ct),
        ):
            inside = (rews >= ws_grid[0]) & (rews <= ws_grid[-1])
            values = np.zeros(rews.shape, dtype=config.dtype_double)
            values[np.isnan(rews) | (inside & np.isnan(rho))] = np.nan
            inside &= ~np.isnan(rho)
            if np.any(inside):
                queries = np.column_stack((rews[inside], rho[inside]))
                correction = (
                    factor[inside] if isinstance(factor, np.ndarray) else factor
                )
                try:
                    values[inside] = correction * interpolate(queries)
                except ValueError:
                    self._bounds_info(target, queries)
                    raise
            fdata[target][st_sel] = values

        return {v: fdata[v] for v in self.output_farm_vars(algo)}

    def finalize(self, algo: Algorithm, verbosity: int = 0) -> None:
        """
        Finalizes the model.

        Parameters
        ----------
        algo
            The calculation algorithm
        verbosity
            The verbosity level

        """
        if self.initialized:
            super().finalize(algo, verbosity)
            del self._ws_P, self._rho_P, self._ws_ct, self._rho_ct
            del self._interp_P, self._interp_ct
            self._P = None
            self._ct = None
