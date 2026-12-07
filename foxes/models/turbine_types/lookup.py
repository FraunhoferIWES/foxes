from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
import pandas as pd
from typing import TYPE_CHECKING, Any

from foxes.core import TurbineType
from foxes.config import get_input_path
from foxes.data import PCTCURVE, parse_Pct_file_name
from foxes.models.turbine_models import LookupTable
import foxes.variables as FV

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData
    from foxes.core.model import LoadedData, Model


class FromLookupTable(TurbineType):
    """
    Calculate power and ct by interpolating
    by using a lookup-table
    """

    def __init__(
        self,
        data_source: str | pd.DataFrame,
        input_vars: list[str],
        varmap: dict[str, str] = {},
        lookup_pars: dict[str, Any] = {},
        rho: float | None = None,
        var_ws_ct: str = FV.REWS,
        var_ws_P: str = FV.REWS,
        pd_file_read_pars: dict[str, Any] = {},
        interpn_args: dict[str, Any] = {},
        **parameters: Any,
    ) -> None:
        """
        Parameters
        ----------
        data_source
            The file path, static name, or data
        input_vars
            The foxes input variables
        varmap
            Mapping from foxes variable names
            to column names in the data_source
        lookup_pars
            Additional parameters for the LookupTable model
        rho
            The air density for which the data is valid
            or None for no correction
        var_ws_ct
            The wind speed variable for ct lookup
        var_ws_P
            The wind speed variable for power lookup
        pd_file_read_pars
            Parameters for pandas file reading
        interpn_args
            Parameters for scipy intern or interp1d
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
        self.rho = rho
        self.WSCT = var_ws_ct
        self.WSP = var_ws_P

        if FV.REWS not in input_vars or len(
            set(input_vars).intersection([FV.WS, FV.REWS2, FV.REWS3])
        ):
            raise KeyError(
                f"Turbine type '{self.name}': Expecting '{FV.REWS}' as wind speed variable in inputv_vars, got {input_vars}"
            )

        iargs = dict(bounds_error=False, fill_value=0)
        iargs.update(interpn_args)
        options = dict(lookup_pars)
        options["pd_file_read_pars"] = {
            **options.get("pd_file_read_pars", {}),
            **pd_file_read_pars,
        }
        self._lookup = LookupTable(
            data_source=data_source,
            input_vars=input_vars,
            output_vars=[FV.P, FV.CT],
            varmap=varmap,
            interpn_args=iargs,
            **options,
        )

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

    def sub_models(self) -> list[Model]:
        """
        List of all sub-models

        Returns
        -------
        smdls
            All sub models

        """
        return [self._lookup]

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

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """
        Initializes the model.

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

        Returns
        -------
        loaded_data
            The loaded data, containing keys "coords", "data_vars", and "extra_data".
            Keys are "coords", a dict with entries `dim_name_str -> dim_array`;
            "data_vars", a dict with entries `name_str -> (dim_tuple, data_ndarray)`;
            and "extra_data", a dict with non-array additional data.

        """
        # Resolve static names before the lookup submodel reads the curve.
        if (force or not self.initialized) and not isinstance(
            self.source, pd.DataFrame
        ):
            path = get_input_path(self.source)
            if not path.is_file():
                static_path = algo.dbook.get_file_path(
                    PCTCURVE, self.source, check_raw=False, errors=False
                )
                if static_path is None:
                    raise FileNotFoundError(
                        f"Turbine type '{self.name}': Lookup table '{self.source}' not found"
                    )
                path = static_path
            self._lookup.data_source = str(path)

        reloading = force or not self.initialized
        loaded_data = super().initialize(
            algo, loaded_data=loaded_data, force=force, verbosity=verbosity
        )
        if reloading and self._P_nominal is None:
            ldata = self._lookup._data
            assert ldata is not None, "Lookup table data not initialized"
            self._inferred_P_nominal = float(np.max(ldata[FV.P].to_numpy()))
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
            Power and the thrust coefficient, evaluated at their respective speeds.

        """
        # Keep corrections local to the selected lookup coordinates.
        corrects_rho = (
            FV.RHO in fdata
            and self.rho is not None
            and (self.rho_corr_P is not None or self.rho_corr_ct is not None)
        )
        corrects_yawm = FV.YAWM in fdata and (
            self.yawm_corr_P is not None or self.yawm_corr_ct is not None
        )
        rews_P = fdata[self.WSP][st_sel]
        rews_ct = rews_P if self.WSCT == self.WSP else fdata[self.WSCT][st_sel]
        rews_P, rews_ct, factor_P, factor_ct = self.get_rho_yawm_corrections(
            rews_P,
            rews_ct,
            rho=fdata[FV.RHO][st_sel] if corrects_rho else None,
            rho_ref=self.rho,
            yawm=fdata[FV.YAWM][st_sel] if corrects_yawm else None,
        )

        # Interpolate each output only at its own effective speed.
        if rews_P is rews_ct or np.array_equal(rews_P, rews_ct, equal_nan=True):
            out = self._lookup.calculate(
                algo, mdata, fdata, st_sel, selected_inputs={FV.REWS: rews_P}
            )
        else:
            out = {}
            for target, rews in ((FV.P, rews_P), (FV.CT, rews_ct)):
                out.update(
                    self._lookup.calculate(
                        algo,
                        mdata,
                        fdata,
                        st_sel,
                        selected_inputs={FV.REWS: rews},
                        output_vars=[target],
                    )
                )
        if isinstance(factor_P, np.ndarray):
            out[FV.P][st_sel] *= factor_P
        if isinstance(factor_ct, np.ndarray):
            out[FV.CT][st_sel] *= factor_ct

        return out
