from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
import pandas as pd
import xarray as xr
from typing import TYPE_CHECKING, Any, cast

from foxes.core import TurbineModel
from foxes.utils import PandasFileHelper
from foxes.config import config, get_input_path
import foxes.constants as FC

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData
    from foxes.core.model import LoadedData


class LookupTable(TurbineModel):
    """
    Calculates the data by interpolation of
    lookup-table data
    """

    def __init__(
        self,
        data_source: str | pd.DataFrame,
        input_vars: list[str],
        output_vars: list[str],
        varmap: dict[str, str] = {},
        pd_file_read_pars: dict[str, Any] = {},
        xr_interp_args: dict[str, Any] = {},
        interpn_args: dict[str, Any] = {},
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        data_source
            The lookup-table data
        input_vars
            The foxes input variables
        output_vars
            The foxes output variables
        varmap
            Mapping from foxes variable names
            to column names in the data_source
        pd_file_read_pars
            Parameters for pandas file reading
        xr_interp_args
            Parameters for xarray interpolation method
        interpn_args
            Parameters for scipy intern or interp1d
        kwargs
            Additional parameters, added as default
            values if not in data
        """
        super().__init__()

        self.data_source = data_source
        self.input_vars = input_vars
        self.output_vars = output_vars
        self.varmap = varmap

        self._rpars = pd_file_read_pars
        self._xargs = xr_interp_args
        self._iargs = interpn_args
        self._data: xr.Dataset | None = None

        for v, d in kwargs.items():
            if v not in input_vars:
                raise KeyError(
                    f"{self.name}: Default input parameter '{v}' not in list of inputs {input_vars}"
                )
            setattr(self, v, d)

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
        return self.output_vars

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
        if force or self._data is None:
            if isinstance(self.data_source, pd.DataFrame):
                data = self.data_source
            else:
                fpath = get_input_path(self.data_source)
                if verbosity > 0:
                    print(f"{self.name}: Reading file {fpath}")
                data = PandasFileHelper.read_file(fpath, **self._rpars)

            if verbosity > 0:
                print(f"{self.name}: Preparing interpolation data")
            if len(self.varmap):
                data = data.rename(columns={c: v for v, c in self.varmap.items()})
            columns = self.input_vars + self.output_vars
            data = (
                data[columns].astype(config.dtype_double).sort_values(self.input_vars)
            )
            if not np.isfinite(data[self.input_vars].to_numpy()).all():
                raise ValueError(f"{self.name}: Expected finite lookup coordinates")
            if not np.isfinite(data[self.output_vars].to_numpy()).all():
                raise ValueError(f"{self.name}: Expected finite lookup outputs")
            if data.duplicated(self.input_vars).any():
                raise ValueError(f"{self.name}: Duplicate coordinates in lookup table")
            coords: dict[str, np.ndarray] = {
                v: np.sort(data[v].unique()) for v in self.input_vars
            }
            shape = tuple(len(coords[v]) for v in self.input_vars)
            if data.empty or len(data) != np.prod(shape):
                raise ValueError(f"{self.name}: Expected a complete lookup grid")
            dvars = {
                v: (self.input_vars, data[v].to_numpy().reshape(shape))
                for v in self.output_vars
            }
            self._data = xr.Dataset(coords=coords, data_vars=dvars)

            if verbosity > 1:
                print()
                print(self._data)
                print()

        super().load_data(algo, loaded_data, force=force, verbosity=verbosity)

    def calculate(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        st_sel: slice | np.ndarray = slice(None),
        *,
        selected_inputs: dict[str, np.ndarray] | None = None,
        output_vars: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Interpolate table outputs for selected farm entries.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The model data.
        fdata
            The farm data; output fields are updated in place.
        st_sel
            A state slice or boolean state-turbine mask with shape
            ``(n_states, n_turbines)``.
        selected_inputs
            Optional replacement coordinates, already restricted to ``st_sel``.
        output_vars
            Outputs to interpolate; default is all configured outputs.

        Returns
        -------
        results
            Output-variable names mapped to arrays with dimensions
            ``(FC.STATE, FC.TURBINE)``. A query with a NaN coordinate produces
            NaN outputs; unselected entries are unchanged.

        Raises
        ------
        ValueError
            If an input lies outside the table and interpolation options
            prohibit extrapolation.

        """
        self.ensure_output_vars(algo, fdata)
        selected_inputs = {} if selected_inputs is None else selected_inputs
        table = self._data
        assert table is not None, "Lookup table data not initialized"
        if output_vars is None:
            output_vars = self.output_vars
        else:
            table = table[output_vars]
        out = {v: fdata[v] for v in output_vars}

        # Assemble query coordinates without copying unselected farm entries.
        data = {
            v: selected_inputs[v]
            if v in selected_inputs
            else self.get_data(
                v,
                FC.STATE_TURBINE,
                lookup="fs",
                fdata=fdata,
                selection=st_sel,
            )
            for v in self.input_vars
        }
        coordinates = iter(data.values())
        first = next(coordinates)
        if not out or not first.size:
            return out

        # Exclude missing queries from strict bounds checking.
        missing = np.isnan(first)
        for coord in coordinates:
            missing |= np.isnan(coord)
        if missing.all():
            for v in output_vars:
                out[v][st_sel] = np.nan
            return out

        valid = ~missing if missing.any() else None
        indata = {
            v: xr.DataArray(
                coord if valid is None else coord[valid],
                dims=("_z",) if valid is not None or coord.ndim == 1 else ("_z", "_u"),
            )
            for v, coord in data.items()
        }

        iargs = dict(bounds_error=True)
        iargs.update(self._iargs)
        try:
            table_any: Any = table
            odata = cast(
                xr.Dataset, table_any.interp(**indata, kwargs=iargs, **self._xargs)
            )
        except ValueError as e:
            print("\nBOUNDS ERROR", self.name)
            print("Variables:", list(indata.keys()))
            print(
                "DATA min/max:",
                [float(np.min(table[v].to_numpy())) for v in indata.keys()],
                [float(np.max(table[v].to_numpy())) for v in indata.keys()],
            )
            print(
                "EVAL min/max:",
                [float(np.min(d.to_numpy())) for d in indata.values()],
                [float(np.max(d.to_numpy())) for d in indata.values()],
            )
            print(
                "\nMaybe you want to try the options 'bounds_error=False, fill_value=None'? This will extrapolate the data.\n"
            )
            raise e

        for v in output_vars:
            values = odata[v].to_numpy()
            if valid is None:
                out[v][st_sel] = values
            else:
                padded = np.full(valid.shape, np.nan, dtype=values.dtype)
                padded[valid] = values
                out[v][st_sel] = padded

        return out

    def finalize(self, algo: Algorithm, verbosity: int = 0) -> None:
        """Finalize the model and release the prepared lookup table."""
        super().finalize(algo, verbosity=verbosity)
        self._data = None
