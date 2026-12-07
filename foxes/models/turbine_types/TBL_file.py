from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from foxes.config import get_input_path

from .PCt_file import PCtFile

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm


class TBLFile(PCtFile):
    """A turbine type defined by a TBL file.

    Header geometry is read at construction. Initialization rereads the
    curves and refreshes the header rating unless nominal power was set explicitly.

    Examples
    --------
    A TBL file has two header lines followed by whitespace-separated wind
    speed, thrust coefficient and power.

    - first row will be ignored
    - second row: H D ct-stand-still rated-power-in-MW
    - further rows: ws ct P-in-kW

    For example:

    45
    175.0 290.0 0.03 22.0
    3.0 0.820 102.9
    3.5 0.800 444.0
    4.0 0.810 874.7
    4.5 0.820 1418.7
    5.0 0.820 2100.9
    5.5 0.830 3021.2
    6.0 0.830 3904.7
    6.5 0.830 5061.7
    7.0 0.810 6379.0
    """

    def __init__(
        self,
        tbl_file: str | Path,
        rho: float = 1.225,
        **parameters: Any,
    ) -> None:
        """
        Parameters
        ----------
        tbl_file
            Path to the tbl file
        rho
            The air density for the curves
        parameters
            Additional parameters for ``PCtFile``. Power units and column
            names are fixed by the TBL format.
        """
        # Header geometry and rating are defaults; table units are fixed.
        fpath = get_input_path(tbl_file).absolute()
        _, height, diameter, nominal = self._read_tbl(fpath)
        columns_and_unit = dict(col_ws="ws", col_P="P", col_ct="ct", P_unit="kW")
        for key, value in columns_and_unit.items():
            if parameters.get(key, value) != value:
                raise ValueError(f"TBL file '{tbl_file}': '{key}' must be '{value}'")
        pars: dict[str, Any] = dict(
            name=type(self).__name__, H=height, D=diameter, P_nominal=None
        )
        pars.update(parameters)
        pars.update(columns_and_unit)
        super().__init__(str(fpath), rho=rho, **pars)
        self._inferred_P_nominal = nominal

    @staticmethod
    def _read_tbl(fpath: Path) -> tuple[pd.DataFrame, float, float, float]:
        if fpath.suffix != ".tbl":
            raise ValueError(f"Expected a .tbl file, got '{fpath}'")

        # Reject malformed headers and records before assigning column names.
        meta = np.genfromtxt(fpath, skip_header=1, max_rows=1)
        if meta.shape != (4,) or not np.isfinite(meta).all():
            raise ValueError(f"TBL file '{fpath}': Expected four finite header values")
        sdata = pd.read_csv(fpath, sep=r"\s+", skiprows=2, header=None)
        if sdata.shape[1] != 3 or not np.isfinite(sdata.to_numpy(dtype=float)).all():
            raise ValueError(f"TBL file '{fpath}': Expected three finite curve columns")
        sdata.columns = ["ws", "ct", "P"]
        return sdata, float(meta[0]), float(meta[1]), float(meta[3]) * 1e3

    def _read_curve(
        self, algo: Algorithm, verbosity: int
    ) -> tuple[pd.DataFrame, float | None]:
        assert isinstance(self.source, str)
        if verbosity > 0:
            print(f"Turbine type '{self.name}': Reading file", self.source)
        data, _, _, nominal = self._read_tbl(Path(self.source))
        return data, nominal
