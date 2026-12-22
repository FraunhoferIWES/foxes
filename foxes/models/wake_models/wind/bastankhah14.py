from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Any

from foxes.core import WakeK
from foxes.models.wake_models._envelope import expansion_at_cap, line_radius
from foxes.models.wake_models.gaussian import GaussianWakeModel
from foxes.config import config
import foxes.variables as FV
import foxes.constants as FC

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.model import LoadedData, Model


class Bastankhah2014(GaussianWakeModel):
    """
    The Bastankhah 2014 wake model

    Attributes
    ----------
    envelope_is_nondecreasing : bool
        The bounded Gaussian contour grows or stays constant downstream.
    envelope_x_min : float
        Exclusive minimum station for envelope hits, ``1e-8`` metres.

    Notes
    -----
    Reference:
    "A new analytical model for wind-turbine wakes"
    Majid Bastankhah, Fernando Porté-Agel
    https://doi.org/10.1016/j.renene.2014.01.002
    """

    envelope_is_nondecreasing = True
    envelope_x_min = 1e-8

    def __init__(
        self,
        superposition: str,
        sbeta_factor: float = 0.2,
        sbeta: float | None = None,
        induction: str = "Madsen",
        **wake_k: Any,
    ) -> None:
        """
        Parameters
        ----------
        superposition
            The wind speed deficit superposition.
        sbeta_factor
            Factor multiplying sbeta, only relevant if sbeta is not set
        sbeta
            If set, sbeta is fixed to this value, otherwise it
            is calculated from axial induction
        induction
            The axial induction model
        wake_k
            Parameters for the WakeK class
        """
        super().__init__(wind_superposition=superposition)
        self.sbeta_factor = sbeta_factor
        self.sbeta = sbeta
        self.induction = induction
        self.wake_k = WakeK(**wake_k)

    def __repr__(self) -> str:
        iname = (
            self.induction if isinstance(self.induction, str) else self.induction.name
        )
        s = f"{type(self).__name__}"
        s += f"({self.wind_superposition}, induction={iname}, "
        s += self.wake_k.repr() + ")"
        return s

    def sub_models(self) -> list[Model]:
        """
        List of all sub-models

        Returns
        -------
        smdls
            All sub models

        """
        smdls = super().sub_models() + [self.wake_k]
        if not isinstance(self.induction, str):
            smdls.append(self.induction)
        return smdls

    def waked_variables(self) -> list[str]:
        """
        Returns a list of variable names that are affected by this wake model.

        Returns
        -------
        waked_variables
            A list of variable names affected by this wake model.

        """
        return [FV.WS]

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
        if isinstance(self.induction, str):
            self.induction = algo.mbook.axial_induction[self.induction]
        return super().initialize(
            algo, loaded_data=loaded_data, force=force, verbosity=verbosity
        )

    def _envelope_radius(
        self,
        x: np.ndarray,
        D: np.ndarray,
        *,
        ct_max: float = 1.0,
        ti_max: float = 0.5,
        k_max: float = 0.3,
        amb_ti_min: float = 0.001,
        sigmas: float = 4.0,
        deficit_fraction: float = 0.001,
    ) -> np.ndarray:
        """Bound the selected Gaussian contour with linear downstream growth.

        Use the specified initial width when available; otherwise derive it
        from rotor expansion at the thrust cap.

        Parameters
        ----------
        x, D
            Sample distances downstream and corresponding rotor diameters, in metres.
        ct_max
            Thrust cap for the rotor expansion calculation.
        ti_max, k_max
            Upper bounds on fractional turbulence intensity and dimensionless growth.
        amb_ti_min
            Unused by the linear growth bound.
        sigmas
            Number of standard deviations from the centreline.
        deficit_fraction
            Unused upstream cutoff.

        Returns
        -------
        radius
            One contour radius in metres per sample.
        """
        offset = self.sbeta
        if offset is None:
            offset = self.sbeta_factor
            if offset:
                offset *= expansion_at_cap(self.induction, ct_max)
        k = self.wake_k._envelope_growth(ti_max, k_max)
        return line_radius(x, sigmas * D * offset, sigmas * k)

    def calc_amplitude_sigma(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
        x: np.ndarray,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
        """
        Calculate the amplitude and the sigma,
        both depend only on x (not on r).

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        tdata
            The target point data
        downwind_index
            The index in the downwind order
        x
            The x values, shape: (n_states, n_targets)

        Returns
        -------
        amsi
            The amplitude and sigma arrays
            with shape (n_st_sel,)
        st_sel
            The state-target selection, for which the wake
            is non-zero, shape: (n_states, n_targets)

        """
        assert not isinstance(self.induction, str)

        # get ct:
        ct = self.get_data(
            FV.CT,
            FC.STATE_TARGET,
            lookup="w",
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
        )

        # select targets:
        st_sel = (x > 1e-8) & (ct > 1e-8)
        if algo.has_max_wake_length:
            st_sel &= x <= algo.max_wake_length_km * 1e3
        if np.any(st_sel):
            # apply selection:
            x = x[st_sel]
            ct = ct[st_sel]

            # get D:
            D = self.get_data(
                FV.D,
                FC.STATE_TARGET,
                lookup="w",
                algo=algo,
                fdata=fdata,
                tdata=tdata,
                downwind_index=downwind_index,
                selection=st_sel,
            )

            # get k:
            k = self.wake_k(
                FC.STATE_TARGET,
                algo=algo,
                fdata=fdata,
                tdata=tdata,
                downwind_index=downwind_index,
                selection=st_sel,
            )

            # calculate sigma:
            if self.sbeta is None:
                # beta = 0.5 * (1 + np.sqrt(1.0 - ct)) / np.sqrt(1.0 - ct)
                a = self.induction.ct2a(ct)
                beta = np.maximum((1 - a) / (1 - 2 * a), 0)
                fsbeta = self.sbeta_factor * np.sqrt(beta)
                del beta, a
            else:
                fsbeta = self.sbeta
            sigma = k * x + fsbeta * D
            del fsbeta

            # calculate amplitude:
            ct_eff = ct / (8 * (sigma / D) ** 2)
            ampld = np.maximum(-2 * self.induction.ct2a(ct_eff), -0.9999)

        # case no targets:
        else:
            st_sel = np.zeros_like(x, dtype=bool)
            n_sp = np.sum(st_sel)
            ampld = np.zeros(n_sp, dtype=config.dtype_double)
            sigma = np.zeros(n_sp, dtype=config.dtype_double)

        return {FV.WS: (ampld, sigma)}, st_sel
