import numpy as np
from typing import Any

from foxes.core import WakeK
from foxes.models.wake_models._envelope import line_radius, park_radius
from foxes.models.wake_models.top_hat import TopHatWakeModel
import foxes.variables as FV
import foxes.constants as FC

from foxes.core.algorithm import Algorithm
from foxes.core.data import FData, MData, TData


class JensenWake(TopHatWakeModel):
    """
    The Jensen wake model.

    Attributes
    ----------
    envelope_is_nondecreasing : bool
        The top-hat radius bound grows or stays constant downstream.
    envelope_x_min : float
        Exclusive minimum station for envelope hits, ``1e-8`` metres.
    """

    envelope_is_nondecreasing = True
    envelope_x_min = 1e-8

    @property
    def has_linear_support_envelope(self) -> bool:
        """Certify the Jensen radius when growth has a finite nonnegative bound."""
        growth = self.wake_k._envelope_growth(ti_max=np.inf, k_max=np.inf)
        return bool(np.isfinite(growth) and growth >= 0)

    def __init__(
        self, superposition: str, induction: str = "Betz", **wake_k: Any
    ) -> None:
        """
        Parameters
        ----------
        superposition
            The wind deficit superposition
        induction
            The induction model
        wake_k
            Parameters for the WakeK class
        """
        super().__init__(wind_superposition=superposition, induction=induction)
        self.wake_k = WakeK(**wake_k)

    def __repr__(self) -> str:
        iname = (
            self.induction if isinstance(self.induction, str) else self.induction.name
        )
        s = f"{type(self).__name__}"
        s += f"({self.wind_superposition}, induction={iname}, "
        s += self.wake_k.repr() + ")"
        return s

    def waked_variables(self) -> list[str]:
        """
        Returns a list of variable names that are affected by this wake model.

        Returns
        -------
        waked_variables
            A list of variable names affected by this wake model.

        """
        return [FV.WS]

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
        """Bound the Jensen top-hat radius by linear growth from the rotor edge.

        Parameters
        ----------
        x, D
            Sample distances downstream and corresponding rotor diameters, in metres.
        ct_max
            Unused here: thrust affects the deficit amplitude, not the radius.
        ti_max, k_max
            Upper bounds on fractional turbulence intensity and dimensionless growth.
        amb_ti_min, sigmas, deficit_fraction
            Unused by this top-hat geometry.

        Returns
        -------
        radius
            One top-hat support radius in metres per sample.
        """
        return line_radius(x, D / 2, self.wake_k._envelope_growth(ti_max, k_max))

    def calc_wake_radius(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
        x: np.ndarray,
        ct: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate the wake radius, depending on x only (not r).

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
        ct
            The ct values of the wake-causing turbines,
            shape: (n_states, n_targets)

        Returns
        -------
        wake_r
            The wake radii, shape: (n_states, n_targets)

        """
        D = self.get_data(
            FV.D,
            FC.STATE_TARGET,
            lookup="w",
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
        )

        k = self.wake_k(
            FC.STATE_TARGET,
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
        )

        return D / 2 + k * x

    def calc_centreline(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
        st_sel: np.ndarray,
        x: np.ndarray,
        wake_r: np.ndarray,
        ct: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """
        Calculate centre line results of wake deltas.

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
        st_sel
            The state-target selection, for which the wake
            is non-zero, shape: (n_states, n_targets)
        x
            The x values, shape: (n_st_sel,)
        wake_r
            The wake radii, shape: (n_st_sel,)
        ct
            The ct values of the wake-causing turbines,
            shape: (n_st_sel,)

        Returns
        -------
        cl_del
            The centre line wake deltas. Key: variable name str,
            varlue

        """
        assert not isinstance(self.induction, str)

        R = (
            self.get_data(
                FV.D,
                FC.STATE_TARGET,
                lookup="w",
                algo=algo,
                fdata=fdata,
                tdata=tdata,
                downwind_index=downwind_index,
                selection=st_sel,
            )
            / 2
        )

        twoa = 2 * self.induction.ct2a(ct)

        return {FV.WS: -((R / wake_r) ** 2) * twoa}


class JensenTurbOParkWake(TopHatWakeModel):
    """Jensen wake model with TurbOPark-like wake growth.

    The model keeps the top-hat wake structure of Jensen's
    centreline formulation, but uses the TurbOPark wake-growth
    expression for the effective wake radius.

    :group: models.wake_models.wind

    Attributes
    ----------
    envelope_is_nondecreasing : bool
        The TurbOPark top-hat radius bound grows or stays constant downstream.
    envelope_x_min : float
        Exclusive minimum station for envelope hits, ``1e-8`` metres.

    Raises
    ------
    ValueError
        If ``amb_ti`` is provided but is not finite and strictly positive.
    """

    envelope_is_nondecreasing = True
    envelope_x_min = 1e-8

    def __init__(
        self,
        superposition: str = "ws_quadratic_amb_target",
        sbeta_factor: float = 0.25,
        c1: float = 1.5,
        c2: float = 0.8,
        induction: str = "Betz",
        amb_ti: float | None = None,
        **wake_k: Any,
    ) -> None:
        """
        Parameters
        ----------
        superposition
            The wind deficit superposition
        sbeta_factor
            Factor multiplying sbeta
        c1
            Factor from Frandsen turbulence model
        c2
            Factor from Frandsen turbulence model
        induction
            The induction model
        amb_ti
            Constant ambient turbulence intensity, expressed as a fraction,
            used only when wake-source farm data lacks ``FV.AMB_TI``.
            Must be finite and strictly positive when provided. ``None``
            requires ambient turbulence intensity from farm data. This
            constant does not populate farm data for other models.
        wake_k
            Parameters for ``WakeK``. Set ``ti_var=FV.AMB_TI`` to use the
            same ambient turbulence intensity for the wake coefficient.
        """
        super().__init__(wind_superposition=superposition, induction=induction)
        if amb_ti is not None and (not np.isfinite(amb_ti) or amb_ti <= 0):
            raise ValueError(
                "JensenTurbOParkWake: amb_ti must be finite and strictly positive"
            )
        setattr(self, FV.AMB_TI, amb_ti)
        self.sbeta_factor = sbeta_factor
        self.c1 = c1
        self.c2 = c2
        self.wake_k = WakeK(**wake_k)

    def __repr__(self) -> str:
        iname = (
            self.induction if isinstance(self.induction, str) else self.induction.name
        )
        s = f"{type(self).__name__}"
        s += f"({self.wind_superposition}, induction={iname}, "
        s += self.wake_k.repr() + ")"
        return s

    def waked_variables(self) -> list[str]:
        """
        Returns a list of variable names that are affected by this wake model.

        Returns
        -------
        waked_variables
            A list of variable names affected by this wake model.

        """
        return [FV.WS]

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
        """Bound the top-hat radius from the rotor edge using TurbOPark growth.

        Parameters
        ----------
        x, D
            Sample distances downstream and corresponding rotor diameters, in metres.
        ct_max
            Thrust cap for the TurbOPark growth integral.
        ti_max, k_max
            Upper bounds on fractional turbulence intensity and dimensionless growth.
        amb_ti_min
            Fractional ambient TI lower bound for the growth integral.
        sigmas, deficit_fraction
            Unused Gaussian and upstream cutoffs.

        Returns
        -------
        radius
            One top-hat support radius in metres per sample.
        """
        return park_radius(
            x,
            D,
            D / 2,
            self.wake_k._envelope_growth(ti_max, k_max) / 2,
            ct_max,
            amb_ti_min,
            self.c1,
            self.c2,
        )

    def calc_wake_radius(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
        x: np.ndarray,
        ct: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate the wake radius using a TurbOPark-like growth law.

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
        ct
            The ct values of the wake-causing turbines,
            shape: (n_states, n_targets)

        Returns
        -------
        wake_r
            The wake radii, shape: (n_states, n_targets)

        """
        assert not isinstance(self.induction, str)

        wake_r = np.zeros_like(x, dtype=np.float64)
        st_sel = (x > 1e-8) & (ct > 1e-8)

        if np.any(st_sel):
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

            ati = self.get_data(
                FV.AMB_TI,
                FC.STATE_TARGET,
                lookup="ws",
                algo=algo,
                fdata=fdata,
                tdata=tdata,
                downwind_index=downwind_index,
            )
            k = self.wake_k(
                FC.STATE_TARGET,
                algo=algo,
                fdata=fdata,
                tdata=tdata,
                downwind_index=downwind_index,
                amb_ti=ati,
                selection=st_sel,
            )

            ati = ati[st_sel]
            alpha = self.c1 * ati
            beta = self.c2 * ati / np.sqrt(ct[st_sel])

            sigma = (
                D
                / 2
                * (
                    k
                    / beta
                    * (
                        np.sqrt((alpha + beta * x[st_sel] / D) ** 2 + 1)
                        - np.sqrt(1 + alpha**2)
                        - np.log(
                            (np.sqrt((alpha + beta * x[st_sel] / D) ** 2 + 1) + 1)
                            * alpha
                            / (
                                (np.sqrt(1 + alpha**2) + 1)
                                * (alpha + beta * x[st_sel] / D)
                            )
                        )
                    )
                )
            )

            wake_r[st_sel] = D / 2 + sigma

        return wake_r

    def calc_centreline(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
        st_sel: np.ndarray,
        x: np.ndarray,
        wake_r: np.ndarray,
        ct: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """
        Calculate centre line results of wake deltas.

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
        st_sel
            The state-target selection, for which the wake
            is non-zero, shape: (n_states, n_targets)
        x
            The x values, shape: (n_st_sel,)
        wake_r
            The wake radii, shape: (n_st_sel,)
        ct
            The ct values of the wake-causing turbines,
            shape: (n_st_sel,)

        Returns
        -------
        cl_del
            The centre line wake deltas. Key: variable name str,
            varlue: numpy.ndarray, shape: (n_st_sel,)

        """
        R = (
            self.get_data(
                FV.D,
                FC.STATE_TARGET,
                lookup="w",
                algo=algo,
                fdata=fdata,
                tdata=tdata,
                downwind_index=downwind_index,
                selection=st_sel,
            )
            / 2
        )

        assert not isinstance(self.induction, str)
        twoa = 2 * self.induction.ct2a(ct)

        return {FV.WS: -((R / wake_r) ** 2) * twoa}
