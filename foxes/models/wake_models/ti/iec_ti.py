from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Any

from foxes.core import WakeK
from foxes.utils.factory import _reject_legacy_wake_coefficients
from foxes.models.wake_models._envelope import line_radius
from foxes.models.wake_models.top_hat import TopHatWakeModel
import foxes.variables as FV
import foxes.constants as FC

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.model import Model


class IECTIWake(TopHatWakeModel):
    """
    The TI wake model from IEC-64100-1-2005-8 (2005):

    Attributes
    ----------
    envelope_x_min : float
        Exclusive minimum station for envelope hits, ``1e-8`` metres.

    Raises
    ------
    KeyError
        If explicit growth parameters and ``opening_angle`` are both supplied.
    DeprecationWarning
        If removed wake-growth coefficient keywords are supplied, raised as
        an exception with migration guidance.

    Notes
    -----
    Reference:
    https://backend.orbit.dtu.dk/ws/files/3750291/2009_31.pdf
    v2: VolLuk: corrected implementation following: IEC-64100-1-2005-8
    (Appearently an error in the document by DTU)

    and the Frandsen wake TI model, from IEC-64100 (2019):
    https://backend.orbit.dtu.dk/ws/files/3750291/2009_31.pdf
    """

    envelope_x_min = 1e-8

    @property
    def has_linear_support_envelope(self) -> bool:
        """Certify the IEC radius when growth has a finite nonnegative bound."""
        growth = (
            self._k
            if self.wake_k is None
            else self.wake_k._envelope_growth(ti_max=np.inf, k_max=np.inf)
        )
        return bool(np.isfinite(growth) and growth >= 0)

    def __init__(
        self,
        superposition: str,
        opening_angle: float | None = 21.6,
        iec_type: str = "2019",
        induction: str = "Betz",
        c0: float | None = None,
        c1: float | None = None,
        c2: float | None = None,
        **wake_k: Any,
    ) -> None:
        """
        Parameters
        ----------
        superposition
            The TI wake superposition.
        opening_angle
            The wake opening angle. The wake growth parameter k is calculated
            based on the wake opening angle.
        iec_type
            Either '2005' or '2019'/'Frandsen'
        induction
            The induction model to use. Default: 'Betz'
        c0
            The c0 parameter for the wake decay
        c1
            The c1 parameter for the wake decay
        c2
            The c2 parameter for the wake decay
        wake_k
            Parameters for ``WakeK``, including dimensionless ``k_0`` and
            ``k_1`` in ``k = k_0 + k_1 * TI``. Explicit growth parameters require
            ``opening_angle=None``.
        """
        super().__init__(
            other_superpositions={FV.TI: superposition}, induction=induction
        )
        self.iec_type = iec_type
        self.wake_k = None
        self.c0 = c0
        self.c1 = c1
        self.c2 = c2

        _reject_legacy_wake_coefficients(wake_k)
        if opening_angle is None:
            self.wake_k = WakeK(**wake_k)
        else:
            if any(key in wake_k for key in ("k", "k_0", "k_1")):
                raise KeyError(
                    "Can handle 'opening_angle' or ('k', 'k_0', 'k_1') parameters, not both"
                )
            self._k = float(np.tan(np.deg2rad(opening_angle / 2.0)))

    def __repr__(self) -> str:
        iname = (
            self.induction if isinstance(self.induction, str) else self.induction.name
        )
        s = f"{type(self).__name__}"
        s += f"({self.other_superpositions[FV.TI]}, induction={iname}"
        if self.wake_k is not None:
            s += ", " + self.wake_k.repr()
        s += ")"
        return s

    def waked_variables(self) -> list[str]:
        """
        Returns a list of variable names that are affected by this wake model.

        Returns
        -------
        waked_variables
            A list of variable names affected by this wake model.

        """
        return [FV.TI]

    def sub_models(self) -> list[Model]:
        """
        List of all sub-models

        Returns
        -------
        smdls
            All sub models

        """
        return super().sub_models() + ([self.wake_k] if self.wake_k is not None else [])

    def new_wake_deltas(
        self, algo: Algorithm, mdata: MData, fdata: FData, tdata: TData
    ) -> dict[str, np.ndarray]:
        """
        Creates new empty wake delta arrays.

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

        Returns
        -------
        wake_deltas
            Key: variable name, value: The zero filled
            wake deltas, shape: (n_states, n_turbines, n_rpoints, ...)

        """
        return {FV.TI: np.zeros_like(tdata[FC.TARGETS][..., 0])}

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
        """Bound the IEC added-TI top hat for either geometry.

        The opening angle defines a cone from the rotor centre. Configured
        wake growth instead starts at the rotor edge.

        Parameters
        ----------
        x, D
            Sample distances downstream and corresponding rotor diameters, in metres.
        ct_max
            Unused here: thrust affects the added TI, not its support radius.
        ti_max, k_max
            Upper bounds on fractional turbulence intensity and dimensionless
            growth, used only in the configured growth mode.
        amb_ti_min, sigmas, deficit_fraction
            Unused by either top-hat geometry.

        Returns
        -------
        radius
            One added-TI support radius in metres per sample.
        """
        if self.wake_k is None:
            return self._k * x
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
        if self.wake_k is None:
            return self._k * x
        else:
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
        # read D from extra data:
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

        # get ws:
        ws = self.get_data(
            FV.REWS,
            FC.STATE_TARGET,
            lookup="w",
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
            selection=st_sel,
        )

        # calculate wind deficit:
        if self.iec_type == "2005":
            c0 = self.c0 if self.c0 is not None else np.sqrt(0.9)
            c1 = self.c1 if self.c1 is not None else 1.5
            c2 = self.c2 if self.c2 is not None else 0.3
            cl_deltas = c0 / (c1 + c2 * x / D * np.sqrt(ws))
        elif self.iec_type == "2019" or self.iec_type == "Frandsen":
            c0 = self.c0 if self.c0 is not None else 1.0
            c1 = self.c1 if self.c1 is not None else 1.5
            c2 = self.c2 if self.c2 is not None else 0.8
            cl_deltas = c0 / (c1 + c2 * x / D / np.sqrt(ct))
        else:
            raise TypeError(
                f"Type of IEC {self.iec_type} not found. Select '2005' or '2019'/'Frandsen'."
            )

        return {FV.TI: cl_deltas}
