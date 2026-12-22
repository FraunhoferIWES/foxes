from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

from foxes.config import config
from foxes.models.wake_models.turbine_induction_model import TurbineInductionModel
import foxes.variables as FV
import foxes.constants as FC

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.model import LoadedData, Model


class Rathmann(TurbineInductionModel):
    """
    The Rathmann induction wake model

    The individual wake effects are superposed linearly,
    without invoking a wake superposition model.

    Notes
    -----
    Reference:
    Forsting, Alexander R. Meyer, et al.
    "On the accuracy of predicting wind-farm blockage."
    Renewable Energy (2023).
    https://www.sciencedirect.com/science/article/pii/S0960148123007620
    """

    def __init__(
        self,
        superposition: str = "ws_linear",
        induction: str = "Madsen",
        pre_rotor_only: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        superposition
            The wind speed superposition
        induction
            The induction model
        pre_rotor_only
            Calculate only the pre-rotor region
        """
        super().__init__(wind_superposition=superposition)
        self.induction = induction
        self.pre_rotor_only = pre_rotor_only

    def __repr__(self) -> str:
        iname = (
            self.induction if isinstance(self.induction, str) else self.induction.name
        )
        return f"{type(self).__name__}({self.wind_superposition}, induction={iname})"

    def waked_variables(self) -> list[str]:
        """
        Returns a list of variable names that are affected by this wake model.

        Returns
        -------
        waked_variables
            A list of variable names affected by this wake model.

        """
        return [FV.WS]

    def sub_models(self) -> list[Model]:
        """
        List of all sub-models

        Returns
        -------
        smdls
            All sub models

        """
        smdls = super().sub_models()
        if not isinstance(self.induction, str):
            smdls.append(self.induction)
        return smdls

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
        """Bound the upstream axial deficit at its outer radial crossing.

        Use the outer crossing because the near-rotor deficit can peak off
        axis. Taper the radius when that peak drops below the cutoff.

        Parameters
        ----------
        x, D
            Nonpositive wake-frame distances and corresponding rotor diameters,
            in metres.
        ct_max
            Thrust cap for the axial deficit amplitude.
        ti_max, k_max, amb_ti_min, sigmas
            Unused downstream growth bounds and Gaussian cutoff.
        deficit_fraction
            Minimum axial deficit as a fraction of inflow wind speed.

        Returns
        -------
        radius
            One upstream axial-deficit radius in metres per sample.
        """
        induction = self.induction
        assert not isinstance(induction, str)
        bound = induction.ct2a_upper_bound(ct_max)
        if bound is None:
            return np.full_like(x, np.inf)
        a = float(bound)
        q = np.maximum(-2 * x / D, np.finfo(x.dtype).tiny)
        h = np.hypot(1, q)
        amplitude = a * h / (h + q)

        def deficit(radius: np.ndarray) -> np.ndarray:
            """Evaluate the fractional axial deficit for the current samples.

            Parameters
            ----------
            radius
                Radial distances in units of rotor radius.

            Returns
            -------
            axial_deficit
                Local slowdown as a fraction of inflow wind speed.
            """
            area = q * q + radius * radius - 1
            norm = np.hypot(area, 2 * q)
            sin_alpha = (2 * q / norm) / np.sqrt(2 * (1 + np.abs(area) / norm))
            return amplitude * sin_alpha / np.hypot(h, radius)

        # Find the outer crossing, beyond the off-axis peak in the near field.
        peak_radius = np.sqrt(np.maximum(1 - q * q, 0))
        peak_deficit = deficit(peak_radius)
        lo = peak_radius.copy()
        hi = np.maximum(2, np.cbrt(4 * amplitude * q / deficit_fraction))
        for _ in range(48):
            mid = (lo + hi) / 2
            inside = deficit(mid) >= deficit_fraction
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)

        # Taper below the cutoff so an off-axis ring vanishes continuously.
        taper = np.clip((peak_deficit / deficit_fraction - 0.95) / 0.05, 0, 1)
        return (
            D / 2 * np.where(peak_deficit >= deficit_fraction, hi, peak_radius * taper)
        )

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
            wake deltas, shape: (n_states, n_targets, n_tpoints, ...)

        """
        n_states = tdata.n_states
        n_targets = tdata.n_targets
        n_tpoints = tdata.n_tpoints
        assert n_states is not None and n_targets is not None and n_tpoints is not None
        if self.has_uv:
            duv: np.ndarray = np.zeros(
                (n_states, n_targets, n_tpoints, 2),
                dtype=config.dtype_double,
            )
            return {FV.UV: duv}
        else:
            dws: np.ndarray = np.zeros(
                (n_states, n_targets, n_tpoints),
                dtype=config.dtype_double,
            )
            return {FV.WS: dws}

    def contribute(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
        wake_coos: np.ndarray,
        wake_deltas: dict[str, np.ndarray],
    ) -> None:
        """
        Modifies wake deltas at target points by
        contributions from the specified wake source turbines.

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
            The index of the wake causing turbine
            in the downwind order
        wake_coos
            The wake frame coordinates of the evaluation
            points, shape: (n_states, n_targets, n_tpoints, 3)
        wake_deltas
            The wake deltas. Key: variable name,
            value
            (n_states, n_targets, n_tpoints, ...)

        """
        # get ct:
        ct = self.get_data(
            FV.CT,
            FC.STATE_TARGET_TPOINT,
            lookup="w",
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
        )

        # get D
        R = 0.5 * self.get_data(
            FV.D,
            FC.STATE_TARGET_TPOINT,
            lookup="w",
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
        )

        # get x, r and R etc. Rounding for safe x < 0 condition below
        x_R = np.round(wake_coos[..., 0] / R, 12)
        r_R = np.linalg.norm(wake_coos[..., 1:3], axis=-1) / R

        def mu(x_R: np.ndarray) -> np.ndarray:
            """axial shape function at r=0 from vortex cylinder model (eqn 11)"""
            return 1 + x_R / (np.sqrt(1 + x_R**2))

        def G(x_R: np.ndarray, r_R: np.ndarray) -> np.ndarray:
            """radial shape function eqn 20"""
            sin_2_alpha = (2 * x_R) / np.sqrt(
                (x_R**2 + (r_R - 1) ** 2) * (x_R**2 + (r_R + 1) ** 2)
            )  # eqn 19
            sin_alpha = np.sqrt(
                0.5 * (1 - np.sqrt(1 - sin_2_alpha**2))
            )  # derived from cos(2a)**2 + sin(2a)**2 = 1
            sin_beta = 1 / np.sqrt(x_R**2 + r_R**2 + 1)  # eqn 19
            return sin_alpha * sin_beta * (1 + x_R**2)

        def add_wake(
            sp_sel: np.ndarray,
            wake_deltas: dict[str, np.ndarray],
            blockage: np.ndarray,
        ) -> None:
            """adds to wake deltas"""
            if self.has_uv:
                assert self.has_vector_wind_superp, (
                    f"Wake model {self.name}: Missing vector wind superposition, got '{self.wind_superposition}'"
                )
                vec_superp = self.vec_superp
                assert vec_superp is not None
                wdeltas = {FV.WS: blockage}
                vec_superp.wdeltas_ws2uv(
                    algo, fdata, tdata, downwind_index, wdeltas, sp_sel
                )
                wake_deltas[FV.UV] = vec_superp.add_wake_vector(
                    algo,
                    mdata,
                    fdata,
                    tdata,
                    downwind_index,
                    sp_sel,
                    wake_deltas[FV.UV],
                    wdeltas.pop(FV.UV),
                )
            else:
                self.superp[FV.WS].add_wake(
                    algo,
                    mdata,
                    fdata,
                    tdata,
                    downwind_index,
                    sp_sel,
                    FV.WS,
                    wake_deltas[FV.WS],
                    blockage,
                )

        # ws delta in front of rotor
        active = ct > 1e-8
        if algo.has_max_wake_length:
            active &= np.abs(wake_coos[..., 0]) <= algo.max_wake_length_km * 1e3
        sp_sel = active & (x_R <= 0)
        if np.any(sp_sel):
            xr = x_R[sp_sel]
            induction = self.induction
            assert not isinstance(induction, str)
            a = induction.ct2a(ct[sp_sel])
            blockage = a * mu(xr) * G(xr, r_R[sp_sel])  # eqn 10

            add_wake(sp_sel, wake_deltas, -blockage)

        # ws delta behind rotor
        if not self.pre_rotor_only:
            # mirror -blockage in rotor plane
            sp_sel = active & (x_R > 0) & (r_R > 1)
            if np.any(sp_sel):
                xr = x_R[sp_sel]
                induction = self.induction
                assert not isinstance(induction, str)
                a = induction.ct2a(ct[sp_sel])
                blockage = a * mu(-xr) * G(-xr, r_R[sp_sel])  # eqn 10

                add_wake(sp_sel, wake_deltas, blockage)

        return None
