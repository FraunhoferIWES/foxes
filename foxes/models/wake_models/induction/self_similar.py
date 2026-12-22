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


class SelfSimilar(TurbineInductionModel):
    """
    The self-similar induction wake model
    from Troldborg and Meyer Forsting

    Notes
    -----
    References:
    [1] Troldborg, Niels, and Alexander Raul Meyer Forsting.
    "A simple model of the wind turbine induction zone derived
    from numerical simulations."
    Wind Energy 20.12 (2017): 2011-2020.
    https://onlinelibrary.wiley.com/doi/full/10.1002/we.2137

    [2] Forsting, Alexander R. Meyer, et al.
    "On the accuracy of predicting wind-farm blockage."
    Renewable Energy (2023).
    https://www.sciencedirect.com/science/article/pii/S0960148123007620
    """

    def __init__(
        self,
        superposition: str = "ws_linear",
        induction: str = "Madsen",
        alpha: float = 8 / 9,
        beta: float = np.sqrt(2),
        gamma: float = 1.1,
        pre_rotor_only: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        superposition
            The wind speed superposition.
        induction
            The induction model
        alpha
            The alpha parameter
        beta
            The beta parameter
        gamma
            The gamma parameter
        pre_rotor_only
            Calculate only the pre-rotor region
        """
        super().__init__(wind_superposition=superposition)
        self.induction = induction
        self.pre_rotor_only = pre_rotor_only
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def __repr__(self) -> str:
        iname = (
            self.induction if isinstance(self.induction, str) else self.induction.name
        )
        return f"{type(self).__name__}({self.wind_superposition}, induction={iname}, gamma={self.gamma})"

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
        """Invert the radial profile at the upstream axial-deficit cutoff.

        Use the centreline amplitude and half-width of the active model,
        including the 2020 variant.

        Parameters
        ----------
        x, D
            Nonpositive wake-frame distances and corresponding rotor diameters,
            in metres.
        ct_max
            Thrust cap for the centreline amplitude.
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
        x_R = 2 * x / D
        # Both self-similar corrections preserve monotonicity in Ct on [0, 1].
        effective_ct = self._effective_ct(np.full_like(x_R, ct_max), x_R)
        bound = induction.ct2a_upper_bound(effective_ct)
        if bound is None:
            return np.full_like(x, np.inf)
        amplitude = bound * self._mu(x_R)
        out = np.zeros_like(x)
        active = amplitude > deficit_fraction
        t = (np.log(amplitude[active]) - np.log(deficit_fraction)) / self.alpha
        # arccosh(exp(t)), without forming the potentially large exponential.
        shape = t + np.log1p(np.sqrt(-np.expm1(-2 * t)))
        out[active] = D[active] * self._r_half(x_R[active]) * shape / (2 * self.beta)
        return out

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

    def _mu(self, x_R: np.ndarray) -> np.ndarray:
        """Helper function: define mu (eqn 11 from [1])"""
        return 1 + (x_R / np.sqrt(1 + x_R**2))

    def _effective_ct(self, ct: np.ndarray, x_R: np.ndarray) -> np.ndarray:
        """Apply the constant thrust correction from equation 8 of reference [2].

        Parameters
        ----------
        ct
            Source thrust coefficients.
        x_R
            Axial distances in units of rotor radius, unused by this correction.

        Returns
        -------
        effective_ct
            Corrected thrust coefficients with the shape of ``ct``.
        """
        return self.gamma * ct

    def _a(self, ct: np.ndarray, x_R: np.ndarray) -> np.ndarray:
        """Helper function: define axial shape function (eqn 11 from [1])"""
        induction = self.induction
        assert not isinstance(induction, str)
        return induction.ct2a(self._effective_ct(ct, x_R)) * self._mu(x_R)

    def _r_half(self, x_R: np.ndarray) -> np.ndarray:
        """Helper function: using eqn 13 from [2]"""
        return np.sqrt(0.587 * (1.32 + x_R**2))

    def _rad_fn(self, x_R: np.ndarray, r_R: np.ndarray) -> np.ndarray:
        """Helper function: define radial shape function (eqn 12 from [1])"""
        with np.errstate(over="ignore"):
            result = (
                1 / np.cosh(self.beta * (r_R) / self._r_half(x_R))
            ) ** self.alpha  # * (x_R < 0)
        return result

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
        # get ct
        ct = self.get_data(
            FV.CT,
            FC.STATE_TARGET_TPOINT,
            lookup="w",
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
        )

        # get R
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

        # select values
        active = ct > 1e-8
        if algo.has_max_wake_length:
            active &= np.abs(wake_coos[..., 0]) <= algo.max_wake_length_km * 1e3
        sp_sel = active & (x_R <= 0)  # upstream
        if np.any(sp_sel):
            # velocity eqn 10 from [1]
            xr = x_R[sp_sel]
            blockage = self._a(ct[sp_sel], xr) * self._rad_fn(xr, r_R[sp_sel])

            add_wake(sp_sel, wake_deltas, -blockage)

        # set area behind to mirrored value EXCEPT for area behind turbine
        if not self.pre_rotor_only:
            sp_sel = active & (x_R > 0) & (r_R > 1)
            if np.any(sp_sel):
                # velocity eqn 10 from [1]
                xr = x_R[sp_sel]
                blockage = self._a(ct[sp_sel], -xr) * self._rad_fn(-xr, r_R[sp_sel])

                add_wake(sp_sel, wake_deltas, blockage)

        return None


class SelfSimilar2020(SelfSimilar):
    """
    The self-similar 2020 induction wake model
    from Troldborg and Meyer Forsting

    Notes
    -----
    References:
    [1] Troldborg, Niels, and Alexander Raul Meyer Forsting.
    "A simple model of the wind turbine induction zone derived from numerical simulations."
    Wind Energy 20.12 (2017): 2011-2020.
    https://onlinelibrary.wiley.com/doi/full/10.1002/we.2137

    [2] Forsting, Alexander R. Meyer, et al.
    "On the accuracy of predicting wind-farm blockage."
    Renewable Energy (2023).
    https://www.sciencedirect.com/science/article/pii/S0960148123007620
    """

    def _effective_ct(self, ct: np.ndarray, x_R: np.ndarray) -> np.ndarray:
        """Apply the distance-dependent thrust correction from reference [2].

        Parameters
        ----------
        ct
            Source thrust coefficients.
        x_R
            Axial distances in units of rotor radius, aligned with ``ct``.

        Returns
        -------
        effective_ct
            Corrected thrust coefficients with the shape of ``ct``.
        """

        x_new = np.minimum(np.maximum(-1 * np.abs(x_R), -6), -1)
        x_m1 = np.asarray(-1.0)
        x_m6 = np.asarray(-6.0)
        c = (self._mu(x_new) - self._mu(x_m1)) / (self._mu(x_m6) - self._mu(x_m1))

        fg1 = -0.06489
        fg2 = 0.4911
        fg3 = 0.1577
        fg4 = 1.116
        far_gamma = fg1 * np.sin((ct - fg2) / fg3) + fg4

        ng1 = -1.381
        ng2 = 2.627
        ng3 = -1.524
        ng4 = 1.336
        near_gamma = ng1 * ct**3 + ng2 * ct**2 + (ng3 * ct) + ng4

        gamma = c * far_gamma + (1 - c) * near_gamma

        return gamma * ct

    def _r_half(self, x_R: np.ndarray) -> np.ndarray:
        """Helper function: define induction zone half radius (eqn 13)"""
        return -0.672 * x_R + 0.4897
