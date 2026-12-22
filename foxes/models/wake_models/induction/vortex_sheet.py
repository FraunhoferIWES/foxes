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


class VortexSheet(TurbineInductionModel):
    """
    The Vortex Sheet model implemented with a radial dependency

    Notes
    -----
    Reference:
    Medici, D., et al. "The upstream flow of a wind turbine: blockage effect." Wind Energy 14.5 (2011): 691-697.
    https://doi.org/10.1002/we.451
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
        """Bound the upstream axial deficit by slicing its spherical envelope.

        The sphere radius is set by the cutoff relative to the induction
        factor at the thrust cap.

        Parameters
        ----------
        x, D
            Nonpositive wake-frame distances and corresponding rotor diameters,
            in metres.
        ct_max
            Thrust cap for the induction factor that sets the sphere size.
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
        if a <= deficit_fraction:
            return np.zeros_like(x)
        fraction = deficit_fraction / a
        sphere_sq = (1 - fraction) ** 2 / (fraction * (2 - fraction))
        return D / 2 * np.sqrt(np.maximum(sphere_sq - (2 * x / D) ** 2, 0))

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

        # get x, y and z. Rounding for safe x < 0 condition
        x = np.round(wake_coos[..., 0], 12)
        y = wake_coos[..., 1]
        z = wake_coos[..., 2]
        r = np.sqrt(y**2 + z**2)
        r_sph = np.sqrt(r**2 + x**2)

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

        # get D
        D = self.get_data(
            FV.D,
            FC.STATE_TARGET_TPOINT,
            lookup="w",
            algo=algo,
            fdata=fdata,
            tdata=tdata,
            downwind_index=downwind_index,
        )

        active = ct > 1e-8
        if algo.has_max_wake_length:
            active &= np.abs(wake_coos[..., 0]) <= algo.max_wake_length_km * 1e3
        sp_sel = active & (x <= 0)
        ct_sel = ct[sp_sel]
        r_sph_sel = r_sph[sp_sel]
        R_sel = D[sp_sel] / 2
        xi = r_sph_sel / R_sel

        def add_wake(
            sp_sel: np.ndarray,
            wake_deltas: dict[str, np.ndarray],
            blockage: np.ndarray,
        ) -> None:
            """adds to wake deltas"""
            if self.has_vector_wind_superp:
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

        if np.any(sp_sel):
            induction = self.induction
            assert not isinstance(induction, str)
            blockage = induction.ct2a(ct_sel) * (1 + -xi / np.sqrt(1 + xi**2))
            add_wake(sp_sel, wake_deltas, -blockage)

        if not self.pre_rotor_only:
            sp_sel = (
                active & (x > 0) & (r > D / 2)
            )  # mirror in rotor plane and inverse blockage, but not directly behind rotor
            ct_sel = ct[sp_sel]
            r_sph_sel = r_sph[sp_sel]
            R_sel = D[sp_sel] / 2
            xi = r_sph_sel / R_sel
            if np.any(sp_sel):
                induction = self.induction
                assert not isinstance(induction, str)
                blockage = induction.ct2a(ct_sel) * (1 + -xi / np.sqrt(1 + xi**2))
                add_wake(sp_sel, wake_deltas, blockage)
        return None
