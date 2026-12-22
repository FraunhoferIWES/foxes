from __future__ import annotations

import numpy as np
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast
from numpy.typing import ArrayLike

from foxes.config import config
from foxes.core import Model, WakeModel, WindVectorWakeSuperposition
from foxes.utils import new_instance
import foxes.variables as FV

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.model import LoadedData


class SingleTurbineWakeModel(WakeModel):
    """
    Abstract base class for wake models that represent
    a single turbine wake

    Single turbine wake models depend on superposition models.
    """

    def __init__(
        self,
        wind_superposition: str | None = None,
        other_superpositions: dict[str, str] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        wind_superposition
            The wind superposition model name (vector or compenent model),
            will be looked up in model book
        other_superpositions
            The superpositions for other than (ws, wd) variables.
            Key: variable name str, value: The wake superposition
            model name, will be looked up in model book
        """
        super().__init__()
        self.wind_superposition = wind_superposition
        self.other_superpositions = (
            {} if other_superpositions is None else dict(other_superpositions)
        )
        self.vec_superp: Any | None = None
        self.superp: dict[str, Any] = {}

        for v in [FV.WS, FV.WD]:
            assert v not in self.other_superpositions, (
                f"Wake model '{self.name}': Found variable '{v}' among 'other_superposition' keyword, use 'wind_superposition' instead"
            )

        self.__has_vector_superp = False

    @property
    def has_vector_wind_superp(self) -> bool:
        """
        This model uses a wind vector superposition

        Returns
        -------
        has_vector_wind_superp
            Flag for wind vector superposition

        """
        return self.__has_vector_superp

    def sub_models(self) -> list[Model]:
        """
        List of all sub-models

        Returns
        -------
        smdls
            Names of all sub models

        """
        w: list[Model] = (
            [cast(Model, self.vec_superp)] if self.vec_superp is not None else []
        )
        return w + list(self.superp.values())

    def get_envelope(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        *,
        ct_max: float = 1.0,
        ti_max: float = 0.5,
        k_max: float = 0.3,
        amb_ti_min: float = 0.001,
        sigmas: float = 4.0,
        deficit_fraction: float = 0.001,
    ) -> Callable[[ArrayLike], np.ndarray]:
        """Bind the model's radius function to the farm chunk.

        Parameters
        ----------
        algo
            Algorithm with this wake model initialized.
        mdata
            Model data for the current chunk.
        fdata
            Farm data containing rotor diameters on the state and turbine axes.
        ct_max
            Upper bound on source thrust coefficient.
        ti_max
            Upper bound on source or centreline turbulence intensity as a
            fraction, depending on the model.
        k_max
            Upper bound on the dimensionless growth coefficient.
        amb_ti_min
            Lower bound on ambient turbulence intensity as a fraction.
        sigmas
            Positive, finite number of standard deviations at the Gaussian edge.
        deficit_fraction
            Minimum upstream axial deficit as a fraction of inflow wind speed.

        Returns
        -------
        radius
            Function of signed axial distance in metres. Its output is a radius
            in metres for each state, source turbine, and supplied sample.

        Raises
        ------
        NotImplementedError
            If the wake model does not provide an envelope radius.

        See Also
        --------
        foxes.core.wake_model.WakeModel.get_envelope
            Input bounds, distance dimensions and numerical conventions.

        Notes
        -----
        The function retains a copy of the rotor diameters, not the farm
        data container.
        """
        if type(self)._envelope_radius is SingleTurbineWakeModel._envelope_radius:
            return super().get_envelope(algo, mdata, fdata)

        if not self.initialized:
            raise RuntimeError(
                f"{self.name}: Initialize the wake model before binding an envelope"
            )
        if not (
            0 <= ct_max <= 1
            and ti_max >= 0
            and k_max >= 0
            and 0 <= amb_ti_min <= ti_max
            and np.isfinite(amb_ti_min)
            and 0 < deficit_fraction <= 1
        ):
            raise ValueError(f"{self.name}: Invalid wake envelope input bounds")
        if not (np.isfinite(sigmas) and sigmas > 0):
            raise ValueError(f"{self.name}: sigmas must be finite and positive")

        if FV.D not in fdata:
            raise ValueError(f"{self.name}: Wake envelope requires rotor diameters")
        D = np.array(fdata[FV.D], dtype=config.dtype_double, copy=True)
        if D.ndim != 2 or not np.all(np.isfinite(D) & (D > 0)):
            raise ValueError(f"{self.name}: Expected positive state-turbine diameters")

        downstream = self.affects_downwind
        calc_radius = self._envelope_radius
        name = self.name

        def radius(x: ArrayLike) -> np.ndarray:
            """Evaluate the bound at signed wake-frame distances.

            Parameters
            ----------
            x
                Distance in metres. Use a scalar for all sources or an array
                with leading state and turbine axes.

            Returns
            -------
            radii
                Radii in metres with the input array shape, or the farm shape
                for a scalar distance.
            """
            points = np.asarray(x, dtype=config.dtype_double)
            if points.ndim == 0:
                points = np.broadcast_to(points, D.shape)
            if points.ndim < 2 or points.shape[:2] != D.shape:
                raise ValueError(
                    f"{name}: Expected x with leading state-turbine shape {D.shape}, "
                    f"got {points.shape}"
                )
            if not np.all(np.isfinite(points)):
                raise ValueError(f"{name}: Wake envelope distances must be finite")

            out = np.zeros_like(points)
            active = points >= 0 if downstream else points <= 0
            if ct_max > 1e-8 and np.any(active):
                diameters = np.broadcast_to(
                    D.reshape(D.shape + (1,) * (points.ndim - 2)), points.shape
                )
                widths = calc_radius(
                    points[active],
                    diameters[active],
                    ct_max=ct_max,
                    ti_max=ti_max,
                    k_max=k_max,
                    amb_ti_min=amb_ti_min,
                    sigmas=sigmas,
                    deficit_fraction=deficit_fraction,
                )
                if not np.all(widths >= 0):
                    raise ValueError(f"{name}: Invalid radius from the wake envelope")
                out[active] = widths
            return out

        return radius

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
        """Evaluate the model radius in metres for aligned source samples.

        Parameters
        ----------
        x
            Signed axial distances in metres on the modeled side, flattened
            into a one-dimensional array.
        D
            Rotor diameters in metres, aligned with ``x``.
        ct_max
            Upper bound on source thrust coefficient.
        ti_max
            Upper bound on turbulence intensity as a fraction.
        k_max
            Upper bound on the dimensionless wake growth coefficient.
        amb_ti_min
            Lower bound on ambient turbulence intensity as a fraction.
        sigmas
            Number of standard deviations at the Gaussian edge.
        deficit_fraction
            Minimum upstream axial deficit as a fraction of inflow wind speed.

        Returns
        -------
        radii
            One envelope radius in metres per sample, aligned with ``x``.
            An infinite radius indicates that a finite bound is unavailable.

        Raises
        ------
        NotImplementedError
            If the wake model does not provide an envelope radius.
        """
        raise NotImplementedError(f"{self.name}: Envelope radius is not implemented")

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
        self.superp = {
            v: algo.mbook.wake_superpositions[s]
            for v, s in self.other_superpositions.items()
        }

        if self.wind_superposition is not None:
            self.vec_superp = algo.mbook.wake_superpositions[self.wind_superposition]
            self.__has_vector_superp = isinstance(
                self.vec_superp, WindVectorWakeSuperposition
            )
            if self.__has_vector_superp:
                self._has_uv = True
            else:
                self.superp[FV.WS] = self.vec_superp
                self.vec_superp = None

        return super().initialize(
            algo=algo,
            loaded_data=loaded_data,
            force=force,
            verbosity=verbosity,
        )

    def finalize_wake_deltas(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        wake_deltas: dict[str, np.ndarray],
    ) -> None:
        """
        Finalize the wake calculation.

        Modifies wake_deltas on the fly.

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
        wake_deltas
            The wake deltas object at the selected target
            turbines. Keys are variable names and values are arrays
            with shape (n_states, n_targets, n_tpoints)

        """
        for v in wake_deltas.keys():
            if v != FV.UV:
                try:
                    wake_deltas[v] = self.superp[v].calc_final_wake_delta(
                        algo, mdata, fdata, tdata, v, wake_deltas[v]
                    )
                except KeyError:
                    raise KeyError(
                        f"Wake model '{self.name}': Variable '{v}' appears to be modified, missing superposition model"
                    )

        if FV.UV in wake_deltas:
            assert self.has_vector_wind_superp, (
                f"{self.name}: Expecting wind vector superposition, got '{self.wind_superposition}'"
            )
            vec_superp = self.vec_superp
            assert vec_superp is not None
            dws, dwd = vec_superp.calc_final_wake_delta_uv(
                algo, mdata, fdata, tdata, wake_deltas.pop(FV.UV)
            )

            wake_deltas[FV.WS] = dws
            wake_deltas[FV.WD] = dwd


class TurbineInductionModel(SingleTurbineWakeModel):
    """
    Abstract base class for turbine induction models.
    """

    @property
    def affects_downwind(self) -> bool:
        """
        Flag for downwind or upwind effects
        on other turbines

        Returns
        -------
        affects_downwind
            Flag for downwind effects by this model

        """
        return False

    @classmethod
    def new(
        cls,
        wmodel_type: str,
        *args: Any,
        **kwargs: Any,
    ) -> TurbineInductionModel:
        """
        Run-time turbine induction model factory.

        Parameters
        ----------
        wmodel_type
            The selected derived class name
        args
            Additional parameters for constructor
        kwargs
            Additional parameters for constructor

        """
        return cast(
            TurbineInductionModel, new_instance(cls, wmodel_type, *args, **kwargs)
        )
