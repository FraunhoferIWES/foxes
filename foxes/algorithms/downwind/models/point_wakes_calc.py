from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
from typing import TYPE_CHECKING, Any, cast

from foxes.core import PointDataModel
from foxes.core.wake_frame import _targets_within_wake_length
import foxes.variables as FV
import foxes.constants as FC

if TYPE_CHECKING:
    from foxes.core import PointDataModelList, WakeModel
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.model import LoadedData


class PointWakesCalculation(PointDataModel):
    """
    This model calculates wake effects at points of interest.
    """

    def __init__(
        self,
        emodels: PointDataModelList | None = None,
        emodels_cpars: list[dict[str, Any]] | None = None,
        wake_models: list[WakeModel] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        emodels
            The extra evaluation models
        emodels_cpars
            The calculation parameters for extra models
        wake_models
            Specific wake models to be used
        """
        super().__init__()
        self.pvars: list[str] = []
        self.emodels = emodels
        self.emodels_cpars = [] if emodels_cpars is None else emodels_cpars
        self.wake_models = wake_models

    def sub_models(self) -> list[Any]:
        """
        List of all sub-models

        Returns
        -------
        smdls
            Names of all sub models

        """
        return [self.emodels] if self.emodels is not None else []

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
            It contains coordinate data, model variables, and additional data.
        force
            Overwrite existing data
        verbosity
            The verbosity level, 0 = silent

        Returns
        -------
        loaded_data
            The loaded data, containing keys "coords", "data_vars", and "extra_data".
            It contains coordinate data, model variables, and additional data.

        """
        loaded_data = super().initialize(algo, loaded_data, force, verbosity)
        self.pvars = algo.states.output_point_vars(algo)
        return loaded_data

    def output_point_vars(self, algo: Algorithm) -> list[str]:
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
        return self.pvars

    def calculate(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Calculate point wakes for one chunk.

        When a maximum wake length is configured, a source contributes to
        a target only if at least one of its points is within that distance
        in at least one state of the chunk.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The chunk's model data.
        fdata
            The source turbine data in downwind order.
        tdata
            The target point data, updated in place with wake effects.
        downwind_index
            The source turbine's downwind index. Use ``None`` to include
            all source turbines.

        Returns
        -------
        results
            Point data keyed by output variable, with dimensions
            ``(FC.STATE, FC.TARGET, FC.TPOINT)``.

        """

        def _contribute(
            gmodel: Any,
            tdata: TData,
            oi: int,
            wdeltas: dict[str, np.ndarray],
            wmodel: Any,
        ) -> None:
            """Helper function for contribution of wake deltas to wake results"""

            tsel = None
            wdeltas0 = wdeltas
            if algo.has_max_wake_length:
                tsel = _targets_within_wake_length(
                    tdata[FC.TARGETS],
                    fdata[FV.TXYH][:, oi],
                    algo.max_wake_length_km * 1e3,
                )
                if not tsel.any():
                    return
                if tsel.all():
                    # Isolate wake-frame metadata without copying the target arrays.
                    tdata = tdata.get_targets_subset(slice(None))
                    tsel = None
                else:
                    tdata = tdata.get_targets_subset(tsel)
                    wdeltas = {v: d[:, tsel, ...] for v, d in wdeltas0.items()}

            # compute contributions:
            gmodel.contribute_to_point_wakes(
                algo, mdata, fdata, tdata, oi, wdeltas, wmodel
            )

            # Copy updates from a partial selection back into the original buffer.
            if tsel is not None:
                for v in wdeltas0.keys():
                    wdeltas0[v][:, tsel, ...] = wdeltas[v]

        wmodels = (
            list(algo.wake_models.values())
            if self.wake_models is None
            else self.wake_models
        )
        pvrs = self.pvars + [FV.UV]
        for wmodel in wmodels:
            gmodel = algo.ground_models[wmodel.name]

            wdeltas = gmodel.new_point_wake_deltas(algo, mdata, fdata, tdata, wmodel)

            if len(set(pvrs).intersection(wdeltas.keys())):
                if downwind_index is None:
                    assert fdata.n_turbines is not None
                    for oi in range(fdata.n_turbines):
                        _contribute(gmodel, tdata, oi, wdeltas, wmodel)
                else:
                    _contribute(gmodel, tdata, downwind_index, wdeltas, wmodel)

                gmodel.finalize_point_wakes(algo, mdata, fdata, tdata, wdeltas, wmodel)

                for v in tdata.keys():
                    if v in wdeltas:
                        tdata[v] += wdeltas[v]

        if self.emodels is not None:
            self.emodels.calculate(
                algo,
                mdata,
                fdata,
                tdata,
                cast(list[dict[str, Any]], self.emodels_cpars),
            )

        return {v: tdata[v] for v in self.pvars}
