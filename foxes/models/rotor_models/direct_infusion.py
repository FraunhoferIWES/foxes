from __future__ import annotations
# mypy: disable-error-code=override

import numpy as np
from typing import TYPE_CHECKING, Any, cast

from foxes.core import TData
import foxes.variables as FV
import foxes.constants as FC

from .centre import CentreRotor

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData


class DirectMDataInfusion(CentreRotor):
    """
    Direct data infusion of data stored under mdata.
    """

    def __init__(
        self,
        svars2mdvars: dict[str, str] | None = None,
        mdata_vars: list[str] | None = None,
        turbine_coord: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        svars2mdvars
            A mapping of state variables to mdata variables.
        mdata_vars
            The mdata variables to be used for infusion. By default,
            all mdata variables are searched.
        turbine_coord
            The mdata coordinate that represents turbine names. By default,
            the second coordinate is used as a candidate if the mdata variable
            has three dimensions. A custom dimension must be in original
            farm order; the standard turbine dimension is reordered upstream.
        kwargs
            Additional parameters for RotorModel class
        """
        super().__init__(**kwargs)
        self.svars2mdvars = None if svars2mdvars is None else dict(svars2mdvars)
        self.mdata_vars = mdata_vars
        self.turbine_coord = turbine_coord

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
        # Resolve optional mappings for this run without changing the configuration.
        if self.calc_vars is None:
            vrs = (
                algo.states.output_point_vars(algo)
                if self.svars2mdvars is None
                else self.svars2mdvars
            )
            calc_vars = [v for v in vrs if v not in (FV.WS, FV.WEIGHT)]
            if FV.WS in vrs and FV.REWS not in calc_vars:
                calc_vars.append(FV.REWS)
            if algo.farm_controller.needs_rews2() and FV.REWS2 not in calc_vars:
                calc_vars.append(FV.REWS2)
            if algo.farm_controller.needs_rews3() and FV.REWS3 not in calc_vars:
                calc_vars.append(FV.REWS3)
            calc_vars.sort()
        else:
            calc_vars = list(self.calc_vars)
        input_vars = self.input_variables()
        calc_vars = [v for v in calc_vars if v not in input_vars]
        if FV.WEIGHT not in calc_vars:
            calc_vars.append(FV.WEIGHT)
        return calc_vars

    def calculate(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        rpoints: np.ndarray | None = None,
        rpoint_weights: np.ndarray | None = None,
        store: bool = False,
        downwind_index: int | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Calculate ambient rotor effective results.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        rpoints
            The rotor points, or None for automatic for
            this rotor. Shape: (n_states, n_turbines, n_rpoints, 3)
        rpoint_weights
            The rotor point weights, or None for automatic
            for this rotor. Shape: (n_rpoints,)
        store
            Store ambient rotor-point results. With ``downwind_index``, update
            only that turbine's cached data.
        downwind_index
            Only compute for index in the downwind order

        Returns
        -------
        results
            results dict. Keys: Variable name str. Values:
            Results have shape (n_states, n_turbines)

        """
        self.ensure_output_vars(algo, fdata)

        # Reuse coordinates when provided and otherwise build only the selection.
        if rpoints is None and FC.ROTOR_POINTS in mdata:
            rpoints = mdata[FC.ROTOR_POINTS]
        if rpoints is None:
            rpoints = self.get_rotor_points(algo, mdata, fdata, downwind_index)
        elif downwind_index is not None:
            rpoints = rpoints[:, downwind_index, None]
        if rpoint_weights is None:
            rpoint_weights = (
                mdata[FC.TWEIGHTS]
                if FC.TWEIGHTS in mdata
                else self.rotor_point_weights()
            )
        assert isinstance(rpoint_weights, np.ndarray)
        if store and downwind_index is None:
            algo.add_to_chunk_store(
                FC.ROTOR_WEIGHTS,
                rpoint_weights,
                dims=(FC.ROTOR_POINT,),
                mdata=mdata,
            )

        tdata = cast(TData, TData.from_tpoints(rpoints, rpoint_weights))
        sres = {}
        mdvs = self.mdata_vars if self.mdata_vars is not None else list(mdata.keys())
        mapping = (
            {v: v for v in algo.states.output_point_vars(algo)}
            if self.svars2mdvars is None
            else dict(self.svars2mdvars)
        )
        mapping.setdefault(FV.WEIGHT, FV.WEIGHT)
        for v, w in mapping.items():
            tdata.add(
                v,
                data=np.full_like(rpoints[..., 0], np.nan),
                dims=(FC.STATE, FC.TARGET, FC.TPOINT),
            )

            # check fixed variables
            if hasattr(algo.states, "fixed_vars") and v in algo.states.fixed_vars:
                tdata[v][:] = algo.states.fixed_vars[v]
                sres[v] = tdata[v]
                continue

            # search in mdata variables
            tcoord = self.turbine_coord
            for mdv in mdvs:
                assert mdv in mdata and mdv in mdata.dims, (
                    f"Rotor '{self.name}': mdata variable '{mdv}' not found in mdata {list(mdata.keys())} with dims {list(mdata.dims.keys())}"
                )
                mdat = mdata[mdv]
                dims = mdata.dims[mdv]

                # skip coordinates in the search:
                if not dims or dims == (mdv,):
                    continue

                # find variable index in last data array dimension
                vc = dims[-1]
                assert vc in mdata and vc in mdata.dims and mdata.dims[vc] == (vc,), (
                    f"Rotor '{self.name}': mdata coordinate '{vc}' not in mdata or wrong dimensions {mdata.dims}, expected '{(vc,)}'"
                )
                vrs = list(mdata[vc])
                if w in vrs:
                    i = vrs.index(w)
                    mdat = mdat[..., i]
                    dims = dims[:-1]

                    # pure state dependent variable
                    if dims == (FC.STATE,):
                        tdata[v][:] = mdat[:, None, None]

                    # state and turbine dependent variable
                    elif len(dims) == 2 and dims[0] == FC.STATE:
                        assert mdat.shape[1] == mdata.n_turbines, (
                            f"Rotor '{self.name}': mdata variable '{mdv}' has dimensions {dims} and unexpected shape {mdat.shape} for variable '{w}', expected ({mdata.n_states}, {mdata.n_turbines}) for this wind farm with {mdata.n_turbines} turbines"
                        )
                        if tcoord is None:
                            tcoord = dims[1]
                        assert dims[1] == tcoord, (
                            f"Rotor '{self.name}': mdata variable '{mdv}' has unexpected dimensions {dims} for variable '{w}', expected ({FC.STATE}, {tcoord})"
                        )

                        if dims[1] != FC.TURBINE:
                            order = fdata[FV.ORDER]
                            if downwind_index is not None:
                                order = order[:, downwind_index, None]
                            mdat = np.take_along_axis(mdat, order, axis=1)
                        elif downwind_index is not None:
                            mdat = mdat[:, downwind_index, None]
                        tdata[v][:] = mdat[:, :, None]

                    else:
                        if tcoord is None:
                            tcoord = "<turbine>"
                        raise ValueError(
                            f"Rotor '{self.name}': mdata variable '{mdv}' has unexpected dimensions {dims} for variable '{w}' at position {i}, expected ({FC.STATE},) or ({FC.STATE}, {tcoord})"
                        )

                    sres[v] = tdata[v]
                    break

            if v not in sres:
                if v == FV.WEIGHT and w == FV.WEIGHT:
                    for key in (algo.states.var(FV.WEIGHT), FV.WEIGHT):
                        if key in mdata and mdata.dims[key] == (FC.STATE,):
                            tdata[v][:] = mdata[key][:, None, None]
                            break
                    else:
                        n_states = algo.n_states
                        assert n_states is not None, (
                            f"Rotor '{self.name}': algo.n_states is not set"
                        )
                        tdata[v][:] = 1 / n_states
                else:
                    raise ValueError(
                        f"Rotor '{self.name}': mdata variable '{w}' not found in any of the mdata variables {mdvs}"
                    )

        if FV.WEIGHT not in tdata:
            raise KeyError(f"Rotor '{self.name}': Missing '{FV.WEIGHT}' in tdata")

        if store:
            # Keep the singleton turbine axis on both sides of the cache update.
            s = None if downwind_index is None else np.s_[:, [downwind_index], ...]
            algo.add_to_chunk_store(
                FC.ROTOR_POINTS,
                rpoints,
                dims=(FC.STATE, FC.TURBINE, FC.ROTOR_POINT, FC.XYH),
                mdata=mdata,
                subset=s,
            )
            algo.add_to_chunk_store(
                FC.AMB_ROTOR_RES,
                sres,
                dims=(FC.STATE, FC.TURBINE, FC.ROTOR_POINT),
                mdata=mdata,
                subset=s,
            )
            if (
                downwind_index is None
                or algo.get_from_chunk_store(FC.WEIGHT_RES, mdata=mdata).shape[1] > 1
            ):
                algo.add_to_chunk_store(
                    FC.WEIGHT_RES,
                    tdata[FV.WEIGHT],
                    dims=(FC.STATE, FC.TURBINE, FC.ROTOR_POINT),
                    mdata=mdata,
                    subset=s,
                )

        self.eval_rpoint_results(
            algo,
            mdata,
            fdata,
            tdata,
            rpoint_weights,
            downwind_index,
            copy_to_ambient=True,
        )

        return {v: fdata[v] for v in self.output_farm_vars(algo)}
