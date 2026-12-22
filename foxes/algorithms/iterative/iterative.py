from __future__ import annotations
# mypy: disable-error-code=override

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from xarray import Dataset

import foxes.constants as FC
from foxes.algorithms.downwind.downwind import Downwind
from foxes.algorithms.downwind.models.prepare_for_output import PrepareForOutput
from foxes.core import FarmDataModelList, Output, TurbineType
from foxes.utils import Dict

from . import models as mdls
from .models.convergence import _ConvergenceOutput

if TYPE_CHECKING:
    from foxes.core import Algorithm, MData
    from foxes.core.model import LoadedData


class Iterative(Downwind):
    """
    Iterative calculation of farm data.
    """

    @classmethod
    def get_model(cls, name: str) -> Any:
        """
        Get the algorithm specific model

        Parameters
        ----------
        name
            The model name

        Returns
        -------
        model
            The model

        """
        try:
            return getattr(mdls, name)
        except AttributeError:
            return super().get_model(name)

    def __init__(
        self,
        *args: Any,
        max_it: int | None = None,
        conv_crit: Any = "default",
        mod_cutin: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        args
            Arguments for Downwind
        max_it
            The maximal number of iterations
        conv_crit
            The convergence criteria
        mod_cutin
            Cut-in smoothing options. By default, smooth thrust curves on
            types that support it. Explicit requests for unsupported curves
            raise an error.
        kwargs
            Keyword arguments for Downwind
        """
        super().__init__(*args, **kwargs)

        self.max_it = max_it if max_it is not None else np.inf
        self.conv_crit = (
            self.get_model("DefaultConv")() if conv_crit == "default" else conv_crit
        )
        self.__prev_farm_results: Dataset | None = None
        self._it: int | None = None
        self._mlist: FarmDataModelList | None = None
        self._reamb = False
        self._urelax: Dict | None = None

        self._mod_cutin = dict(modify_ct=True, modify_P=False)
        self._mod_cutin_explicit = bool(mod_cutin)
        if mod_cutin:
            self._mod_cutin.update(mod_cutin)

        self.verbosity = self.verbosity - 1

    @property
    def farm_results_downwind(self) -> Dataset | None:
        """
        Gets the all-chunks farm results in downwind order
        from the previous iteration

        Returns
        -------
        fres
            The all-chunks farm results during calculations

        """
        return self.__prev_farm_results

    def prev_farm_results(self, mdata: MData | None = None) -> Dataset | None:
        """
        Farm results from the previous iteration, if available.

        Parameters
        ----------
        mdata
            The model data

        Returns
        -------
        prev_farm_results
            The previous iteration farm results, or ``None`` if not available

        """
        if mdata is not None:
            return super().prev_farm_results(mdata)
        if self.__prev_farm_results is not None:
            return self.__prev_farm_results
        else:
            return super().prev_farm_results(mdata)

    def set_urelax(self, entry_point: str, **urel: Any) -> None:
        """
        Sets under-relaxation parameters.

        Parameters
        ----------
        entry_point
            The entry point: first, pre_rotor, post_rotor,
            pre_wake, last
        urel
            The variables and their under-relaxation values

        """
        if self.initialized:
            raise ValueError("Attempt to set_urelax after initialization")
        if self._urelax is None:
            self._urelax = Dict(
                first={},
                pre_rotor={},
                post_rotor={},
                pre_wake={},
                last={},
            )
        self._urelax[entry_point].update(urel)

    def load_data(
        self,
        algo: Algorithm,
        loaded_data: LoadedData,
        force: bool = False,
        verbosity: int = 0,
    ) -> None:
        """
        Prepare algorithm-owned cut-in curves before initialization completes.

        Parameters
        ----------
        algo
            The calculation algorithm.
        loaded_data
            The model coordinates, variables and extra data for the calculation.
        force
            Overwrite existing data.
        verbosity
            The verbosity level, where 0 is silent.
        """
        super().load_data(algo, loaded_data, force=force, verbosity=verbosity)
        # Use one set of curves per type, without changing model-book data.
        assert self.farm_controller.turbine_types is not None
        turbine_types = {id(t): t for t in self.farm_controller.turbine_types}
        for turbine_type in turbine_types.values():
            if type(turbine_type).modify_cutin is not TurbineType.modify_cutin:
                turbine_type.modify_cutin(loaded_data=loaded_data, **self._mod_cutin)
            elif self._mod_cutin_explicit:
                turbine_type.modify_cutin(
                    modify_ct=self._mod_cutin["modify_ct"],
                    modify_P=self._mod_cutin["modify_P"],
                )

    @property
    def urelax(self) -> Dict | None:
        """
        Returns the under-relaxation parameters

        Returns
        -------
        urelax
            The under-relaxation parameters

        """
        return self._urelax

    @property
    def iterations(self) -> int | None:
        """
        The current iteration number

        Returns
        -------
        iterations
            The current iteration number

        """
        return self._it

    def init_states(self, force: bool = False) -> None:
        """
        Initialize states, if needed.

        Parameters
        ----------
        force
            Force initialization even if already initialized

        """
        super().init_states(force=force)
        if FC.STATE not in self.loaded_data["coords"]:
            self.loaded_data["coords"][FC.STATE] = self.states.index()

    def _collect_farm_models(
        self,
        calc_parameters: dict[str, dict[str, Any]],
        ambient: bool,
        output: Output | None = None,
    ) -> tuple[FarmDataModelList, list[dict[str, Any]]]:
        """
        Helper function that creates model list
        """
        # Final output preparation is independent of the intermediate wake chain.
        if self._final_run:
            mlist = FarmDataModelList(models=[])
            calc_pars: list[dict[str, Any]] = []
            self._add_turbine_evaluation_models(
                mlist, calc_pars, calc_parameters, selection_in_farm_order=True
            )
            model = self.get_model("PrepareForOutput")(output=output)
            mlist.append(model)
            calc_pars.append({})
            return mlist, calc_pars

        # Keep every physical field in downwind order between iterations.
        if self._it == 0:
            self._mlist0, self._calc_pars0 = super()._collect_farm_models(
                calc_parameters=calc_parameters,
                ambient=ambient,
                output=output,
            )
            preparation = self._mlist0.models[-1]
            assert isinstance(preparation, PrepareForOutput)
            preparation.reorder = False

            n = 0
            if self._urelax is not None:
                if len(self._urelax["first"]):
                    self._mlist0.insert(0, mdls.URelax(**self._urelax["first"]))
                    self._calc_pars0.insert(0, {})
                    self._reamb = True
                    n += 1

                if len(self._urelax["pre_rotor"]):
                    self._mlist0.insert(2 + n, mdls.URelax(**self._urelax["pre_rotor"]))
                    self._calc_pars0.insert(2 + n, {})
                    self._reamb = True
                    n += 1

                if len(self._urelax["post_rotor"]):
                    self._mlist0.insert(
                        4 + n, mdls.URelax(**self._urelax["post_rotor"])
                    )
                    self._calc_pars0.insert(4 + n, {})
                    self._reamb = True
                    n += 1

                if len(self._urelax["pre_wake"]):
                    fwcalc = self._mlist0.models[5 + n]
                    assert isinstance(fwcalc, mdls.FarmWakesCalculation)
                    fwcalc.urelax = mdls.URelax(**self._urelax["pre_wake"])

                if len(self._urelax["last"]):
                    self._mlist0.append(mdls.URelax(**self._urelax["last"]))
                    self._calc_pars0.append({})

            return self._mlist0, self._calc_pars0

        elif ambient or self._reamb:
            return self._mlist0, self._calc_pars0

        else:
            # prepare:
            calc_pars = []
            mlist = FarmDataModelList(models=[])

            # Keep convergence calculations in downwind order.
            urelax = None
            if self._urelax is not None and len(self._urelax["pre_wake"]):
                urelax = mdls.URelax(**self._urelax["pre_wake"])

            mlist.models.append(
                self.get_model("FarmWakesCalculation")(
                    urelax=urelax,
                    reorder_mdata=True,
                )
            )
            calc_pars.append(calc_parameters.get(mlist.models[-1].name, {}))

            # Apply final relaxation without executing requested output models.
            if self._urelax is not None and len(self._urelax["last"]):
                mlist.append(mdls.URelax(**self._urelax["last"]))
                calc_pars.append({})

            return mlist, calc_pars

    def _calc_farm_vars(self, mlist: FarmDataModelList) -> None:
        """Helper function that gathers the farm variables"""
        if self._it == 0:
            super()._calc_farm_vars(mlist)

    def _launch_parallel_farm_calc(
        self,
        mlist: FarmDataModelList,
        *data: Any,
        **kwargs: Any,
    ) -> Dataset:
        """Run farm chunks with convergence history or explicit supplied data.

        Parameters
        ----------
        mlist
            Initialized farm-model chain for the current pass.
        data
            Input datasets forwarded to the base algorithm.
        kwargs
            Engine calculation options. Supplying ``farm_data`` bypasses
            convergence-history injection and preserves the caller's selection.

        Returns
        -------
        results
            Base-algorithm output results in deterministic chunk order.

        Raises
        ------
        ValueError
            If unconverged-state selection requires unavailable previous results
            or previous results have duplicate state labels.

        Notes
        -----
        Intermediate passes may narrow the caller's selection to unconverged
        states. The final pass evaluates the full caller selection. Previous
        results travel through chunk metadata without mutating running models.
        """
        # Output-only runs provide their own data and bypass convergence state.
        if "farm_data" in kwargs:
            return super()._launch_parallel_farm_calc(mlist, *data, **kwargs)

        prev_fres = self.__prev_farm_results
        sel = kwargs.pop("sel", None)
        if (
            not self._final_run
            and self.conv_crit is not None
            and self.conv_crit.conv_states is not None
        ):
            if prev_fres is None:
                raise ValueError("Missing previous farm results for state selection")
            state_index = prev_fres.get_index(FC.STATE)
            if not state_index.is_unique:
                raise ValueError(
                    "Iterative state selection requires unique state labels"
                )
            sel = {
                **(sel or {}),
                FC.STATE: state_index[~self.conv_crit.conv_states].tolist(),
            }

        # Pass previous data through chunk metadata without mutating running models.
        extra_data = {**kwargs.pop("extra_data", {}), FC.ITERATIVE_FARM_PASS: True}
        return super()._launch_parallel_farm_calc(
            mlist,
            *data,
            farm_data=prev_fres,
            iterative=True,
            sel=sel,
            extra_data=extra_data,
            **kwargs,
        )

    @property
    def final_iteration(self) -> bool:
        """
        Flag for the final iteration

        Returns
        -------
        final_iteration
            Flag for the final iteration

        """
        return self._final_run

    def calc_farm(
        self,
        outputs: str | Output | list[str | Output] | None = "farm_results",
        finalize: bool = True,
        ret_dwnd_order: bool = False,
        ret_dict: bool = False,
        **kwargs: Any,
    ) -> Any:
        """
        Calculate farm data.

        Parameters
        ----------
        outputs
            Output models or model-book names, as in ``Downwind.calc_farm``.
            ``None`` disables final output, not intermediate convergence data.
            Requested models are initialized and executed only in the final
            evaluation pass, after the convergence loop. Intermediate iterations
            use a separate internal collector and never write requested outputs.
        finalize
            Flag for finalization after calculation
        ret_dwnd_order
            Also return the results in downwind order
        ret_dict
            Preserve the final output's result-name mapping, including a sole
            result. Internal convergence data remains a dataset.
        kwargs
            Arguments for ``Downwind.calc_farm``, including ``ambient``.
            Intermediate iterations retain all ordinary and ambient fields.

        Returns
        -------
        results
            Final output values following ``Downwind.calc_farm``. A sole output
            result is unwrapped unless ``ret_dict`` is true. When
            ``ret_dwnd_order`` is true, return this value followed by the
            internal downwind-order dataset on ``(FC.STATE, FC.TURBINE)``.

        """
        # Isolate convergence data from requested outputs until the final pass.
        convergence_output = _ConvergenceOutput()
        fres = None
        self._it = -1
        self._final_run = False
        fres_dwnd = None
        iteration_kwargs = kwargs
        assert self._it is not None
        while self._it < self.max_it:
            self._it += 1

            self.print(f"\nAlgorithm {self.name}: Iteration {self._it}\n", vlim=0)

            subs = self.conv_crit is not None and self.conv_crit.conv_states is not None
            if subs:
                chunk_store0 = deepcopy(self.chunk_store)

            self.__prev_farm_results = fres
            iteration_results = super().calc_farm(
                outputs=convergence_output,
                finalize=False,
                clear_mem=False,
                **iteration_kwargs,
            )
            if not isinstance(iteration_results, Dataset):
                raise TypeError(
                    f"{self.name}: Convergence requires collected farm results"
                )
            fres = iteration_results
            if np.any(np.isnan(fres["REWS"].values)):
                raise Exception("NaN encountered in REWS during iteration")

            # in case of states subset selection, fill up to full states size:
            if subs and self.__prev_farm_results is not None:
                self.reset_chunk_store(chunk_store0)
                del chunk_store0

                dvars = {}
                for v, d in fres.data_vars.items():
                    if d.dims[0] == FC.STATE:
                        dvars[v] = self.__prev_farm_results[v].copy(deep=True)
                        dvars[v].loc[d[FC.STATE], ...] = d.values
                    else:
                        dvars[v] = d
                fres = Dataset(
                    coords=self.__prev_farm_results.coords,
                    data_vars=dvars,
                )
                del dvars

            fres_dwnd = fres
            if self.conv_crit is not None:
                if self.eval_conv_block():
                    self.print(f"{self.name}: Convergence blocked", vlim=0)
                else:
                    conv = self.conv_crit.check_converged(
                        self,
                        self.__prev_farm_results,
                        fres,
                        verbosity=self.verbosity + 1,
                    )
                    if conv and subs:
                        self.print(
                            f"{self.name}: Convergence reached, re-running full states set",
                            vlim=0,
                        )
                    elif conv:
                        self.print(
                            f"\nAlgorithm {self.name}: Convergence reached.\n", vlim=0
                        )
                        break

        # final run, recovers farm order of results:
        self.print("Starting final run", vlim=0)
        self._final_run = True
        self.__prev_farm_results = fres
        if self.conv_crit is not None:
            self.conv_crit._conv_states = None
        fres = super().calc_farm(
            outputs=outputs, finalize=False, ret_dict=ret_dict, **kwargs
        )

        # finalize models:
        if finalize:
            self.print("\n", vlim=0)
            self.finalize()
            for m in self._mlist0.models:
                if m not in self.sub_models():
                    m.finalize(self, self.verbosity - 1)
            del self._mlist0, self._calc_pars0

        if ret_dwnd_order:
            return fres, fres_dwnd
        else:
            return fres
