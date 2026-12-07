"""State-wise line plots of farm results for selected turbines."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np

import foxes.constants as FC
import foxes.variables as FV
from foxes.utils import Dict

from ._get_fig import _close_new_figures_on_error
from ._variable_info import get_data_info
from .state_turbine_table import StateTurbineTable

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from xarray import DataArray, Dataset

    from foxes.core import Algorithm


class StateTurbinePlot(StateTurbineTable):
    """Line plot of a farm variable against zero-based state position.

    Each selected turbine has a trace. With supplied farm results, the state
    axis follows the order of the supplied dataset, not its state labels.

    Raises
    ------
    ValueError
        If the turbine positions are empty or not nonnegative integers.
    """

    def __init__(
        self,
        variable: str = FV.REWS,
        turbines: Sequence[int] | None = None,
        plot_pars: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        variable
            Farm variable with state and turbine dimensions.
        turbines
            Zero-based positions in original farm order, in the desired legend
            order. ``None`` selects all turbines.
        plot_pars
            ``ax`` for an existing axes, ``figsize`` for a new figure, and
            styling options for ``Axes.plot``.
        kwargs
            Common output options such as ``result_name``, ``show`` and ``nofig``.
        """
        # Select turbines before materializing supplied farm fields.
        isel = {}
        if turbines is not None:
            indices = list(turbines)
            if not indices or any(
                isinstance(i, bool) or not isinstance(i, Integral) or i < 0
                for i in indices
            ):
                raise ValueError(
                    "StateTurbinePlot: Expected nonempty, nonnegative turbine indices"
                )
            isel[FC.TURBINE] = indices
        super().__init__(variables=[variable], isel=isel, image_only=True, **kwargs)
        self.variable = variable
        self.plot_pars = {} if plot_pars is None else dict(plot_pars)

    def get_initial_collected_results(
        self,
        algo: Algorithm,
        model_data: Dataset | None = None,
        farm_data: Dataset | None = None,
        point_data: Dataset | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Store plotting options in the parent-side results alongside the table."""
        results = super().get_initial_collected_results(
            algo, model_data, farm_data, point_data, extra_data
        )
        dict.update(results, {self.var("plot_pars"): self.plot_pars})
        return results

    def set_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Keep plot options, including caller axes, off workers."""
        super().set_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            data_stash[self.name]["plot_pars"] = self.plot_pars
            del self.plot_pars

    def unset_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Restore plot options after execution."""
        super().unset_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            self.plot_pars = data_stash[self.name].pop("plot_pars")

    def process(
        self, algo: Algorithm, data: Dataset, output_results: Dict[str, Any]
    ) -> Axes:
        """Plot the selected state-turbine field on the parent.

        Parameters
        ----------
        algo
            Executing algorithm; no additional science is performed.
        data
            Farm fields in original farm and state order.
        output_results
            Run-local table and plotting options.

        Returns
        -------
        axes
            The Matplotlib axes containing the traces.

        Raises
        ------
        ValueError
            If the selected field is empty or lacks state and turbine dimensions.
        """
        plot_pars = output_results.pop(self.var("plot_pars"))
        output_results.pop(self.var("write_pars"))
        positions = output_results.pop(self.var("turbine_positions"), None)
        field = self._table(data, output_results)[self.variable]
        if set(field.dims) != {FC.STATE, FC.TURBINE} or not all(field.shape):
            raise ValueError(
                f"{self.name}: Plot requires a nonempty state/turbine field"
            )
        turbines = (
            field.get_index(FC.TURBINE).to_numpy() if positions is None else positions
        )
        return self._plot(field, turbines, plot_pars)

    def _plot(
        self, field: DataArray, turbines: np.ndarray, plot_pars: dict[str, Any]
    ) -> Axes:
        """Draw the collected field without modifying caller options."""
        options = dict(plot_pars)
        ax = options.pop("ax", None)
        figsize = options.pop("figsize", None)
        states = np.arange(field.sizes[FC.STATE])
        values = field.transpose(FC.TURBINE, FC.STATE).to_numpy()
        _, ylabel = get_data_info(self.variable, field.attrs.get("units"))

        # Draw by position rather than timestamp, matching the dynamic-wake trace.
        with _close_new_figures_on_error():
            if ax is None:
                _, ax = plt.subplots(figsize=figsize)
            for turbine, trace in zip(turbines, values, strict=True):
                ax.plot(states, trace, **{"label": f"Turbine {turbine}", **options})
            ax.set(xlabel="State", ylabel=ylabel)
            ax.legend()
            self._show_figures()
        return ax
