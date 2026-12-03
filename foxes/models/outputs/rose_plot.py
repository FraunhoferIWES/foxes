"""Constructor-defined wind-rose frequencies and binned field plots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

import foxes.constants as FC
import foxes.variables as FV

from ._get_fig import _close_new_figures_on_error
from ._rose import _bins_get_figure, _rose_get_figure
from ._rose_output import RoseOutput
from ._variable_info import get_data_info

if TYPE_CHECKING:
    from xarray import Dataset

    from foxes.core import Algorithm
    from foxes.utils import Dict


class RosePlotOutput(RoseOutput):
    """Collect weighted frequencies for one constructor-defined wind rose.

    Configure frequency bins, data location and optional rendering.
    """

    get_data_info = staticmethod(get_data_info)

    def _creates_figures(self) -> bool:
        """Keep numerical roses enabled independently of figure suppression."""
        return self.plot or super()._creates_figures()

    def __init__(
        self,
        wd_sectors: int = 12,
        ws_var: str = FV.AMB_REWS,
        ws_bins: Sequence[float] = (0, 5, 10, 15, 20, 25),
        wd_var: str = FV.AMB_WD,
        turbine: int = 0,
        point: int = 0,
        use_points: bool = False,
        add_inf: bool = False,
        plot: bool = True,
        to_file: str | None = None,
        plot_pars: dict[str, Any] | None = None,
        show: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        wd_sectors
            Positive number of evenly spaced wind-direction sectors.
        ws_var
            Wind-speed field used for binning.
        ws_bins
            Strictly increasing wind-speed bin edges in metres per second.
        wd_var
            Wind-direction field in degrees.
        turbine
            Farm-order turbine index for farm data.
        point
            Zero-based position in the input point order, independent of labels.
            Negative positions count from the end.
        use_points
            Read point rather than farm fields.
        add_inf
            Append an infinite final speed edge if one is not already present.
        plot
            Return polar axes and frequency data when enabled; otherwise return
            only the frequency dataset.
        to_file
            Optional figure filename.
        plot_pars
            Matplotlib axes, legend, colour and title options.
        show
            Display the completed rose until its window closes, after writing
            any configured figure file. Numerical mode and ``nofig`` suppress it.
        kwargs
            Common output paths and result-name configuration.
        """
        # Constructors retain only decisions, not states, algorithms or datasets.
        super().__init__(use_points=use_points, show=show, **kwargs)
        self.wd_sectors = wd_sectors
        self.ws_var = ws_var
        self.ws_bins = tuple(ws_bins)
        self.wd_var = wd_var
        self.turbine = turbine
        self.point = point
        self.add_inf = add_inf
        self.plot = plot
        self.to_file = to_file
        self.plot_pars = {} if plot_pars is None else dict(plot_pars)
        self.result_dimension = FC.POINT if use_points else FC.TURBINE

    def _contraction(self) -> str:
        return "frequency"

    def process(
        self, algo: Algorithm, data: Dataset, output_results: Dict[str, Any]
    ) -> Any:
        """Create the configured frequency dataset and optional polar figure.

        Parameters
        ----------
        algo
            Executing algorithm.
        data
            Run-local frequency dataset already combined from worker histograms.
        output_results
            Run-owned results containing this rose's plotting options and axes.

        Returns
        -------
        result
            Frequency dataset, or ``(axes, dataset)`` when plotting is enabled.

        Notes
        -----
        Failed rendering, saving or display closes newly opened figures only.
        """
        plot_pars = output_results.pop(self.var("plot_pars"))
        if not self.plot or self.nofig:
            return data
        with _close_new_figures_on_error():
            axes, result = _rose_get_figure(
                data,
                self,
                ws_var=self.ws_var,
                wd_var=self.wd_var,
                ret_data=True,
                **plot_pars,
            )
            if self.to_file is not None:
                axes.figure.savefig(self.get_fpath(self.to_file), bbox_inches="tight")
            self._show_figures()
        return axes, result


class StatesRosePlotOutput(RosePlotOutput):
    """Evaluate the executing algorithm's states at one configured location.

    Configure one state-evaluation location without running a calculation.
    """

    def __init__(self, point: Sequence[float], **kwargs: Any) -> None:
        """
        Parameters
        ----------
        point
            Three coordinates ``(x, y, z)`` in metres.
        kwargs
            Rose binning, rendering and common output configuration.
        """
        kwargs.setdefault("ws_var", FV.AMB_WS)
        super().__init__(use_points=True, **kwargs)
        self.location = tuple(point)
        self.point = 0

    def get_calc_points(self, algo: Algorithm) -> np.ndarray:
        """Return the single configured state-evaluation point.

        Parameters
        ----------
        algo
            Initialized executing algorithm.

        Returns
        -------
        points
            Coordinates shaped ``(1, 3)``.

        Raises
        ------
        ValueError
            If the configured location does not contain three finite coordinates.
        """
        points = np.asarray(self.location, dtype=float)
        if points.shape != (3,) or not np.all(np.isfinite(points)):
            raise ValueError(f"{self.name}: Require three finite point coordinates")
        return points[None, :]


class WindRoseBinPlot(RoseOutput):
    """Reduce one field within configured wind-direction and wind-speed bins.

    Configure the binned field, reduction and optional polar rendering.
    """

    def _creates_figures(self) -> bool:
        """Keep numerical bins enabled independently of figure suppression."""
        return self.plot or super()._creates_figures()

    def __init__(
        self,
        variable: str,
        ws_bins: Sequence[float],
        wd_sectors: int = 12,
        wd_var: str = FV.AMB_WD,
        ws_var: str = FV.AMB_REWS,
        turbine: int = 0,
        contraction: str = "weights",
        plot: bool = True,
        to_file: str | None = None,
        plot_pars: dict[str, Any] | None = None,
        show: bool = False,
        *,
        point: int = 0,
        use_points: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        variable
            Field to reduce in each bin.
        ws_bins
            Increasing wind-speed bin edges in metres per second.
            A final infinite edge is retained in the data. In the plot it
            uses the previous bin width, or max(lower edge, 1 m/s) without
            a preceding bin, and is labeled infinity.
        wd_sectors
            Number of wind-direction sectors.
        wd_var
            Wind-direction field.
        ws_var
            Wind-speed field.
        turbine
            Farm-order turbine index.
        contraction
            ``weights``, ``mean_no_weights`` or ``sum_no_weights``.
            Only ``weights`` requires state weights; it ignores zero-weight
            samples. Directional means are circular, including means of
            ``wd_var``.
        plot
            Return axes and binned data instead of only a dataset.
        to_file
            Optional figure filename.
        plot_pars
            Axes, title, size and colour-mapping options.
        show
            Display the completed plot until its window closes, after writing
            any configured figure file. Numerical mode and ``nofig`` suppress it.
        point
            Zero-based position in the input point order, independent of labels.
            Negative positions count from the end.
        use_points
            Bin point fields instead of farm fields.
        kwargs
            Common output configuration.
        """
        super().__init__(show=show, use_points=use_points, **kwargs)
        self.variable = variable
        self.ws_bins = tuple(ws_bins)
        self.wd_sectors = wd_sectors
        self.wd_var = wd_var
        self.ws_var = ws_var
        self.turbine = turbine
        self.point = point
        self.contraction = contraction
        self.plot = plot
        self.to_file = to_file
        self.plot_pars = {} if plot_pars is None else dict(plot_pars)

    def _contraction(self) -> str:
        return self.contraction

    def process(
        self, algo: Algorithm, data: Dataset, output_results: Dict[str, Any]
    ) -> Any:
        """Render globally combined bin statistics without retaining raw samples.

        Parameters
        ----------
        algo
            Executing algorithm.
        data
            Globally combined direction-by-speed bin dataset.
        output_results
            Run-owned results containing this plot's plotting options and axes.

        Returns
        -------
        result
            Bin dataset in numerical mode, or ``(axes, dataset)`` when plotting.
            If the reduced field is a binning field, its bin coordinate and
            bounds use the ``bin_`` prefix; the reduced field keeps its name.
            A configured figure filename is written only after merging.

        Notes
        -----
        Failed rendering, saving or display closes newly opened figures only.
        """
        wd_dim, ws_dim = data[self.variable].dims
        parameters: dict[str, Any] = dict(
            variable=self.variable,
            wd_var=wd_dim,
            ws_var=ws_dim,
        )
        plot_pars = output_results.pop(self.var("plot_pars"))
        if not self.plot or self.nofig:
            return data
        with _close_new_figures_on_error():
            axes, result = _bins_get_figure(
                data, self, **parameters, ret_data=True, **plot_pars
            )
            if self.to_file is not None:
                axes.figure.savefig(self.get_fpath(self.to_file), bbox_inches="tight")
            self._show_figures()
        return axes, result
