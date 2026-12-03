"""Noninteractive plotting, encoding and figure cleanup for output models."""

from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

import foxes
import foxes.variables as FV
from foxes.models.outputs import (
    FarmLayoutOutput,
    FlowAnimation,
    FlowPlots2D,
    FlowTurbineAnimation,
    FarmResultsOutput,
    PointCalculator,
    RosePlotOutput,
    RotorPointPlot,
    SliceData,
    StateTurbineMap,
    StatesRosePlotOutput,
    TurbineTypeCurves,
    WindRoseBinPlot,
)


@pytest.fixture
def algorithm():
    states = foxes.input.states.StatesTable(
        pd.DataFrame({FV.WS: [6.0, 8.0, 10.0], FV.WEIGHT: [0.2, 0.3, 0.5]}),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.WD: 270.0, FV.TI: 0.08, FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    farm.add_turbine(
        foxes.Turbine([0.0, 0.0], H=90.0, D=100.0, turbine_models=["NREL5MW"]),
        verbosity=0,
    )
    return foxes.algorithms.Downwind(
        farm, states, wake_models=[], rotor_model="centre", verbosity=0
    )


@pytest.fixture(autouse=True)
def display(monkeypatch):
    baseline = set(plt.get_fignums())
    main_thread = get_ident()
    calls = []

    def show(*, block):
        assert block is True
        assert get_ident() == main_thread
        assert plt.get_fignums()
        calls.append(tuple(plt.get_fignums()))

    monkeypatch.setattr(plt, "show", show)
    yield calls
    for number in set(plt.get_fignums()) - baseline:
        plt.close(number)


def _output(kind, **kwargs):
    if kind == "probe":
        return PointCalculator(points=[[0.0, 0.0, 90.0]], image_only=True, **kwargs)
    if kind == "map":
        return StateTurbineMap(**kwargs)
    if kind == "rotor":
        return RotorPointPlot(**kwargs)
    if kind == "curves":
        return TurbineTypeCurves(**kwargs)
    if kind == "layout":
        return FarmLayoutOutput(**kwargs)
    if kind == "layout_writer":
        return FarmLayoutOutput(
            operation="write_plot", parameters={"file_name": "layout.png"}, **kwargs
        )
    if kind == "flow":
        return FlowPlots2D(grid_pars={"n_img_points": (2, 3)}, **kwargs)
    if kind == "rose":
        return RosePlotOutput(**kwargs)
    if kind == "state_rose":
        return StatesRosePlotOutput(point=(0.0, 0.0, 90.0), **kwargs)
    if kind == "binned_rose":
        return WindRoseBinPlot(variable=FV.P, ws_bins=(0, 5, 10, 15), **kwargs)
    animation = {"animation": FlowAnimation, "turbine_animation": FlowTurbineAnimation}[
        kind
    ]
    return animation(
        base_name="flow.gif", grid_pars={"n_img_points": (2, 3)}, fps=2.5, **kwargs
    )


PLOTS = (
    "map",
    "rotor",
    "curves",
    "layout",
    "layout_writer",
    "flow",
    "rose",
    "state_rose",
    "binned_rose",
    "animation",
    "turbine_animation",
)


@pytest.mark.parametrize("kind", PLOTS)
def test_direct_plot_constructors_do_not_show_by_default(
    algorithm, tmp_path, display, kind
):
    output = _output(kind, out_dir=tmp_path)
    assert output.show is False
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        algorithm.calc_farm(outputs=output)
    assert not display


@pytest.mark.parametrize("provided", [False, True])
@pytest.mark.parametrize("add_bar", [False, True])
def test_flow_returns_the_figure_that_owns_its_axes(algorithm, provided, add_bar):
    options = {"add_bar": add_bar, "ret_im": True}
    if provided:
        figure, ax = plt.subplots()
        options["ax"] = ax
    before = set(plt.get_fignums())
    with foxes.Engine.new("numpy", verbosity=0):
        result, artists = algorithm.calc_farm(
            outputs=_output("flow", plot_pars=options)
        )
    assert result is artists[0].axes.figure
    assert len(result.axes) == (2 if add_bar else 1)
    assert len(set(plt.get_fignums()) - before) == (0 if provided else 1)
    if provided:
        assert result is figure


def test_flow_rejects_axes_on_a_different_figure(algorithm):
    figure = plt.figure()
    _, ax = plt.subplots()
    output = _output("flow", plot_pars={"fig": figure, "ax": ax})
    before = set(plt.get_fignums())
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(
            ValueError, match="axes must belong to the requested figure"
        ):
            algorithm.calc_farm(outputs=output)
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize("provided", [False, True])
@pytest.mark.parametrize(
    "kind",
    [
        "flow",
        "layout",
        "layout_writer",
        "map",
        "rotor",
        "curves",
        "rose",
        "state_rose",
        "binned_rose",
    ],
)
def test_failing_plot_preserves_existing_figures(
    algorithm, monkeypatch, tmp_path, provided, kind
):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    def fail(*args, **kwargs):
        raise OSError("synthetic plot failure")

    polar = kind in ("rose", "state_rose", "binned_rose")
    figure, ax = plt.subplots(subplot_kw={"projection": "polar"} if polar else {})
    axes_options = {"ax": ax} if provided else {}
    if kind in ("layout", "layout_writer"):
        parameters = {**axes_options, "fig": figure} if provided else {}
        output = FarmLayoutOutput(
            operation="get_figure" if kind == "layout" else "write_plot",
            parameters=parameters,
            out_dir=tmp_path,
        )
    elif kind == "curves":
        output = _output(
            kind,
            variables=[FV.P],
            out_dir=tmp_path,
            to_file="plot.png",
            plot_pars={"axs": [ax]} if provided else {},
        )
    else:
        output = _output(
            kind, out_dir=tmp_path, plot_pars=axes_options, to_file="plot.png"
        )
    if kind == "layout":
        monkeypatch.setattr(Axes, "scatter", fail)
    else:
        monkeypatch.setattr(Figure, "savefig", fail)
    before = set(plt.get_fignums())
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(OSError, match="synthetic plot failure"):
            algorithm.calc_farm(outputs=output)
    assert set(plt.get_fignums()) == before


def test_flow_closes_earlier_figures_if_a_later_frame_fails(algorithm):
    def title(index, state):
        if index == 1:
            raise RuntimeError("second frame failed")
        return "First frame"

    output = _output("flow", reduction="states", plot_pars={"title": title})
    before = set(plt.get_fignums())
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        with pytest.raises(RuntimeError, match="second frame failed"):
            algorithm.calc_farm(outputs=output)
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize("kind", PLOTS)
def test_threaded_plotting_stays_on_main_thread(
    algorithm, tmp_path, display, monkeypatch, kind
):
    owner = get_ident()
    figure = plt.figure
    created = []

    def checked_figure(*args, **kwargs):
        assert get_ident() == owner
        created.append(True)
        return figure(*args, **kwargs)

    monkeypatch.setattr(plt, "figure", checked_figure)
    output = _output(kind, show=False, out_dir=tmp_path)
    with foxes.Engine.new(
        "threads", n_procs=2, chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        result = algorithm.calc_farm(outputs=output)
    assert created
    assert not display
    if kind in ("animation", "turbine_animation"):
        with Image.open(tmp_path / "flow_WS.gif") as image:
            assert image.n_frames == 3
    elif kind == "flow":
        assert result.axes
    elif kind in ("rose", "state_rose", "binned_rose"):
        axes, data = result
        assert axes.figure is not None
        assert data.data_vars


def test_background_calculation_requires_numerical_outputs(algorithm, tmp_path):
    output = FarmLayoutOutput(out_dir=tmp_path)
    farm_results = FarmResultsOutput(variables=[FV.P])

    def calculate():
        with foxes.Engine.new("numpy", verbosity=0):
            return algorithm.calc_farm(outputs=[output, farm_results], ret_dict=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="Figure output.*main thread"):
            pool.submit(calculate).result()
        output.nofig = True
        assert FV.P in pool.submit(calculate).result()["farm_results"]


@pytest.mark.parametrize("kind", [*PLOTS, "probe"])
@pytest.mark.parametrize("entry", ["calc_farm", "calc_points", "calc_outputs"])
def test_nofig_skips_initialization_point_work_and_files(
    algorithm, tmp_path, display, monkeypatch, kind, entry
):
    output = _output(kind, show=False, nofig=True, out_dir=tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("A disabled image output was initialized or evaluated points")

    monkeypatch.setattr(output, "initialize", forbidden)
    monkeypatch.setattr(algorithm, "_launch_parallel_points_calc", forbidden)
    options = {"farm_results": None} if entry == "calc_points" else {}
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = getattr(algorithm, entry)(outputs=output, ret_dict=True, **options)
    assert result == {}
    assert not display
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("entry", ["calc_farm", "calc_outputs"])
def test_nested_nofig_outputs_keep_numerical_points_and_original_configuration(
    algorithm, tmp_path, monkeypatch, inherited, entry
):
    image = FlowPlots2D(nofig=not inherited, out_dir=tmp_path)
    numerical = PointCalculator(
        points=[[0.0, 0.0, 90.0]],
        variables=[FV.WS],
        result_name="probe",
        nofig=True,
        out_dir=tmp_path,
    )
    nested = foxes.core.OutputList(outputs=[image, numerical], nofig=inherited)
    chain = foxes.core.OutputList(outputs=[FarmResultsOutput(variables=[FV.P]), nested])

    def forbidden(*args, **kwargs):
        pytest.fail("A disabled image's fields or grid were prepared")

    monkeypatch.setattr(image, "initialize", forbidden)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = getattr(algorithm, entry)(outputs=chain, ret_dict=True)
    assert set(result) == {"farm_results", "probe"}
    np.testing.assert_allclose(result["probe"][FV.WS].to_numpy()[:, 0], [6, 8, 10])
    assert chain.outputs[1] is nested
    assert nested.outputs == [image, numerical]
    assert image.nofig is (not inherited)


@pytest.mark.parametrize("kind", ["flow", "rose", "state_rose", "binned_rose"])
@pytest.mark.parametrize("nofig", [False, True])
def test_numerical_plot_mode_never_shows(algorithm, tmp_path, display, kind, nofig):
    output = _output(kind, show=False, plot=False, nofig=nofig, out_dir=tmp_path)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_farm(outputs=output)
    assert result is not None
    assert not display


@pytest.mark.parametrize(
    "kind",
    ["layout_writer", "flow", "rose", "binned_rose", "animation", "turbine_animation"],
)
def test_files_are_saved_without_display_and_transient_figures_are_closed(
    algorithm, tmp_path, display, kind
):
    options = (
        {}
        if kind in ("layout_writer", "animation", "turbine_animation")
        else {"to_file": "plot.png"}
    )
    output = _output(kind, show=False, out_dir=tmp_path, **options)
    original = set(plt.get_fignums())

    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        algorithm.calc_farm(outputs=output)
    assert list(tmp_path.iterdir())
    assert not display
    if kind in ("layout_writer", "animation", "turbine_animation"):
        assert set(plt.get_fignums()) == original


@pytest.mark.parametrize(
    "name",
    [
        "farm_layout",
        "flow_plot",
        "flow_plot_xy_mean",
        "flow_plot_xz_states",
        "rose_plot",
        "states_rose_plot",
        "wind_rose_bin_plot",
        "create_gif",
        "create_mp4",
        "create_turbine_gif",
        "create_turbine_mp4",
        "chunk_gif_0",
        "chunk_mp4_1",
    ],
)
def test_model_book_test_presets_disable_display(name, display):
    output = foxes.ModelBook().outputs[name]
    assert output.show is False
    assert not display


@pytest.mark.parametrize(
    "name",
    [
        "farm_results",
        "point_results",
        "slice_data_xy_mean",
        "slices_data_xz_states",
    ],
)
def test_model_book_numerical_presets_do_not_enable_display(name):
    assert foxes.ModelBook().outputs[name].show is False


@pytest.mark.parametrize(
    "kind", ["layout", "flow", "rose", "state_rose", "binned_rose"]
)
def test_model_book_display_can_be_disabled(algorithm, tmp_path, display, kind):
    name = {
        "layout": "farm_layout",
        "flow": "flow_plot_xy_mean",
        "rose": "rose_plot",
        "state_rose": "states_rose_plot",
        "binned_rose": "wind_rose_bin_plot",
    }[kind]
    output = algorithm.mbook.outputs[name]
    output.show = False
    output.out_dir = tmp_path
    if kind == "flow":
        output.grid_pars = {"n_img_points": (2, 3)}
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        algorithm.calc_farm(outputs=name)
    assert not display


@pytest.mark.parametrize(
    "name",
    [
        "farm_layout",
        "flow_plot_xy_mean",
        "rose_plot",
        "states_rose_plot",
        "wind_rose_bin_plot",
        "create_gif",
        "create_turbine_gif",
        "chunk_gif_0",
    ],
)
def test_model_book_named_execution_never_displays(algorithm, tmp_path, display, name):
    output = algorithm.mbook.outputs[name]
    output.show = False
    output.out_dir = tmp_path
    if isinstance(output, (FlowPlots2D, FlowAnimation)):
        output.grid_pars = {"n_img_points": (2, 3)}
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        algorithm.calc_farm(outputs=name)
    assert not display


@pytest.mark.parametrize("animation_type", [FlowAnimation, FlowTurbineAnimation])
def test_animation_uses_configured_playback_rate_without_display(
    algorithm, tmp_path, monkeypatch, display, animation_type
):
    from foxes.models.outputs import Animator

    original = Animator.animate
    intervals = []

    def create(self, **kwargs):
        animation = original(self, **kwargs)
        intervals.append(animation.event_source.interval)
        return animation

    monkeypatch.setattr(Animator, "animate", create)
    output = animation_type(
        show=False,
        fps=2.5,
        base_name="flow.gif",
        out_dir=tmp_path,
        grid_pars={"n_img_points": (2, 3)},
    )
    before = set(plt.get_fignums())
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        algorithm.calc_farm(outputs=output)
    assert intervals == [400]
    assert (tmp_path / "flow_WS.gif").is_file()
    assert not display
    assert set(plt.get_fignums()) == before


def test_mean_plot_returns_values_without_display(algorithm, tmp_path, display):
    output = FlowPlots2D(
        show=False, ret_data=True, out_dir=tmp_path, grid_pars={"n_img_points": (2, 3)}
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        figure, data = algorithm.calc_farm(outputs=output)
    assert figure.axes and not display
    np.testing.assert_allclose(data[FV.WS], 8.6)


def test_numerical_slices_do_not_display(algorithm, tmp_path, display):
    output = SliceData(show=False, out_dir=tmp_path, grid_pars={"n_img_points": (2, 3)})
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        algorithm.calc_farm(outputs=output)
    assert not display
