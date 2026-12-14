from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.algorithms.downwind.models.prepare_for_output import PrepareForOutput
from foxes.core import FData, MData, TData
from foxes.input.states import DatasetStates, FieldData
from foxes.models.outputs import FarmResultsOutput, SliceData


def _field_dataset():
    time = np.arange(10, 14)
    height = np.arange(0.0, 401.0, 50.0)
    y = np.arange(0.0, 6000.0, 1000.0)
    x = np.arange(0.0, 8000.0, 1000.0)
    wind = (
        8.0
        + 0.25 * time[:, None, None, None]
        + 0.001 * height[None, :, None, None]
        + 0.0001 * y[None, None, :, None]
        + 0.0002 * x[None, None, None, :]
    )
    return xr.Dataset(
        {"ws": (("time", "height", "y", "x"), wind)},
        coords={"time": time, "height": height, "y": y, "x": x},
    )


def _field_algorithm(source, xy, **selection):
    states = FieldData(
        source,
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        states_coord="time",
        time_format=None,
        x_coord="x",
        y_coord="y",
        var2ncvar={FV.WS: "ws"},
        fixed_vars={FV.WD: 270.0, FV.TI: 0.08, FV.RHO: 1.225},
        bounds_extra_space=0.0,
        height_bounds=selection.pop("height_bounds", (80.0, 120.0)),
        **selection,
    )
    farm = foxes.WindFarm()
    farm.add_turbine(
        foxes.Turbine(xy=xy, H=100.0, turbine_models=["NREL5MW"]), verbosity=0
    )
    return foxes.algorithms.Downwind(farm, states, wake_models=[], verbosity=0)


@pytest.mark.parametrize("engine_type", ["numpy", "process"])
def test_dataset_field_crops_prepared_arrays_and_worker_chunks(
    engine_type, tmp_path, monkeypatch
):
    source = _field_dataset()
    original = source.copy(deep=True)
    source["ws"].values.setflags(write=False)
    path = tmp_path / "field.nc"
    source.to_netcdf(path)
    with foxes.Engine.new(
        engine_type, n_procs=2, chunk_size_states=2, verbosity=0
    ) as engine:
        for xy, x0, y0 in (
            ([1250.0, 1250.0], 1000, 1000),
            ([3250.0, 2250.0], 3000, 2000),
        ):
            algo = _field_algorithm(source, xy)
            algo.initialize()
            states = algo.states
            data_key = states.var("data0")
            model_data, _ = algo.get_model_data()
            expected = source.sel(
                x=slice(x0, x0 + 1000),
                y=slice(y0, y0 + 1000),
                height=slice(50, 150),
            )["ws"].transpose("time", "x", "y", "height")
            np.testing.assert_array_equal(
                model_data[data_key].values[..., 0], expected.values
            )
            assert model_data[data_key].nbytes == expected.nbytes < source["ws"].nbytes
            chunks = []
            original_chunk = engine.get_chunk_input_data

            def capture_chunk(*args, **kwargs):
                chunk = original_chunk(*args, **kwargs)
                chunks.append(chunk[0][data_key].shape)
                return chunk

            with monkeypatch.context() as patch:
                patch.setattr(engine, "get_chunk_input_data", capture_chunk)
                calculated = algo.calc_farm()
            assert chunks == [(2, 2, 2, 3, 1)] * 2
            reference = _field_algorithm(path, xy, load_mode="fly").calc_farm()
            xr.testing.assert_allclose(calculated, reference)
    xr.testing.assert_identical(source, original)
    assert not source["ws"].values.flags.writeable


def test_dataset_field_applies_explicit_selections_once():
    source = _field_dataset()
    isel = {"time": slice(1, 4, 2), "x": slice(1, 7, 2)}
    original_isel = deepcopy(isel)
    sel = {"x": slice(2000.0, 6000.0)}
    algo = _field_algorithm(source, [3250.0, 2250.0], isel=isel, sel=sel)
    with foxes.Engine.new("numpy", n_procs=1, verbosity=0):
        algo.initialize()
        model_data, _ = algo.get_model_data()
        expected = (
            source.isel(original_isel)
            .sel(**sel, y=slice(2000, 3000), height=slice(50, 150))["ws"]
            .transpose("time", "x", "y", "height")
        )
        actual = model_data[algo.states.var("data0")]
        np.testing.assert_array_equal(actual.values[..., 0], expected.values)
        np.testing.assert_array_equal(model_data[FC.STATE], [11, 13])
        assert actual.shape == (2, 2, 2, 3, 1)
        result = algo.calc_farm()
    assert result.sizes[FC.STATE] == 2


@pytest.mark.parametrize("load_mode", ["lazy", "fly"])
def test_dataset_chunk_inputs_follow_state_selection(tmp_path, monkeypatch, load_mode):
    if load_mode == "lazy":
        pytest.importorskip("dask")
    source = _field_dataset()
    path = tmp_path / "field.nc"
    source.to_netcdf(path)
    algo = _field_algorithm(path, [1250.0, 1250.0], load_mode=load_mode)
    with foxes.Engine.new("numpy", verbosity=0):
        algo.initialize()
        try:
            states = algo.states
            prepare = Mock(wraps=states._get_data)
            monkeypatch.setattr(states, "_get_data", prepare)
            _, metadata = algo.get_model_data()
            extra_data = metadata.copy()
            for labels, x, expected_preparations in (
                ([10, 11], 1250.0, 1),
                ([10, 11], 1500.0, 1),
                ([12, 13], 1250.0, 2),
            ):
                md = MData(
                    data={FC.STATE: np.asarray(labels)},
                    dims={FC.STATE: (FC.STATE,)},
                    states_i0=0,
                    extra_data=extra_data,
                )
                td = TData.from_points(np.tile([x, 1250.0, 100.0], (2, 1, 1)))
                result = states.calculate(algo, md, FData(), td)
                expected = source.ws.sel(time=labels).interp(
                    x=x, y=1250.0, height=100.0
                )
                np.testing.assert_allclose(result[FV.WS][:, 0, 0], expected)
                assert prepare.call_count == expected_preparations

            md[FC.STATE] = np.array([98, 99])
            error = KeyError if load_mode == "lazy" else ValueError
            with pytest.raises(error, match="not all values|Failed to read data"):
                states.calculate(algo, md, FData(), td)
        finally:
            algo.finalize()


def test_fly_initializes_without_loading_fields_and_reads_across_files(
    tmp_path, monkeypatch
):
    source = _field_dataset()
    for i, block in enumerate((slice(0, 1), slice(1, 3), slice(3, None))):
        source.isel(time=block).to_netcdf(tmp_path / f"field{i}.nc")
    algo = _field_algorithm(
        tmp_path / "field*.nc",
        [1250.0, 1250.0],
        load_mode="fly",
        sel={"time": slice(11, 13)},
    )
    load = xr.Dataset.load
    field_reads = []

    def record_load(ds, **kwargs):
        if "ws" in ds:
            field_reads.append(ds.time.to_numpy().tolist())
        return load(ds, **kwargs)

    monkeypatch.setattr(xr.Dataset, "load", record_load)
    with foxes.Engine.new("numpy", verbosity=0):
        algo.initialize()
        try:
            assert not field_reads
            np.testing.assert_array_equal(algo.states.index(), [11, 12, 13])
            reader = algo.states._read_chunk_dataset
            result = reader(0, np.array([12, 11, 13]))
            expected = source.ws.sel(time=[12, 11, 13]).sel(
                x=slice(1000, 2000), y=slice(1000, 2000), height=slice(50, 150)
            )
            xr.testing.assert_identical(result.ws, expected)
            assert field_reads == [[12, 11], [13]]
            xr.testing.assert_identical(
                reader(2, np.array([13])).ws, expected.isel(time=[2])
            )
            with pytest.raises(ValueError, match="Failed to read data"):
                reader(2, np.array([11]))
        finally:
            algo.finalize()


@pytest.mark.parametrize("engine_type", ["numpy", "process"])
@pytest.mark.parametrize("source_kind", ["dataset", "preload", "fly"])
def test_dataset_field_disables_automatic_farm_cropping(
    engine_type, source_kind, tmp_path
):
    source = _field_dataset()
    original = source.copy(deep=True)
    if source_kind == "dataset":
        data_source = source
        load_mode = "preload"
    else:
        data_source = tmp_path / "field.nc"
        source.to_netcdf(data_source)
        load_mode = source_kind
    algo = _field_algorithm(
        data_source,
        [1250.0, 1250.0],
        crop_to_farm=False,
        height_bounds=None,
        load_mode=load_mode,
    )
    output = SliceData(
        variables=[FV.WS],
        grid_pars=dict(
            xmin=6000.0,
            xmax=7000.0,
            ymin=4000.0,
            ymax=5000.0,
            z=350.0,
            n_img_points=(2, 2),
        ),
    )
    with foxes.Engine.new(
        engine_type, n_procs=2, chunk_size_states=2, chunk_size_points=3, verbosity=0
    ):
        farm = algo.calc_farm()
        result = algo.calc_outputs(output, farm_results=farm)
        points = algo.calc_points(farm, np.array([[7000.0, 5000.0, 400.0]]))
    expected = source.ws.sel(x=[6000.0, 7000.0], y=[4000.0, 5000.0], height=350.0)
    np.testing.assert_allclose(result[FV.WS], expected.values)
    np.testing.assert_allclose(
        points[FV.WS][:, 0], source.ws.sel(x=7000.0, y=5000.0, height=400.0)
    )
    xr.testing.assert_identical(source, original)


def test_disabled_farm_cropping_preserves_explicit_spatial_selections():
    source = _field_dataset()
    algo = _field_algorithm(
        source,
        [3250.0, 2250.0],
        crop_to_farm=False,
        isel={"time": [1, 3], "x": slice(3, 7)},
        sel={"y": slice(2000.0, 4000.0)},
    )
    with foxes.Engine.new("numpy", verbosity=0):
        algo.initialize()
        model_data, _ = algo.get_model_data()
        expected = (
            source.isel(time=[1, 3], x=slice(3, 7))
            .sel(y=slice(2000.0, 4000.0), height=slice(50.0, 150.0))
            .ws.transpose("time", "x", "y", "height")
        )
        np.testing.assert_array_equal(
            model_data[algo.states.var("data0")].values[..., 0], expected.values
        )
        algo.finalize()


@pytest.mark.parametrize("crop_to_farm", ["false", 0, None])
def test_dataset_states_rejects_nonboolean_cropping(crop_to_farm):
    with pytest.raises(ValueError, match="crop_to_farm must be a boolean"):
        DatasetStates(xr.Dataset(), output_vars=[], crop_to_farm=crop_to_farm)


@pytest.mark.parametrize("reorder", [False, True])
def test_reorder_farm_output_derives_inverse_order(reorder):
    order = np.array([[2, 0, 1], [1, 2, 0]])
    fdata = FData(
        data={
            FV.ORDER: order,
            FV.WS: np.array([[30.0, 10.0, 20.0], [50.0, 60.0, 40.0]]),
        },
        dims={
            FV.ORDER: (FC.STATE, FC.TURBINE),
            FV.WS: (FC.STATE, FC.TURBINE),
        },
    )
    model = PrepareForOutput(
        output=FarmResultsOutput(variables=[FV.WS]), reorder=reorder
    )

    model.calculate(algo=None, mdata=MData(), fdata=fdata)

    np.testing.assert_allclose(
        fdata[FV.WS],
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]
        if reorder
        else [[30.0, 10.0, 20.0], [50.0, 60.0, 40.0]],
    )


def test_turbine_only_data_follows_each_states_downwind_order():
    states = DatasetStates(
        data_source=xr.Dataset(),
        output_vars=[FV.WS],
        load_mode="preload",
    )
    states._cmap = {FC.STATE: FC.STATE}
    states.META = states.var("meta")
    data_key = states.var("data0")
    vars_key = states.var("vars0")
    mdata = MData(
        data={
            FC.STATE: np.arange(2),
            vars_key: np.array([FV.WS]),
            data_key: np.array([[8.0], [9.0], [10.0]]),
        },
        dims={
            FC.STATE: (FC.STATE,),
            vars_key: (vars_key,),
            data_key: (FC.TURBINE, vars_key),
        },
        extra_data={states.META: {"data_keys": [data_key]}},
    )
    fdata = FData(
        data={FV.ORDER: np.array([[2, 0, 1], [1, 2, 0]])},
        dims={FV.ORDER: (FC.STATE, FC.TURBINE)},
    )

    data, _ = states._get_calc_data(mdata, fdata)

    variables, values = data[(FC.STATE, FC.TURBINE, vars_key)]
    assert variables == [FV.WS]
    np.testing.assert_allclose(
        values[..., 0],
        [[10.0, 8.0, 9.0], [9.0, 10.0, 8.0]],
    )
