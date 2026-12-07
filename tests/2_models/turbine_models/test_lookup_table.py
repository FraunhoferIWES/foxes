import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

import foxes.constants as FC
from foxes.core import FData
from foxes.models.turbine_models.lookup_table import LookupTable


def test_lookup_table_interpolation():
    in_var = "in_x"
    out_var = "out_y"
    sdata = pd.DataFrame({in_var: [0.0, 10.0], out_var: [1.0, 3.0]})
    model = LookupTable(
        data_source=sdata,
        input_vars=[in_var],
        output_vars=[out_var],
        interpn_args={"bounds_error": False, "fill_value": None},
    )
    algo = SimpleNamespace(store_model_data=lambda *args, **kwargs: None)
    model.initialize(algo=algo, verbosity=0)

    st_sel = np.array([[True, False], [True, True]])
    fdata = FData(
        data={
            in_var: np.array([[2.5, 0.0], [5.0, 7.5]], dtype=float),
            out_var: np.zeros((2, 2), dtype=float),
        },
        dims={
            in_var: (FC.STATE, FC.TURBINE),
            out_var: (FC.STATE, FC.TURBINE),
        },
    )

    out = model.calculate(algo=algo, mdata={}, fdata=fdata, st_sel=st_sel)

    expected = np.zeros((2, 2), dtype=float)
    expected[st_sel] = np.array([1.5, 2.0, 2.5])
    assert np.allclose(out[out_var], expected)


@pytest.mark.parametrize("selection", [slice(None), slice(1, None)])
def test_lookup_table_broadcasts_default_inputs_for_state_slices(selection):
    model = LookupTable(
        data_source=pd.DataFrame({"in_x": [0.0, 10.0], "out_y": [1.0, 3.0]}),
        input_vars=["in_x"],
        output_vars=["out_y"],
        in_x=5.0,
    )
    algo = SimpleNamespace(store_model_data=lambda *args, **kwargs: None)
    model.initialize(algo=algo, verbosity=0)
    fdata = FData.from_sizes(3, 2)
    fdata.add("out_y", np.zeros((3, 2)), (FC.STATE, FC.TURBINE))

    out = model.calculate(algo=algo, mdata={}, fdata=fdata, st_sel=selection)

    expected = np.zeros((3, 2))
    expected[selection] = 2.0
    np.testing.assert_allclose(out["out_y"], expected)


def test_lookup_table_rejects_duplicate_coordinates():
    model = LookupTable(
        pd.DataFrame({"x": [0.0, 0.0, 1.0], "y": [1.0, 9.0, 2.0]}),
        input_vars=["x"],
        output_vars=["y"],
    )
    with pytest.raises(ValueError, match="Duplicate coordinates"):
        model.initialize(SimpleNamespace())


def test_lookup_table_rejects_missing_output():
    model = LookupTable(
        pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, np.nan]}),
        input_vars=["x"],
        output_vars=["y"],
    )
    with pytest.raises(ValueError, match="Expected finite lookup outputs"):
        model.initialize(SimpleNamespace())


@pytest.mark.parametrize(
    "selection", [slice(None), np.array([[True, True], [True, False]])]
)
def test_strict_lookup_distinguishes_missing_and_out_of_bounds_queries(selection):
    model = LookupTable(
        pd.DataFrame({"x": [0, 0, 10, 10], "y": [0, 10, 0, 10], "z": [0, 10, 10, 20]}),
        input_vars=["x", "y"],
        output_vars=["z"],
    )
    algo = SimpleNamespace()
    model.initialize(algo)
    fdata = FData.from_sizes(2, 2)
    for variable, values in {
        "x": [[5.0, np.nan], [5.0, 0.0]],
        "y": [[2.0, 2.0], [np.nan, 0.0]],
        "z": [[-1.0, -1.0], [-1.0, -1.0]],
    }.items():
        fdata.add(variable, np.array(values), (FC.STATE, FC.TURBINE))

    expected = np.full((2, 2), -1.0)
    expected[selection] = np.array([[7.0, np.nan], [np.nan, 0.0]])[selection]
    np.testing.assert_allclose(
        model.calculate(algo, {}, fdata, selection)["z"], expected
    )

    fdata["x"][0, 0] = 15.0
    with pytest.raises(ValueError, match="out of bounds"):
        model.calculate(algo, {}, fdata, selection)


def main():
    test_lookup_table_interpolation()


if __name__ == "__main__":
    main()
