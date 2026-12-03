import json
from copy import deepcopy
from typing import Any

import numpy as np

from foxes.core import Turbine, WindFarm
from foxes.config import get_input_path


def add_from_json(
    farm: WindFarm,
    file_path: str,
    set_farm_name: bool = True,
    verbosity: int = 1,
    **turbine_parameters: Any,
) -> None:
    """Add turbines from a position-keyed farm layout JSON file.

    Parameters
    ----------
    farm
        Farm to receive the turbines.
    file_path
        Path to a layout containing one farm with a ``turbines`` mapping.
    set_farm_name
        Set the farm name from the file's top-level key.
    verbosity
        Verbosity level, where zero is silent.
    turbine_parameters
        Defaults forwarded to :class:`foxes.core.Turbine`.

    Raises
    ------
    ValueError
        If the layout does not contain one farm with valid position-keyed
        turbine records, including legacy name-keyed layouts.
    """
    fpath = get_input_path(file_path)
    if verbosity:
        print("Reading file", fpath)
    with open(fpath, encoding="utf-8") as f:
        layout = json.load(f)

    # Validate the new schema before changing the receiving farm.
    if not isinstance(layout, dict) or len(layout) != 1:
        raise ValueError(f"{fpath}: Expected exactly one farm in layout JSON")
    farm_name, farm_layout = next(iter(layout.items()))
    records = farm_layout.get("turbines") if isinstance(farm_layout, dict) else None
    if not isinstance(records, dict) or records.keys() != {
        str(i) for i in range(len(records))
    }:
        raise ValueError(
            f"{fpath}: Expected a 'turbines' mapping keyed by zero-based position. "
            "Legacy name-keyed layouts must be converted: put the old keys in "
            "the turbine records' 'name' fields and rekey the records by position."
        )
    required = {"id", "name", "UTMX", "UTMY"}
    for position, record in records.items():
        if not isinstance(record, dict) or not required <= record.keys():
            raise ValueError(
                f"{fpath}: Turbine at position {position} must contain "
                "'id', 'name', 'UTMX' and 'UTMY'"
            )
        context = f"{fpath}: Turbine at position {position}"
        if type(record["id"]) is not int or not isinstance(record["name"], str):
            raise ValueError(f"{context} requires an integer 'id' and a string 'name'")
        for field in ("UTMX", "UTMY", "D", "H"):
            if field in record:
                value = record[field]
                if type(value) not in (int, float) or not (
                    -float("inf") < value < float("inf")
                ):
                    raise ValueError(
                        f"{context} requires a finite number for '{field}'"
                    )
        if "turbine_models" in record:
            models = record["turbine_models"]
            if not isinstance(models, list) or not all(
                isinstance(model, str) for model in models
            ):
                raise ValueError(
                    f"{context} requires a list of strings for 'turbine_models'"
                )

    # Read positions in farm order, independently of JSON object key order.
    if set_farm_name:
        farm.name = farm_name
    for position in range(len(records)):
        wdict = records[str(position)]
        pars = deepcopy(turbine_parameters)
        if "D" in wdict:
            pars["D"] = wdict["D"]
        if "H" in wdict:
            pars["H"] = wdict["H"]
        if "turbine_models" in wdict:
            pars["turbine_models"] = wdict["turbine_models"] + pars.get(
                "turbine_models", []
            )

        farm.add_turbine(
            Turbine(
                xy=np.array([wdict["UTMX"], wdict["UTMY"]]),
                index=wdict["id"],
                name=wdict["name"],
                **pars,
            ),
            verbosity=verbosity,
        )
