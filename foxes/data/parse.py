from pathlib import Path
import re
from typing import Any

from foxes.constants import P_UNITS


def parse_Pct_file_name(
    file_name: str | Path, *, power_unit: str = "kW"
) -> dict[str, Any]:
    """
    Parse basic turbine data from file name

    Expected format: `[name]-[...]MW-D[...]-H[...].csv`

    Parameters
    ----------
    file_name
        Path to the file
    power_unit
        Unit for the returned nominal power.

    Returns
    -------
    parsed_data
        dict with data parsed from file name


    """
    sname = Path(file_name).stem
    pars: dict[str, Any] = {"name": sname.split(".")[0]}

    i = sname.find(".")
    if i >= 0:
        if "-" in sname[i:]:
            # warnings.warn(
            #    f"Failed to parse '.' in '{sname}', consider replacing by 'd' for float value dots."
            # )
            return pars

    if "-" in sname and "_" in sname:
        # warnings.warn(
        #    f"File name '{file_name}' contains both '-' and '_', not parsed."
        # )
        return pars

    if "-" in sname:
        pieces = sname.split("-")
    elif "_" in sname:
        pieces = sname.split("_")
    else:
        return pars

    # Treat only complete numeric tokens as metadata.
    name_parts = [pieces[0]]
    for piece in pieces[1:]:
        geometry = re.fullmatch(r"([DH])([0-9]+(?:d[0-9]+)?)", piece)
        power = re.fullmatch(r"([0-9]+(?:d[0-9]+)?)([kMGT]?W)", piece)
        if geometry:
            key, value = geometry.groups()
            pars[key] = float(value.replace("d", "."))
        else:
            name_parts.append(piece)
            if power:
                value, unit = power.groups()
                pars["P_nominal"] = (
                    float(value.replace("d", ".")) * P_UNITS[unit] / P_UNITS[power_unit]
                )

    pars["name"] = "-".join(name_parts)
    return pars


def parse_Pct_two_files(
    file_name_A: str | Path | None,
    file_name_B: str | Path | None,
    *,
    power_unit: str = "kW",
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Parse basic turbine data from file names

    Expected format: `[name]-[...]MW-D[...]-H[...].csv`

    Parameters
    ----------
    file_name_A
        Path to the first file, or ``None`` for in-memory data.
    file_name_B
        Path to the second file, or ``None`` for in-memory data.
    power_unit
        Unit for the returned nominal power.
    parameters
        Explicit settings, which take precedence over metadata from either
        filename.

    Returns
    -------
    parsed_data
        dict with data parsed from file name


    """
    overrides = {} if parameters is None else parameters
    pars_A = (
        {}
        if file_name_A is None
        else parse_Pct_file_name(file_name_A, power_unit=power_unit)
    )
    pars_B = (
        {}
        if file_name_B is None
        else parse_Pct_file_name(file_name_B, power_unit=power_unit)
    )
    for key in (pars_A.keys() & pars_B.keys()) - overrides.keys() - {"name"}:
        if pars_A[key] != pars_B[key]:
            raise ValueError(
                f"Conflicting '{key}' metadata in '{file_name_A}' and '{file_name_B}'"
            )

    # Prefer a shared name when available; different filenames need not match.
    if "name" in pars_A and "name" in pars_B and "name" not in overrides:
        name_A, name_B = pars_A["name"], pars_B["name"]
        length = 0
        for a, b in zip(name_A, name_B):
            if a != b:
                break
            length += 1
        pars_A["name"] = name_A[:length].rstrip("-") or name_A
    return {**pars_B, **pars_A, **overrides}
