"""Read and download EuroWindWakes wind farm layouts and turbine curves."""

import argparse
import json
import re
from collections.abc import Iterator
from hashlib import md5
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from foxes.config import get_input_path
from foxes.core import Engine, Turbine, WindFarm, get_engine
from foxes.models import ModelBook
from foxes.models.turbine_types import PCtFile
from foxes.utils import download_file

_ZENODO_RECORDS = "https://zenodo.org/api/records"
_EWW_VERSIONS = f"{_ZENODO_RECORDS}/17311571/versions"
_DATABASE = "eww_opendatabase.csv"
_LAYOUT_COLUMNS = (
    "wind_farm",
    "latitude",
    "longitude",
    "rated_power",
    "rotor_diameter",
    "hub_height",
    "turbine_type",
    "commissioning_date",
)
_CURVES = "power_curves"
_CURVE_ARCHIVE = f"{_CURVES}.zip"


def _curve_stem(turbine_type: str) -> str:
    return turbine_type.replace(" ", "_").replace("/", "_")


def add_from_eww(
    farm: WindFarm,
    data_source: str | pd.DataFrame,
    filter: list[tuple[str, Any]] | None = None,
    mbook: ModelBook | None = None,
    csv_dir: str | None = None,
    rho: float = 1.225,
    verbosity: int = 1,
    pct_pars: dict[str, Any] | None = None,
    **turbine_parameters: Any,
) -> None:
    """
    Add turbines to wind farm via EuroWindWakes database csv input file.

    Parameters
    ----------
    farm
        The wind farm
    data_source
        The input csv file or data source
    filter
        Multiple filters can be applied to the dataframe,
        e.g. ("wind_farm": ["Farm1", "Farm2"]),
        or ("latitude", ">=54.1"). For range filtering, use strings
        that start with ">=", "<=", ">", "<". For exact matches, use single values.
        For multiple matches, use lists, tuples or sets.
    mbook
        The model book, only needed if csv_dir is specified
    csv_dir
        The csv file directory, containing turbine type data files
    rho
        The air density for the turbine types, if csv_dir is given
    verbosity
        The verbosity level, 0 = silent
    pct_pars
        Additional parameters for the PCtFile constructor
    turbine_parameters
        Additional parameters are forwarded to the WindFarm.add_turbine().

    Examples
    --------
    Data source format:

    >>>    ,wind_farm,oem_manufacturer,latitude,longitude,country,rated_power,rotor_diameter,hub_height,turbine_type,commissioning_date
    >>>    0,Aberdeen Offshore Wind Farm,Vestas,57.230095,-1.9742404,United Kingdom,8.4,164.0,108.5,V164-8.4 MW,2018-09
    >>>    1,Aberdeen Offshore Wind Farm,Vestas,57.2235827,-2.0127432,United Kingdom,8.4,164.0,108.5,V164-8.4 MW,2018-09
    >>>    2,Aberdeen Offshore Wind Farm,Vestas,57.2169301,-2.0055697,United Kingdom,8.4,164.0,108.5,V164-8.4 MW,2018-09
    >>>    ...


    """
    assert farm.data_is_lonlat, "Require `input_is_lonlat=True` in WindFarm constructor"

    if isinstance(data_source, pd.DataFrame):
        data = data_source
    else:
        if verbosity:
            print("Reading file", data_source)
        pth = get_input_path(data_source)
        data = pd.read_csv(pth, index_col=0, parse_dates=False)

    comm_dates = data["commissioning_date"].str.strip()
    comm_dates = pd.to_datetime(comm_dates)
    data["comm_year"] = comm_dates.dt.year
    data["comm_month"] = comm_dates.dt.month
    data["comm_day"] = comm_dates.dt.day

    ttypes = data["turbine_type"].unique()
    if csv_dir is not None:
        if mbook is None:
            raise ValueError("Model book must be given if csv_dir is specified")
        model_book = mbook
        csv_directory = get_input_path(csv_dir)
        csv_files = sorted(list(csv_directory.glob("*.csv")))
        csv_names = [f.stem for f in csv_files]
        if verbosity > 0:
            print(f"Reading {len(csv_files)} CSV files from {csv_dir}")
        csv_map = []
        ntt = []
        for t in ttypes:
            if t not in csv_names:
                t = _curve_stem(t)
            if t not in csv_names:
                raise ValueError(f"Turbine type {t} not found in {csv_dir}")
            ntt.append(t)
            csv_map.append(csv_files[csv_names.index(t)])
        ttypes = ntt
        for t in ttypes:
            model_book.turbine_types[t] = None

    else:
        if verbosity > 0:
            print(
                "No csv_dir specified, assuming turbine types correspond to model book names"
            )

    if filter is not None:
        assert isinstance(filter, list), (
            f"filter must be a list, got {type(filter).__name__}"
        )
        for fi, fdata in enumerate(filter):
            assert isinstance(fdata, tuple), (
                f"filter items must be tuples, got {type(fdata).__name__} at position {fi}"
            )
            k, val = fdata
            assert k in data.columns, f"Column {k} not in data, found {data.columns}"
            if isinstance(val, str):
                if val.startswith(">="):
                    data = data[data[k] >= float(val[2:])]
                elif val.startswith("<="):
                    data = data[data[k] <= float(val[2:])]
                elif val.startswith(">"):
                    data = data[data[k] > float(val[1:])]
                elif val.startswith("<"):
                    data = data[data[k] < float(val[1:])]
                elif val.startswith("!="):
                    data = data[data[k] != val[2:]]
                if verbosity > 0:
                    print(f"Applying filter {k}{val}, now {len(data.index)} turbines")
            elif isinstance(val, (list, tuple, set)):
                data = data[data[k].isin(val)]
                if verbosity > 0:
                    print(
                        f"Applying filter {k} in {val}, now {len(data.index)} turbines"
                    )
            else:
                data = data[data[k] == val]
                if verbosity > 0:
                    print(f"Applying filter {k}=={val}, now {len(data.index)} turbines")

    if verbosity > 0:
        print(f"Selected {len(data.index)} turbines from the following wind farms:")
        for wf, g in data.groupby("wind_farm"):
            print(f"  {wf} ({g['commissioning_date'].min()}): {len(g.index)} turbines")

    farms = []
    tmodels = turbine_parameters.pop("turbine_models", [])
    for i0, i in enumerate(data.index):
        fname = str(data.loc[i, "wind_farm"]).replace(" ", "_")
        if fname not in farms:
            farms.append(fname)
            j = 0

        ttype = data.loc[i, "turbine_type"]
        P_rated = data.loc[i, "rated_power"] * 1000
        if ttype not in ttypes:
            ttype = _curve_stem(ttype)
        if csv_dir is not None and model_book.turbine_types[ttype] is None:
            u = ttypes.index(ttype)
            if verbosity > 0:
                print(f"Creating turbine type: {ttype} from file {csv_map[u].name}")
            pars: dict[str, Any] = dict(col_P="power", P_nominal=P_rated)
            if pct_pars is not None:
                pars.update(pct_pars)
            model_book.turbine_types[ttype] = PCtFile(str(csv_map[u]), rho=rho, **pars)

        lonlat = data.loc[i, ["longitude", "latitude"]].to_numpy(np.float64)
        farm.add_turbine(
            Turbine(
                name=f"{fname}_{j}",
                index=i0,
                xy=lonlat,
                H=data.loc[i, "hub_height"],
                D=data.loc[i, "rotor_diameter"],
                turbine_models=[ttype] + tmodels,
                wind_farm_name=fname,
                **turbine_parameters,
            ),
            verbosity=verbosity,
        )

        j += 1

    farm.lock(verbosity=verbosity)


def _read_zenodo(url: str) -> dict[str, Any]:
    request = Request(url, headers={"Accept": "application/vnd.inveniordm.v1+json"})
    try:
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot read EuroWindWakes metadata from {url}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected EuroWindWakes record metadata from {url}")
    return data


def _version_label(record: dict[str, Any]) -> str:
    versions = record.get("versions")
    index = versions.get("index") if isinstance(versions, dict) else None
    if type(index) is not int or index < 1:
        raise ValueError("EuroWindWakes record is missing a valid version number")
    return f"v{index}"


def _published_versions() -> Iterator[dict[str, Any]]:
    page = 1
    while True:
        data = _read_zenodo(f"{_EWW_VERSIONS}?page={page}&sort=version")
        try:
            records = data["hits"]["hits"]
            has_next = "next" in data["links"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Invalid EuroWindWakes version listing from Zenodo"
            ) from exc
        if not isinstance(records, list) or not all(
            isinstance(r, dict) for r in records
        ):
            raise ValueError("Invalid EuroWindWakes version listing from Zenodo")
        yield from records
        if not has_next:
            return
        page += 1


def _select_release(version: str) -> dict[str, Any]:
    if version == "latest":
        return _read_zenodo(f"{_EWW_VERSIONS}/latest")
    if not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError(f"Invalid EuroWindWakes version {version!r}; use latest or vN")
    for record in _published_versions():
        if _version_label(record) == version:
            return record
    raise ValueError(
        f"EuroWindWakes version {version} was not found; use --list-versions"
    )


def _release_asset(record: dict[str, Any], filename: str) -> tuple[str, str]:
    label = _version_label(record)
    record_id = str(record.get("id"))
    files = record.get("files")
    entries = files.get("entries") if isinstance(files, dict) else None
    if not re.fullmatch(r"[0-9]+", record_id) or not isinstance(entries, dict):
        raise ValueError(f"EuroWindWakes {label} has invalid Zenodo file metadata")
    matches = [
        name
        for name in entries
        if name == filename or (filename == _DATABASE and name.endswith(f"_{filename}"))
    ]
    if len(matches) != 1:
        raise ValueError(f"EuroWindWakes {label} must publish exactly one {filename}")
    name = matches[0]
    entry = entries[name]
    checksum = entry.get("checksum") if isinstance(entry, dict) else None
    if not isinstance(checksum, str) or not re.fullmatch(r"md5:[0-9a-f]{32}", checksum):
        raise ValueError(
            f"EuroWindWakes {label}: missing or invalid checksum for {name}"
        )
    return (
        f"{_ZENODO_RECORDS}/{record_id}/files/{quote(name, safe='')}/content",
        checksum[4:],
    )


def _check_checksum(path: Path, checksum: str | None) -> None:
    if checksum is not None:
        digest = md5(usedforsecurity=False)
        with path.open("rb") as file:
            for block in iter(lambda: file.read(65536), b""):
                digest.update(block)
        if digest.hexdigest() != checksum:
            raise ValueError(f"EuroWindWakes checksum mismatch for {path}")


def _check_eww_files(folder: Path, database_checksum: str | None) -> None:
    database, curves = folder / _DATABASE, folder / _CURVES
    if not database.is_file() or not curves.is_dir():
        raise ValueError(f"Incomplete EuroWindWakes download in {folder}")
    _check_checksum(database, database_checksum)
    try:
        types = pd.read_csv(database, usecols=_LAYOUT_COLUMNS)["turbine_type"]
    except ValueError as exc:
        raise ValueError(f"Invalid EuroWindWakes database {database}: {exc}") from exc
    if types.empty or types.isna().any():
        raise ValueError(f"Missing turbine types in EuroWindWakes database {database}")

    available = {
        path.stem
        for path in curves.glob("*.csv")
        if path.is_file() and path.stat().st_size
    }
    missing = sorted(
        name
        for name in types.astype(str).unique()
        if name not in available and _curve_stem(name) not in available
    )
    if missing:
        raise ValueError(
            f"Missing EuroWindWakes power curves in {curves}: {', '.join(missing)}"
        )


def _download_eww_files(
    engine: Engine,
    folder: Path,
    sources: dict[str, tuple[str, str | None]],
    verbosity: int,
) -> None:
    futures = [
        engine.submit(download_file, url, folder / filename, verbosity=verbosity)
        for filename, (url, _) in sources.items()
    ]
    results = engine.await_results(futures)
    for (filename, (url, checksum)), result in zip(sources.items(), results):
        if result == -1:
            raise RuntimeError(
                f"Could not download EuroWindWakes file {filename} from {url}"
            )
        if filename == _CURVE_ARCHIVE:
            _check_checksum(folder / filename, checksum)

    archive_path = folder / _CURVE_ARCHIVE
    try:
        with ZipFile(archive_path) as archive:
            members = [
                name
                for name in archive.namelist()
                if name.startswith(f"{_CURVES}/")
                and name.count("/") == 1
                and "\\" not in name
                and name.endswith(".csv")
            ]
            archive.extractall(folder, members)
    except BadZipFile as exc:
        raise ValueError(
            f"Invalid EuroWindWakes curve archive {archive_path}: {exc}"
        ) from exc
    archive_path.unlink()
    _check_eww_files(folder, sources[_DATABASE][1])


def download_eww(
    out_folder: str | Path,
    url_database: str | None = None,
    url_power_curves: str | None = None,
    verbosity: int = 1,
    *,
    version: str = "latest",
) -> tuple[Path, Path]:
    """Download a matched EuroWindWakes database and set of power curves.

    Resolve the release against Zenodo on each call unless both URLs are
    supplied. Reuse an existing directory only if it contains the database
    and all required nonempty curve files. Check the Zenodo database checksum
    when available. An incomplete or invalid directory is never overwritten.

    Parameters
    ----------
    out_folder
        Parent directory for published releases, stored in ``vN`` subfolders.
        With explicit URL overrides, write directly to this directory instead.
    url_database
        Override the selected release's database CSV URL.
    url_power_curves
        Override the selected release's power curve ZIP URL.
    verbosity
        The output verbosity; ``0`` is silent.
    version
        ``"latest"`` selects the current Zenodo release. Use ``"vN"``, such as
        ``"v2"``, to pin a release. Ignored when both URLs are supplied.

    Returns
    -------
    database
        Path to the downloaded database CSV.
    power_curves
        Path to the directory of unpacked power curve CSVs.

    Raises
    ------
    RuntimeError
        If no engine is active or a metadata request or download fails.
    ValueError
        If the release, downloaded files or existing release directory are invalid.
    """
    engine = get_engine()
    if engine is None:
        raise RuntimeError("download_eww must run inside an active engine")

    out_dir = Path(out_folder).expanduser()
    overrides = {_DATABASE: url_database, _CURVE_ARCHIVE: url_power_curves}
    custom = any(url is not None for url in overrides.values())
    record = _select_release(version) if None in overrides.values() else {}
    folder = out_dir if custom else out_dir / _version_label(record)
    sources: dict[str, tuple[str, str | None]] = {
        name: _release_asset(record, name) if url is None else (url, None)
        for name, url in overrides.items()
    }
    if (not custom and folder.exists()) or any(
        (folder / name).exists() for name in (_DATABASE, _CURVES)
    ):
        _check_eww_files(folder, sources[_DATABASE][1])
    else:
        if verbosity > 0:
            print(f"Downloading EuroWindWakes data to {folder}")
        out_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_dir) as temp_dir:
            stage = Path(temp_dir) / "release"
            stage.mkdir()
            _download_eww_files(engine, stage, sources, verbosity)
            if custom:
                (stage / _DATABASE).replace(folder / _DATABASE)
                (stage / _CURVES).replace(folder / _CURVES)
            else:
                stage.replace(folder)

    if verbosity > 0:
        print(f"EuroWindWakes data: {folder}")
    return folder / _DATABASE, folder / _CURVES


def main() -> None:
    """Run the ``eww2foxes`` download or version-listing command."""
    parser = argparse.ArgumentParser(description="Download the EuroWindWakes database")
    parser.add_argument("out_dir", nargs="?", help="Parent directory for downloads")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--version", default="latest", help="Zenodo release: latest (default) or vN"
    )
    selection.add_argument(
        "--list-versions", action="store_true", help="List published Zenodo releases"
    )
    parser.add_argument("--url_db", help="Override the database CSV URL")
    parser.add_argument("--url_pc", help="Override the power curve ZIP URL")
    parser.add_argument("-v", "--verbosity", default=1, type=int, help="0 is silent")
    parser.add_argument("-e", "--engine", default="process", help="Download engine")
    parser.add_argument("-n", "--n_cpus", type=int, help="Number of engine workers")
    args = parser.parse_args()

    try:
        if args.list_versions:
            for record in _published_versions():
                print(_version_label(record))
            return
        if args.out_dir is None:
            parser.error("out_dir is required when downloading")
        with Engine.new(args.engine, n_procs=args.n_cpus):
            download_eww(
                args.out_dir,
                args.url_db,
                args.url_pc,
                args.verbosity,
                version=args.version,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"eww2foxes: {exc}\n")


if __name__ == "__main__":
    main()
