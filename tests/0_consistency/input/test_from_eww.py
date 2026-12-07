import json
import sys
from hashlib import md5
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from foxes.core import Engine
from foxes.input.farm_layout import from_eww


def _add_release(records, assets, version, turbine_type, *, include_curve=True):
    record_id = str(100 + version)
    database = (
        ",wind_farm,latitude,longitude,rated_power,rotor_diameter,hub_height,"
        "turbine_type,commissioning_date\n"
        f"0,Test Farm,55.0,12.0,5.0,100.0,90.0,{turbine_type},2025-01\n"
    ).encode()
    archive = BytesIO()
    with ZipFile(archive, "w") as zip_file:
        stem = (
            turbine_type.replace(" ", "_").replace("/", "_")
            if include_curve
            else "Other_Type"
        )
        zip_file.writestr(f"power_curves/{stem}.csv", "ws,power,ct\n4,50,0.8\n")
        zip_file.writestr("../outside.csv", "do not extract")
    entries = {}
    for name, content in {
        f"2026120{version}_eww_opendatabase.csv": database,
        "power_curves.zip": archive.getvalue(),
    }.items():
        assets[f"https://zenodo.org/api/records/{record_id}/files/{name}/content"] = (
            content
        )
        entries[name] = {
            "checksum": f"md5:{md5(content, usedforsecurity=False).hexdigest()}"
        }
    records[version] = {
        "id": record_id,
        "versions": {"index": version},
        "files": {"entries": entries},
    }


@pytest.fixture
def zenodo(monkeypatch):
    records: dict[int, dict[str, Any]] = {}
    assets: dict[str, bytes] = {}
    downloads: list[str] = []

    def read_metadata(request, timeout):
        assert request.get_header("Accept") == "application/vnd.inveniordm.v1+json"
        url = request.full_url
        if url.endswith("/versions/latest"):
            data = records[max(records)]
        else:
            page = int(url.split("page=")[1].split("&")[0])
            versions = sorted(records, reverse=True)
            data = {
                "hits": {"hits": [records[versions[page - 1]]]},
                "links": {"next": "next page"} if page < len(versions) else {},
            }
        return BytesIO(json.dumps(data).encode())

    def download(url, path, verbosity):
        downloads.append(url)
        if url not in assets:
            return -1
        path.write_bytes(assets[url])
        return 1

    monkeypatch.setattr(from_eww, "urlopen", read_metadata)
    monkeypatch.setattr(from_eww, "download_file", download)
    return records, assets, downloads


def test_latest_and_pinned_releases_use_separate_complete_directories(tmp_path, zenodo):
    records, assets, downloads = zenodo
    _add_release(records, assets, 2, "Test/Type A")
    old_database = tmp_path / "eww_opendatabase.csv"
    old_database.write_text("old download")

    with Engine.new("numpy", verbosity=0):
        database_v2, curves_v2 = from_eww.download_eww(tmp_path, verbosity=0)
        _add_release(records, assets, 3, "Test Type B")
        database_v3, curves_v3 = from_eww.download_eww(tmp_path, verbosity=0)
        assert from_eww.download_eww(tmp_path, version="v2", verbosity=0) == (
            database_v2,
            curves_v2,
        )

    assert database_v2 == tmp_path / "v2" / "eww_opendatabase.csv"
    assert database_v3 == tmp_path / "v3" / "eww_opendatabase.csv"
    assert ",Test/Type A," in database_v2.read_text()
    assert ",Test Type B," in database_v3.read_text()
    assert {path.name for path in curves_v2.iterdir()} == {"Test_Type_A.csv"}
    assert {path.name for path in curves_v3.iterdir()} == {"Test_Type_B.csv"}
    assert not list(tmp_path.rglob("outside.csv"))
    assert old_database.read_text() == "old download"
    assert [url.split("/")[5] for url in downloads] == ["102", "102", "103", "103"]


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing_asset", "must publish exactly one power_curves.zip"),
        ("failed_download", "Could not download"),
        ("wrong_checksum", "checksum mismatch"),
        ("missing_curve", "Missing EuroWindWakes power curves"),
    ],
)
def test_invalid_release_does_not_publish_partial_files(
    tmp_path, zenodo, failure, message
):
    records, assets, _ = zenodo
    _add_release(
        records, assets, 2, "Test Type", include_curve=failure != "missing_curve"
    )
    archive_url = next(
        url for url in assets if url.endswith("/power_curves.zip/content")
    )
    if failure == "missing_asset":
        del records[2]["files"]["entries"]["power_curves.zip"]
    elif failure == "failed_download":
        del assets[archive_url]
    elif failure == "wrong_checksum":
        assets[archive_url] = b"incorrect bytes"

    with Engine.new("numpy", verbosity=0):
        with pytest.raises((RuntimeError, ValueError), match=message):
            from_eww.download_eww(tmp_path, verbosity=0)
    assert list(tmp_path.iterdir()) == []


def test_missing_cached_curve_does_not_trigger_reuse(tmp_path, zenodo):
    records, assets, downloads = zenodo
    _add_release(records, assets, 2, "Test Type")
    with Engine.new("numpy", verbosity=0):
        database, curves = from_eww.download_eww(tmp_path, verbosity=0)
        (curves / "Test_Type.csv").unlink()
        with pytest.raises(ValueError, match="Missing EuroWindWakes power curves"):
            from_eww.download_eww(tmp_path, verbosity=0)

    assert database.is_file()
    assert len(downloads) == 2


def test_latest_lookup_failure_does_not_fall_back_to_a_cached_release(
    tmp_path, zenodo, monkeypatch
):
    records, assets, downloads = zenodo
    _add_release(records, assets, 2, "Test Type")

    def unavailable(request, timeout):
        raise OSError("offline")

    with Engine.new("numpy", verbosity=0):
        from_eww.download_eww(tmp_path, verbosity=0)
        monkeypatch.setattr(from_eww, "urlopen", unavailable)
        with pytest.raises(
            RuntimeError, match="Cannot read EuroWindWakes metadata.*offline"
        ):
            from_eww.download_eww(tmp_path, verbosity=0)
    assert len(downloads) == 2


def test_custom_database_url_keeps_the_explicit_output_folder(tmp_path, zenodo):
    records, assets, downloads = zenodo
    _add_release(records, assets, 2, "Test Type")
    database_url = next(url for url in assets if url.endswith(".csv/content"))
    custom_url = "https://example.org/layout.csv"
    assets[custom_url] = assets[database_url]

    with Engine.new("numpy", verbosity=0):
        database, curves = from_eww.download_eww(
            tmp_path, url_database=custom_url, version="v2", verbosity=0
        )
    assert database == tmp_path / "eww_opendatabase.csv"
    assert curves == tmp_path / "power_curves"
    assert database.read_bytes() == assets[custom_url]
    assert downloads[0] == custom_url
    assert "/records/102/" in downloads[1]


def test_cli_lists_all_versions_and_rejects_unpublished_version(
    tmp_path: Path, zenodo, monkeypatch, capsys
):
    records, assets, downloads = zenodo
    _add_release(records, assets, 1, "Test Type A")
    _add_release(records, assets, 2, "Test Type B")
    monkeypatch.setattr(sys, "argv", ["eww2foxes", "--list-versions"])
    from_eww.main()
    assert capsys.readouterr().out.splitlines() == ["v2", "v1"]

    monkeypatch.setattr(
        sys, "argv", ["eww2foxes", str(tmp_path), "--version", "v3", "-e", "numpy"]
    )
    with pytest.raises(SystemExit) as error:
        from_eww.main()
    assert error.value.code == 1
    assert "version v3 was not found" in capsys.readouterr().err
    assert not downloads
