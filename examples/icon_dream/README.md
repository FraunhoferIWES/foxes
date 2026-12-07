# foxes example: _icon\_dream_

This example computes an offshore wind farm with inflow data from
the ICON-DREAM dataset.

## Preparations

1. Download ICON-DREAM data using the provided tool `iconDream2foxes`, e.g. for
a time period January till March 2024:

```console
iconDream2foxes "/path/to/icon/dream/output/folder" baltic 2024 1 2024 3
```

2. Download the EuroWindWakes wind farm database and power curves. Pin v2
to use the same release as the paths below:

```console
eww2foxes "/path/to/eww/output/folder" --version v2
```

Omit `--version` to download the latest Zenodo release, or run
`eww2foxes --list-versions` to list the available versions. Use the `vN`
directory printed by the command in both paths below.

## Check options

Check options by

```console
python3 run.py -h
```

## Run the calculation

Now run the `run.py` script, giving it the above folders, e.g.

```console
python3 run.py "/path/to/icon/dream/output/folder/nc/baltic/*.nc" "/path/to/eww/output/folder/v2/eww_opendatabase.csv" "/path/to/eww/output/folder/v2/power_curves"
```

## Output selection and automated runs

Use `-R/--results NAME [NAME ...]` for the calculation results (default:
`farm_results`). `-r` remains the rotor shortcut. Use `-o/--outputs NAME [NAME ...]` for
subsequent output models (default: `state_turbine_table`). Each output receives the
collected `farm_results`, or `None` when that key is absent. Results from both stages
are printed by key, followed by their value on a new line. `-nf/--nofig` skips plots,
animations and their image-only point calculations, including image files. Explicit
numerical slices, point data and NetCDF writers still run.

```console
python run.py "ICON_DREAM/*.nc" eww.csv power_curves --nofig
```

The runner executes this example in a temporary directory and removes generated
files afterward. For a normal aggregate run, place or link the prepared inputs
in this example directory under the names shown above. If there is no NetCDF
file in `ICON_DREAM/`, no `eww.csv`, or no CSV curve in `power_curves/`, the
runner reports the missing input and continues with the remaining examples.
Quick mode generates a synthetic ICON grid, farm table and power curve locally
and uses a local engine; it never downloads ICON-DREAM or EuroWindWake data.

<!-- run-all: python run.py "ICON_DREAM/*.nc" eww.csv power_curves -->
<!-- run-all-quick: python run.py icon.nc farms.csv curves --farms Synthetic -e numpy -->
<!-- run-all-requires: "ICON_DREAM/*.nc" eww.csv "power_curves/*.csv" -->

Verbosity (`-v`/`--verbosity`) defaults to `2`. Levels `2` and `3` print every returned
result once, including non-farm and aggregated results; levels `0` and `1` suppress
these values. Use `0` for quiet execution, `1` for a concise summary, or `3` for library
progress. The aggregate runner defaults to `-v 0` and preserves explicit verbosity in an
example command.
