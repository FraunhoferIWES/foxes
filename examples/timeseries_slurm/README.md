# foxes example: _timeseries\_slurm_

Evaluation of a wind farm for a time series of uniform wind and TI states
on an HPC cluster with SLURM queue system.

`-e/--engine` selects the engine, defaulting to `slurm_cluster`. For local
execution without Slurm, use `-e numpy`; the quick runner uses this path and
never submits scheduler jobs.

## Output selection and automated runs

Use `-R/--results NAME [NAME ...]` for the calculation results (default:
`farm_results`). `-r` remains the rotor shortcut. Use `-o/--outputs NAME [NAME ...]` for
subsequent output models (default: `state_turbine_map`). Each output receives the
collected `farm_results`, or `None` when that key is absent. Results from both stages
are printed by key, followed by their value on a new line. `-nf/--nofig` skips plots,
animations and their image-only point calculations, including image files. Explicit
numerical slices, point data and NetCDF writers still run.

```console
python run.py --nofig
```

Normal aggregate runs skip this example. Run the command above directly on a
configured Slurm cluster to submit jobs. The aggregate runner's `--quick` mode
uses the local NumPy engine and bounded inputs in a temporary directory.

<!-- run-all: skip "Slurm jobs require a configured cluster; run run.py directly" -->
<!-- run-all-quick: python run.py -e numpy -->

Verbosity (`-v`/`--verbosity`) defaults to `2`. Levels `2` and `3` print every returned
result once, including non-farm and aggregated results; levels `0` and `1` suppress
these values. Use `0` for quiet execution, `1` for a concise summary, or `3` for library
progress. The aggregate runner defaults to `-v 0` and preserves explicit verbosity in an
example command.
