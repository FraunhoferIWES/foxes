# FOXES Development Guide

## Purpose

This guide collects repeatable repository workflows for human contributors and
coding agents. [AGENTS.md](../AGENTS.md) is the entry point for repository policy;
[architecture](architecture.md) explains runtime ownership and contracts; and
[naming conventions](naming-conventions.md) defines FOXES vocabulary, types,
dimensions, and identifiers. [Docstring conventions](docstrings.md) define the
public Python documentation contract.

Prefer a focused check that can disprove the current change before running a
broad suite. See [development closure](#development-closure) for the required
validation, review, documentation and changelog.

When fixing a bug, ask whether the same cause can affect sibling models or
implementations, including future ones. Fix it at the shared owner when
possible. Consult the requester before implementing an isolated workaround.

## Forward-Only Development

FOXES development is strictly forward-looking by default under
[ADR-0001](adr/0001-forward-only-development.md). Implement the target contract
directly, update all maintained callers, and remove the superseded code, tests,
examples, aliases, formats, fallback behavior, and documentation in the same
change.

Do not add a compatibility shim, deprecation branch, dual input format, or other
legacy path for convenience. A legacy exception requires explicit user
authorization, a bounded scope, and an ADR with an objective removal condition.
Identifying downstream impact remains mandatory; preserving the old contract
does not.

## Environment And Dependencies

FOXES supports Python 3.10 through 3.14. Keep production syntax compatible with
3.10 even when developing on a newer interpreter.

`pyproject.toml` owns supported runtimes, dependencies, extras, and tool
configuration. Use `uv` for local Python workflows:

```console
uv sync --extra dev --extra test --extra mpi --extra shp --upgrade
uv run pytest tests
uv run pre-commit run --all-files
```

The first command is the default local synchronization. Purpose-specific CI and
documentation jobs use narrower extras as shown later in this guide.

The dependency sets in `pyproject.toml` are optional extras, not uv dependency
groups. Install them with `--extra`; `--dev` does not select the `dev` extra.
Multiple extras can be combined by repeating the option.

| Extra | Use |
|---|---|
| `test` | pytest, notebook tests, pre-commit, mypy, and test runtime support |
| `dev` | interactive development and object-size investigation |
| `doc` | Sphinx with Napoleon, AutoAPI, MyST-NB, and documentation notebooks |
| `opt` | `foxes-opt` integration |
| `icon_dream` | ICON-DREAM conversion dependencies |
| `era5` | ERA5/metpy support |
| `shp` | geospatial shapefile support |
| `mpi` | MPI engine support |
| `ray` | Ray engine support |
| `multiprocess` | multiprocess backend support |
| `dask` | Dask and distributed/jobqueue support |
| `engines` | All optional engine packages, combining `dask`, `mpi`, `multiprocess` and `ray` |

Install all engine packages with `uv sync --extra engines` (or
`pip install 'foxes[engines]'` for a published release). This aggregate extra
reuses the individual engine extras so their version requirements stay aligned.
NumPy, single-chunk, thread and standard-library process engines need no
additional packages. MPI still requires a system MPI runtime, and Slurm-backed
Dask clusters require an available Slurm installation; the extra installs Python
packages, not external execution infrastructure.

### Engine Validation And Progress

Farm and point progress headers report worker counts for parallel engines.
NumPy and single-chunk engines report a loop over chunks instead: chunks run
synchronously in the calling process without a worker pool.
Synchronous loops update progress after every chunk and before executing the
next. Eager parallel backends refill a rolling queue when workers complete
chunks, but update progress only as results are merged in submission order.
The straggler regression holds the first chunk until the queue reaches its
bound and verifies ordered collection and failure cleanup. Lazy Dask progress
remains batch-based so graph scheduling retains concurrency. Redirected logs
still use bounded percentage snapshots; interactive bars may throttle redraws.

Run engine, algorithm and farm-output checks together:

```console
uv run pytest tests/0_consistency/engines tests/0_consistency/algorithms tests/2_models/test_farm_results_outputs.py
```

For turbine performance evaluation, run
`uv run pytest tests/2_models/turbine_models/test_evaluation.py tests/0_consistency/core/test_farm_controller_tmodel_sels.py -q`.
Synthetic cases verify exact annualized yields, P75/P90 factors, mixed turbine
power units, changing turbine order, full-shaped selections, explicit failures
and read-only running model state. Ratio regressions cover
zero-power ratios without division warnings (`0 / 0` becomes zero; nonzero
power over zero ambient power becomes positive infinity), while preserving
NaNs and rejecting invalid nominal capacities. Coverage includes integer power
inputs, signed zeros and empty/scalar selections.
Real Downwind/Iterative calculations cover
NumPy, single-chunk, thread and process engines, model-specific turbine
selections, no-wake farms and ambient-only metrics. Model-name filtering checks
ensure the final evaluation pass does not rerun other turbine models.
Output-selection regressions request derived fields without registering any
turbine evaluation model, covering Downwind/Iterative, original turbine order,
ambient runs and NumPy/thread/process chunks. Unrestricted collectors retain
available fields only. Collector/writer aggregation is tested separately from
the superseded evaluation APIs.
Iterative cases include final power under-relaxation and original-order model
selection masks.

Real Ray/MPI parity tests are opt-in with `FOXES_TEST_CLUSTER_ENGINES=1`.
Use only a configured runtime and bounded worker counts; Slurm lifecycle checks
use synthetic infrastructure rather than submitting jobs. Local Dask defaults to
process scheduling and resolves bounded batches concurrently.

For adopted animations, run
`uv run pytest tests/2_models/test_flow_animations.py -q`.
For the remaining adopted writers, tables, maps, points and metadata plots, run
`uv run pytest tests/2_models/test_remaining_outputs.py -q`.
Supplied plain tables must bypass both farm calculation and backend dispatch,
including in mixed lists. Check lifecycle restoration, reordered states,
unchanged inputs, static/scalar fields, unit normalization, reuse and NetCDF
writing. Check that selecting lazy inputs loads only the required blocks.
Aggregating tables and fresh scientific runs must retain chunk
collection; compare supplied-result reductions with fresh calculations.
These cases verify all algorithm entry points, uneven NumPy/thread/process
chunks, state-free weighted point payloads, dynamic coordinates, original-order
renaming/CSV tables and parent-only plotting. YAML-only Matplotlib calls are
tested separately from model execution, including shared figures and entirely
figure-less execution. They do not require a pyplot output class.
For constructor-defined evaluation, layout, rose and slice outputs, also run
`uv run pytest tests/2_models/test_output_contract.py tests/0_consistency/test_output_grids.py tests/2_models/model_smoke/test_output_nc_writers.py -q`.
These tests exercise all three algorithm entry points, unchanged string/list
selectors, actual supplied target ordering, precomputed reuse without science,
first-source reuse across composed grids, bounded point blocks, all planes, state selection,
YAML execution and single-write multi-plane datasets. They also verify that all
adopted consumers are registered as lightweight model-book presets, that slice
factories validate plane/reduction choices, and that named presets execute
through the unchanged string/list selector. Slice-first hierarchy regressions
verify that static flow plots never initialize animation behavior or expose
animation-labelled shared data. Exact precomputed values, target reordering and
weighted means are checked in every plane in both NumPy and xarray formats.
Run `uv run pytest tests/2_models/test_output_payloads.py -q` for compact worker
payloads. Synthetic cases assert eliminated dimensions, fixed-size rose bins,
selected layout geometry and singleton static coordinates,
not just final numerical parity. Generated means also check point-block limits
and the absence of whole-grid state histories. The tests cover uneven chunks,
zero-weight NaNs,
turbine-dependent weights,
negative point/state positions, global denominator thresholds, optional flow
vectors/overlays and NumPy/thread/process parity. Full datasets and animation
frames retain their required state-resolved fields. Interval writer tests check
file submission during collection, independent storage for the unwritten remainder
and shared tile retention with nested outputs in either order. Chunk writer
tests check files and the absence of writer-only data in worker results. Engine
tests check that writes overlap on the existing worker pool, share a bounded batch across
writers and finish or are cleaned up before the calculation returns.
Run `uv run pytest tests/2_models/test_result_aggregation.py -q` for domain
aggregation. Verify `aggregate_turbines`, `aggregate_points` and independent
`aggregate_states`, physical sums/means, recomputed power ratios, mixed-unit
conversion, unassigned groups and per-entity normalization over partial selections.
Inspect worker payloads for eliminated dimensions, including file-interval
statistics before parent assembly. Compare uneven state/target tiles and exact
count/calendar files, not averages of chunk means.
Single-file farm writing is covered in `test_farm_results_outputs.py` and
`test_remaining_outputs.py`: compare complete NetCDF datasets with matching
collectors for every turbine/state aggregation, compose multiple writers,
retain exact filenames and units, propagate failures, keep write options
parent-owned, and exercise fresh and supplied results on NumPy/process engines.
Point collection is owned by `PointResultsOutput`; slices own their grid
configuration and formatting. The point, contract, payload and animation suites
verify shared aggregation keys, retained array identities, independently filtered
final results and partial selections in both output orders. Check reused state
labels and packed locations, geometry-based plane matching, independent farm
weights and target weights, and ambient parity across generated-point runs.
Run `uv run pytest tests/2_models/test_output_units.py tests/2_models/turbine_models/test_evaluation.py -q`
for output unit metadata and power conversion. Check returned and written
farm/point datasets, renamed tables/slices, rose frequencies, normalized rotor
metadata, mixed-unit aggregation and repeated output processing. Cross-engine
and Iterative cases must preserve native solver history while public power uses
the smallest turbine-type unit; Sequential accumulation must preserve units.
Run `uv run pytest tests/2_models/test_aggregation_configuration.py tests/2_models/test_windio_outputs.py -q`
for the complete aggregation preset matrix and YAML/WindIO integration.
Resolve every selector to its actual class/options, including named field sets,
filters and all writer policies. Verify scalar pre-reduction counts over partial
selections and uneven worker tiles, exact per-file provenance and NetCDF
serialization. Raw collectors must not gain aggregation counts. Check preset
copy isolation, selection references, invalid flags and normalized/circular
WindIO flow means without changing existing slice weighted-sum semantics.
Grouped model-book checks use `farms_results`, `cluster_results` and
`total_results`, verify
matching writer stems, and reject superseded or redundant grouped spellings.
Run `uv run pytest tests/2_models/test_model_book.py -q` for model-book precedence:
check unique factory templates, every closed option, advertised examples and
representative numeric tokens against actual lookup and constructor parameters.
Disable factory caching during precedence tests. Membership alone does not prove
that a finite-option factory will construct the requested name.
For wake-growth changes, also run
`uv run pytest tests/0_consistency/core/test_wake_k.py tests/2_models/turbine_models/test_kTI_model.py tests/2_models/test_niayifar.py tests/2_models/test_turbopark_defaults.py tests/2_models/test_jensen_turbopark_ambient_ti.py -q`.
Verify intercept/multiplier ordering, state-turbine coefficients and selections,
ambient TI, removed-input errors, unchanged constant-growth tokens and WindIO
translation without changing its external schema.
Style cleanup of changed files separates component construction, state
selection, payload validation and tile assembly from their lifecycle coordinators;
keep declarative field tables intact rather than splitting them for line counts.
Run `MPLBACKEND=Agg uv run pytest tests/2_models/test_output_show.py -q` for
noninteractive rendering. Tests never use `show=True`, including mocked checks.
The shared pytest configuration disables display on test-owned model-book
presets/factories and rejects enabled display at the output hook. Tests verify
suppression, unchanged results, real encoded files, frame rates and figure
cleanup. Failure cases check that plots preserve caller-owned figures and
release newly opened figures, including earlier frames in a failed flow plot.
Static model-book plotting presets normally enable display; animation
presets do not. Set `show=False` for headless scripts rather than changing the
library's backend or swallowing warnings. See
[ADR-0021](adr/0021-noninteractive-animation-and-tests.md).
Synthetic tests verify actual GIF frames, finalization-only rendering, numerical
point parity, bounded grid blocks, shared coordinates, target reuse, private
payloads, selection errors and writer cleanup. NumPy, single-chunk, threads,
process, multiprocess, local Dask and local distributed-cluster farm runs are
covered; point runs also exercise NumPy/threads/process collection. MP4 encoding
is tested when external ffmpeg is available.
Iterative cases verify requested-output initialization, calculation, buffering
and finalization occur only in the final evaluation pass. Streamline tests
compare animation fields against point results from both the same algorithm
and an independently initialized algorithm, avoiding shared-cache false parity.
Engine regressions in `tests/0_consistency/engines/test_output_execution.py`
also compare Downwind and Iterative streamline farm/point fields with straight
rotor-direction wakes in uniform wind. They exercise opposite directions,
selected/reordered state labels and multiple target chunks on NumPy, single,
threads and process engines. Iterative-to-point reuse must respect supplied
farm fields, including explicitly changed thrust coefficients, without
requiring an intervening output-only calculation.
Memory checks verify that coordinates are not loaded during initialization and
that grids and state-sized boolean selection masks stay out of running model
instances. Supplied targets bypass grid generation. Tests check that raw
configuration is restored from the lifecycle stash, and worker calculations
leave model serialization unchanged.
Plotting-output regressions in `tests/2_models/test_remaining_outputs.py` also
attach non-serializable sentinels to real figures, require running output
serialization below 32 KiB, and verify exact parent figure/axes reuse through
NumPy and process engines. They cover every figure-producing output family,
initial-result ownership, private-key consumption and worker/rendering failure
restoration. Each output handles its own private initial-result entries and
named stash fields explicitly, without a shared attribute registry or ownership
bundle. Rendering hooks must not restore plotting objects onto running models.
Run `uv run pytest tests/2_models/test_binned_reduction.py -q` for native support
roses: regular and scattered support, exact native bins and weights, output
reuse across algorithms, metadata-only execution without scientific dispatch,
process serialization, supplied figures and failure restoration.

For synchronized flow/turbine animations, also run
`uv run pytest tests/2_models/test_flow_turbine_animation.py tests/3_examples/test_output_selection.py -q`.
These checks cover reusable trace configuration, original turbine ordering,
selected-state numerical parity, real two-panel GIF/MP4 encoding, failure
cleanup and the `dyn_wakes` example's local output registrations.

For iterator animation workflows, also run
`uv run pytest tests/2_models/test_sequential_animation_outputs.py -q`.
Animation composition is exported from `foxes.models.outputs`; all Sequential
plugins are exported from `foxes.models.seq_plugins`. Namespace checks ensure
the moved classes are not retained as legacy aliases.
These checks cover step-local numerical parity, state/chunk selections, real
GIF/MP4 output, synchronized traces and debug overlays, fractional frame rates,
and explicit model-selection errors. Execute changed animation notebooks with
`uv run pytest --nbmake notebooks/dyn_wakes.ipynb notebooks/timelines.ipynb notebooks/sequential.ipynb --nbmake-timeout=1800`.
Timeline state-chunk parity is covered by
`uv run pytest tests/2_models/test_timelines_chunking.py -q`: initial source
guesses converge to full-state results on NumPy and process engines. The
timelines notebook exercises state chunks and bounded point evaluation together.

Run all examples quietly with
`uv run python examples/run_all.py --quick --nofig`.
Every example accepts `-v`/`--verbosity`. The runner passes `-v 0` by default,
prints one entry per example and an aggregate completion summary, and propagates
diagnostics without global output redirection. Standalone scripts default to
level `2` (reports); level `1` selects a concise summary and `3` enables library
progress. Explicit verbosity in a
documented example command takes precedence over the runner default.
Plot-variable selection uses `--var`, leaving `-v` reserved for verbosity.
Levels `2` and `3` print every returned result from both calculation and
post-processing, with its key on a separate line before its value. This includes
non-farm/aggregated values and every comparison or optional benchmark case;
levels `0` and `1` suppress these values. Empty mappings never fabricate farm
data. YAML/WindIO retain their own farm reporting and receive the same unreduced
example level, with scientific verbosity reduced inside their readers.
Animation examples forward this level directly to their selected animation
outputs. Level `1` announces creation; level `2` adds writing and successful
completion messages, frame counts and encoder settings; level `3` also reports
individual frame composition and encoding. Level `0` stays quiet, and failed
writes never announce completion.
Tests execute every example once and assert quiet algorithm/engine instances,
no figure creation or image-only point calculations, restored configuration
and no remaining artifacts. Necessary numerical slices, exports and binned-input
reduction retain their point evaluation.
Mocked reporting tests cover every Python script at levels `0` through `3`,
collected/grouped results, missing collectors and non-farm outputs
without repeating their numerical example calculations.
These contract tests prepare quick-input files once per script at module scope,
then copy them into a fresh isolated directory for each case. Do not share
mutable model books, algorithms, configuration or test outputs between cases.

Engine `progress_bar=True` automatically uses tqdm for terminals/notebooks and
newline-only snapshots for logs. Unicode terminal bars are selected when the
stream supports them. Use `False` for explicit snapshots, `None` for no progress,
or `verbosity=0` for a quiet engine. Progress goes to stderr; a full chunk counter
is followed by output finalization before success is reported. No notebook widget
dependency is required: tqdm selects the available notebook/text renderer.
Algorithm progress labels identify the upstream FOXES operation, for example
`ProcessEngine [Downwind.calc_farm]` or `ProcessEngine [Iterative.calc_points]`.
The prefix is the concrete algorithm class, including subclasses such as
`Sequential`, rather than the base `Algorithm` class or a unique instance name.
Direct engine calls may supply keyword-only `progress_label`; when unset they
use the model class, not its unique instance name.
Farm and point calculation title lines include the selected engine's worker
count, for example `using 7 workers`.
The launch helper and both default-engine delegation paths forward this label
unchanged; intermediate dispatch functions do not replace the upstream operation.

Select NetCDF writers through output models rather than engine calculation
options. Engine output tests cover worker-local chunk files and count-limited
buffered files, including file completion before the engine returns.

Put a new dependency in the narrowest justified extra. A dependency required by
an import of base `foxes` belongs in the main dependencies; an optional adapter
must not make its package mandatory. `uv.lock` is currently ignored and is not a
repository source of dependency versions.

### Security Floors

The 2026-10-13 audit checked all published, non-yanked stable versions admitted
by direct build, runtime, and extra requirements against public OSV advisories.
The following minimum versions exclude the affected releases identified by that
audit:

| Dependency | Minimum | Scope | Advisories |
|---|---|---|---|
| tqdm | 4.66.3 | Runtime | [GHSA-g7vv-2v7x-gj9p](https://github.com/advisories/GHSA-g7vv-2v7x-gj9p) |
| Requests | 2.33.0 | `icon_dream` | [GHSA-9hjg-9r4m-mvj7](https://github.com/advisories/GHSA-9hjg-9r4m-mvj7), [GHSA-9wx4-h78v-vm56](https://github.com/advisories/GHSA-9wx4-h78v-vm56), [GHSA-gc5v-m9x4-r6x2](https://github.com/advisories/GHSA-gc5v-m9x4-r6x2) |
| GeoPandas | 1.1.2 | `shp` | [GHSA-6497-prx7-gpmq](https://github.com/advisories/GHSA-6497-prx7-gpmq) |
| Distributed | 2026.1.0 | `dask`, `doc` | [GHSA-c336-7962-wfj2](https://github.com/advisories/GHSA-c336-7962-wfj2) |
| JupyterLab | 4.6.4 | `doc`, `test`, `dev` | [GHSA-3325-v43h-43rv](https://github.com/advisories/GHSA-3325-v43h-43rv), [GHSA-3jqq-pw4j-pqcj](https://github.com/advisories/GHSA-3jqq-pw4j-pqcj), [GHSA-6966-vjj6-99xv](https://github.com/advisories/GHSA-6966-vjj6-99xv) |
| Tornado | 6.5.9 | `doc`, `test`, `dev` | [GHSA-3hv7-mjh2-fv65](https://github.com/advisories/GHSA-3hv7-mjh2-fv65), [GHSA-c2m8-h5v5-343r](https://github.com/advisories/GHSA-c2m8-h5v5-343r), [GHSA-chx6-46f5-w4vp](https://github.com/advisories/GHSA-chx6-46f5-w4vp) |

Dask also requires >=2026.1.0 to align with the patched Distributed release.

The 2026-12-07 audit raised three floors without changing Python support:

| Dependency | Minimum | Scope | Advisories |
|---|---|---|---|
| lxml-html-clean | 0.4.7 | `doc` | [GHSA-5gvf-7wqf-r4cv](https://github.com/advisories/GHSA-5gvf-7wqf-r4cv), [GHSA-vfhw-gfwp-vxfj](https://github.com/advisories/GHSA-vfhw-gfwp-vxfj) |
| nbconvert | 7.17.2 | `dev`, `doc`, `test` | [GHSA-pjvx-prjx-h659](https://github.com/advisories/GHSA-pjvx-prjx-h659) |
| setuptools | 84.1.0 | Build, `dask`, `doc` | [GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) |

The audit also found affected Pillow and Tornado releases in `dev`, `doc`,
and `test`. The first versions that address all findings, Pillow 13.0.0 and
Tornado 6.6.1, require Python 3.11 or newer. This remains a release blocker
for those extras on Python 3.10; no exception has been approved.

The 2026-12-15 pre-release audit checked 636 stable, non-yanked versions
admitted by 42 direct dependencies. It confirmed the same two blockers and
found no affected releases for the other direct dependencies. The all-extras
export still resolves to affected versions of Pillow and Tornado on Python
3.10.

These declarations do not replace an audit of a resolved environment: transitive
dependencies, native libraries, and later advisories remain outside this check.

## Finding The Owning Code

Start from the smallest behavior owner, then inspect one abstraction boundary
and the nearest tests.

| Change | Start in | Then inspect |
|---|---|---|
| Core model lifecycle or data lookup | `foxes/core/` | Concrete callers and `tests/0_consistency/` |
| Wake, rotor, turbine, ground, or point behavior | `foxes/models/` | Its core base class, `ModelBook`, and `tests/2_models/` |
| Farm/point orchestration | `foxes/algorithms/` | Core algorithm contract and consistency tests |
| Chunking or parallel execution | `foxes/engines/` | Engine contract and engine consistency tests |
| State or file ingestion | `foxes/input/` | Input docs, examples, and boundary/error tests |
| Chunk-based output collection or writing | `foxes/models/outputs/` | `foxes/core/output.py`, Downwind, pool engine and farm-output tests |
| Constructor-defined outputs | `foxes/models/outputs/` | Selected fields, private chunk payloads and parent-owned finalization |
| Factory, geometry, or shared infrastructure | `foxes/utils/` | All owning call sites and `tests/4_utils/` |
| Public import | Owning package `__init__.py` | Root exports, API docs, and import tests |

Useful searches include the class or function name, the relevant `FC` dimension,
the relevant `FV` variable, and the model-book key. Search examples and YAML
files before changing a constructor or registered name; they are often the most
direct view of the public contract.

Do not treat `build/lib/foxes/` as source. The maintained package is `foxes/`.

### Dependency Boundaries

Do not explicitly import or reference a derived class without the user's
prior, explicit approval. Depend on contracts rather than checking for or
special-casing subclasses. Keep implementation-specific behavior with the
component that owns it.

Algorithms coordinate execution; they should not contain special cases for
individual rotors, states readers, or other models' internals. See
[module boundaries](architecture.md#module-boundaries) for where those
responsibilities belong.

## Code Quality

These rules elaborate the [engineering rules](../AGENTS.md#engineering-rules):

- Prefer idiomatic, readable code over cleverness. Write code that reads
	naturally, as if written by a human: clear names, direct control flow and
	purposeful explanations.
- Start every logical code block with a brief, one-line comment explaining its
	purpose, and always separate logical blocks with a blank line.
- Put docstrings first in module, class and function bodies. Implementation
	comments belong below the complete docstring, never directly above it.
	`tests/4_utils/test_source_style.py` checks package code, tests, examples and
	notebook code cells for this placement rule.
- Keep each module focused on one concern. Keep functions under 40 lines and
	files under 700 lines where practical; justify exceptions in the completion
	report.
- Validate external input at its boundary. Never hardcode secrets or evaluate
	untrusted input. Keep transport security enabled.
- Raise contextual library exceptions. Do not use empty catch blocks, swallow
	exceptions, or configure global application logging.
- Write clear, polished NumPy-style public documentation following
	[docstring conventions](docstrings.md).
- Record intentional compromises as
	`TODO(minor): <specific, actionable description>`, never vague deferred-work
	markers.

For all models, follow the
[model lifecycle and parallelization contract](architecture.md#model-lifecycle).
Prepare persistent configuration before running; runtime state belongs in
chunk containers, local variables, engine-owned chunk stores or explicit result
mappings, not on `self`.

## Documentation And Decision Records

Update documentation whenever a public API, CLI option, configuration value,
dependency, setup process, or build/deployment process changes. Review every
affected public docstring, including unchanged docstrings for continued
correctness, and deliver any updates with the code. Examples must be runnable.
Keep all affected FOXES facts synchronized; known drift blocks completion.

When a human or AI establishes, selects, changes or supersedes a durable
decision, update the relevant record in the same change:

- [Architecture](architecture.md): system context, selected technologies, module
	ownership, public contracts, data ownership, integrations, security,
	operational practices and cross-cutting decisions.
- [Naming conventions](naming-conventions.md): domain vocabulary and stable
	names for code, files, contracts, configuration and identifiers.
- [ADRs](adr/README.md): consequential architectural or naming decisions, using
	the index's rules for new and superseding records.

Record confirmed decisions, not alternatives presented as decisions, guesses
or placeholders. Ask a focused question when the decision is materially unclear.
Keep general policy in `AGENTS.md` concise: retain critical guardrails there,
link to these owning guides for detail, and avoid circular links that leave a
requirement unspecified.

## Before-Release Review

Before a release, review the complete maintained source and documentation
against the current project version and the last released version on `main`.
Do not treat prior changelog or documentation prose as evidence when code or
tests contradict it.

- Check the versions allowed by `pyproject.toml` for direct build, runtime,
  and optional dependencies against current public [OSV advisories](https://osv.dev/).
  Check all admitted stable, non-yanked versions, not just the resolved
  versions. See [Security Floors](#security-floors) for scope.
- After finalizing the dependency floors, regenerate `pkg_info.txt` from the
  repository root using the exact command in its header:
  `uv export --no-hashes --all-extras --format requirements-txt -o pkg_info.txt`.
- Run the repository-wide style and type checks with
  `uv run pre-commit run --all-files`. Review Python docstrings against
  [docstring conventions](docstrings.md), including public constructors,
  methods, properties and extension hooks; automated formatting alone is not a
  docstring review.
- Update the final `CHANGELOG.md` section using the [changelog rules](#changelog).
  Report each changed class at most once, remove implementation-level detail,
  and verify every claim against the code and the `main` release baseline.
- Review every `docs/source/` page for accuracy, precision, and working links
  and references. Make user-facing guides easy to follow: lead with common
  tasks and simple examples, and keep implementation detail and narrow
  scenarios in the relevant reference or developer guide.
- In [the documentation index](source/index.rst), replace outdated
  `versionadded` and `versionchanged` entries with at most three highlights
  for the current release. Reserve them for major new features, other changes
  that matter to users, and public API changes such as renames. List minor bug
  fixes in the changelog instead.
- Check that the [output notebook](../notebooks/outputs.ipynb) shows every
  public visual output type with a short, runnable example and a brief
  explanation of what to look for.
- Keep `AGENTS.md` focused on guardrails and links. Verify architecture,
  naming, development guidance, ADR status and content, and other related
  documentation for accuracy and contradictions.
- Review the smoke suite for coverage of current public workflows. Do not edit
  verification tests. Remove tests only when they are clearly obsolete
  development checks or duplicates, not to avoid failures. Keep checks aligned
  with GitLab CI, GitHub CI and conda-forge feedstock expectations; do not
  simulate conda-forge runs. Run
  `uv run pytest tests/2_models/model_smoke tests/3_examples -q` and the full
  `uv run pytest tests` suite.

## Focused Validation

For changes that affect the [HPC design scenarios](architecture.md#hpc-design-scenarios),
verify numerical parity on small heterogeneous cases across orders, chunk sizes,
and applicable engines. Check scaling separately by varying turbines per farm,
states per chunk, and wake reach; report per-rank peak memory, data transferred
or retained between chunks, and elapsed time on the MPI cluster when available.
Label local synthetic measurements and any untested production-scale behavior.

For in-memory dataset selection, run
`uv run pytest tests/2_models/test_dataset_states.py -q`. Regressions check
prepared spatial footprints and actual NumPy/process state chunks, numerical
parity with file-backed loading, explicit selection ordering and reuse of an
unchanged read-only source across farms.
The same suite checks `crop_to_farm=False` with in-memory, preloaded NetCDF and
on-the-fly sources, NumPy/process chunks, output grids and points beyond the
farm horizontally and vertically, and preserved explicit selections/bounds.
WindIO tests verify uncropped resource support and strict regular-grid
out-of-source errors.

Run the narrowest applicable command first:

```console
# One test
uv run pytest tests/path/test_module.py::test_behavior -q

# One test module or model family
uv run pytest tests/path/test_module.py -q

# Production type checking, as configured in pyproject.toml
uv run mypy foxes

# Repository hooks on touched files
uv run pre-commit run --files foxes/path.py tests/path/test_module.py
```

For the implemented chunk-based farm outputs, run:

```console
uv run pytest tests/2_models/test_farm_results_outputs.py -q
```

These tests cover dataset selection, state coordinates, broadcast/uniform
weights, metadata, real NetCDF file counts and encodings, calendar boundaries,
ISO week years, invalid inputs, asynchronous write failures and output
composition. Real Downwind runs compare NumPy and thread results across
different state-chunk sizes, changing wind directions and normalized weights.
The tests use synthetic inputs and temporary output directories.

Those farm-output tests validate their NumPy/thread paths. Broader engine,
algorithm and animation coverage is described above; do not treat one focused
suite as certification of every runtime. Tests that require arbitrary or
model-specific fields must request the explicit ``farm_results_all`` or
``point_results_all`` preset instead of relying on the finite default selection.

For the analogous point outputs and their shared farm-writer policies, run:

```console
uv run pytest tests/2_models/test_point_results_outputs.py tests/2_models/test_farm_results_outputs.py -q
```

Point regressions use immutable synthetic `TData` and temporary real NetCDF
files. They cover both engine chunk axes, exact count/calendar intervals,
ISO week years, ambient/waked selections, shared collector/writer buffers, dynamic
geometry and every target point. Real NumPy/thread/process calculations and
precomputed-point runs verify model-book default/all selectors without giving
outputs responsibility for scientific chunking. Packing, filename transforms,
invalid coordinates, incomplete/duplicate tiles and worker errors are explicit
checks.

Before closure, broaden to the repository gates:

Reference-calibrated sector-field changes should include
`tests/2_models/test_sector_field_mapping.py` and
`tests/2_models/test_ref_point_fields.py`. These cover original field-state
identity across locally sorted directions, north wraparound, blending choices,
and chunk boundaries.

```console
# Full Python test suite, required when code files changed
uv run pytest tests

# Notebook execution used by CI
uv run pytest --nbmake notebooks

# All formatting, linting, type, and file-hygiene hooks
uv run pre-commit run --all-files
```

Pre-commit owns the configured Ruff and mypy invocations. A hook can modify a
file and still exit non-zero; inspect the diff and rerun it.

Run notebooks with `MPLBACKEND=Agg` in an isolated copy of `notebooks/` and
`examples/` when checking generated files and animations. Do not overwrite
notebook outputs during validation. Keep notebook process counts explicit and
bounded; this changes execution resources, not the scientific inputs. Compare
each plotted case using that case's algorithm/results, rather than the last
algorithm left in a loop.

## Development Closure

A change is not complete until all closure evidence describes the final working
tree:

1. When code files changed, add or update tests for changed logic. Run the most
	discriminating focused tests first, then run `uv run pytest tests`
	successfully. Documentation-only changes run their applicable link, render,
	version, or structure checks instead.
2. Complete an explicit coding-style review of every changed code file, covering
	changed blocks and their directly affected context against
	[code quality](#code-quality),
	[naming conventions](naming-conventions.md) and
	[docstring conventions](docstrings.md). Check import grouping, descriptive
	names, logical-block structure and spacing, purposeful comments, annotations,
	docstrings, and function/module size and cohesion. Correct violations within
	the change's scope and justify retained size exceptions. Linting and
	formatting alone do not replace this review. Repeat the affected review
	after subsequent edits, including hook-generated edits.
3. Run `uv run pre-commit run --all-files` after the last edit. If a hook changes
	a file, inspect it and rerun the entire command.
4. Review every affected public Python API against
	[docstring conventions](docstrings.md). Update parameters, units, dimensions,
	behavior, side effects, returns, errors, and examples to match the final
	implementation.
5. Update `docs/architecture.md`, `docs/naming-conventions.md`, this guide,
	`docs/source/`, examples, ADRs, and any other FOXES information affected by the
	change. Do not knowingly leave stale prose, diagrams, commands, or contracts.
6. Read `project.version` from `pyproject.toml`. Confirm the last version section
	in `CHANGELOG.md` is exactly `## v<version>` and add a style-consistent entry
	for the change to that section.

Run notebook tests when notebooks change. A Sphinx build is not part of default
closure; use it as an explicit targeted check when requested or when rendered
Sphinx/AutoAPI output itself is under investigation. A documentation-only change
does not run the full runtime test suite, but it still runs its applicable
documentation checks and all other closure gates.

## Completion Report

When reporting an implementation, state:

1. **Summary**: what changed and why.
2. **Code**: implementation details, including any exceeded size guideline and
	its justification.
3. **Tests**: coverage and results, or why tests were not needed.
4. **Docs**: documentation changes, or `N/A`.
5. **Self-review**: explicit coding-style review result, rule compliance,
	declared deviations and any named exception recorded in
	`docs/data-classification-exceptions.md`.

## Test Structure

Repository-file inputs to pytest tests must come only from `foxes/`,
`examples/`, `notebooks/`, or `tests/`. Tests may create and read temporary
outputs. Documentation, release metadata, CI configuration, and other repository
files are validated separately, not by runtime tests. See
[ADR-0009](adr/0009-test-file-dependency-boundary.md).

The numbered test directories encode intent:

| Area | Purpose |
|---|---|
| `tests/0_consistency/` | Engine, API, and cross-implementation consistency |
| `tests/1_verification/` | Analytical or trusted-reference verification |
| `tests/2_models/` | Model-family behavior and integration smoke coverage |
| `tests/3_examples/` | Execution of commands represented by example READMEs |
| `tests/4_utils/` | Utility contracts |

Measure test costs with `uv run pytest tests --durations=25
--junitxml=/tmp/foxes-test-timings.xml`. Include fixture setup in comparisons,
not only individual test calls. Compare unchanged cases separately from added
coverage. Run branch measurements sequentially with the same interpreter,
dependencies, backend and worker limits. When measuring another worktree, set
`PYTHONPATH` to that worktree so subprocesses cannot import the editable install
from the development checkout.

Smoke inputs should exercise integration rather than benchmark full datasets.
The NetCDF one-point-flow smoke uses 129 WRF states, retaining multiple heights,
timeline history and three uneven chunks at the shared 64-state test limit.
Keep the full scientific inputs and tolerances in consistency and verification
comparisons.

Run `uv run pytest tests/3_examples -q` for every example, once each, with
bounded local inputs and no figure display. Scripts expose `main(argv=None)`;
the runner imports them directly and calls YAML/WindIO Python APIs without
shell commands. ICON-DREAM uses synthetic ICON/EWW inputs, Slurm uses a local
engine, and WindIO uses the bundled public document with local includes inlined.
This tests WindIO translation/execution, not its optional external YAML loader.
Normal runs retain real-input and scheduler defaults.

`test_output_selection.py` checks all script parsers, one-command README
selection, deduplication, and cleanup/restoration on success and failure without
repeating the numerical examples. Collector/writer/animation numerical and
encoding contracts remain covered by their model tests. Sequential selections
support farm collectors, tables, maps and writers plus step-local animations;
other point-dependent outputs are rejected explicitly. Figure suppression
belongs to `Output` resolution, not script-side type filtering. Numerical modes
remain active; image-only companion probes declare `image_only=True`.

`tests/conftest.py` fixes default engine chunk sizes to 64 states and 500 points
for deterministic behavior across machines. Do not make a test depend on a
machine's CPU count, memory, or implicit default chunking.

Logic tests cover a successful path, a meaningful error path, and a relevant
edge case. For numerical code, assert values, dimensions, ordering, and finite
or NaN behavior as applicable. Use deterministic synthetic arrays or public
packaged fixtures. Do not use private research or customer data as a fixture.

Pure styling, static text and documentation-only restructuring do not require
new runtime test cases or the full runtime suite. Applicable documentation
checks and the remaining closure gates still apply.

The layout-population interpolation regressions in
`tests/2_models/test_point_cloud_data.py` require the optional `foxes-opt`
integration and otherwise skip. With a sibling editable optimizer environment,
run them against the current FOXES checkout without synchronizing that
developer-owned environment:

```console
uv run --no-sync --project ../foxes-opt pytest tests/2_models/test_point_cloud_data.py -k layout_optimization_population -q
```

Static output-grid shape, memory, state selection, and serial chunking are
covered by `tests/0_consistency/test_output_grids.py`.

`tests/0_consistency/algorithms/test_downwind_ambient.py` covers ambient variable
retention, defaults, explicit outputs, error handling, and unchanged wake effects
for Downwind and Iterative using only the single engine. Binned-reduction and
mean-field tests also cover internal use of retained ordinary point outputs.

`tests/0_consistency/algorithms/test_straight_wakes.py` checks envelope dependency
ordering, contiguous slice coverage, and state-chunk invariance for opposing
wind directions using Jensen and Bastankhah 2014. It compares spatial
screening against a blocked scan, including a mixed chunk where only one
state exceeds the spatial candidate budget. It checks exact cutoff inclusion,
rotor points straddling the cutoff, and legacy dense masks supplied by custom
frames.
Off-axis targets inside the axial cutoff must give the same farm and point
results across state chunk sizes and point batches.
Mixed rotor diameters verify receiver-side overlap and centre-only sampling
must not introduce cycles between otherwise disconnected turbines.

### Model Coverage

`tests/0_consistency/partial_wakes/test_partial_wakes.py` checks all built-in
partial-wake classes with different source and receiver rotor diameters.
It compares farm results against point wakes sampled on the receiving rotor,
using radial integration for Gaussian disk averages and the exact overlap
fraction for a centred top-hat wake.

`tests/2_models/turbine_models/test_sector_management.py` covers original
turbine identity, state-turbine selection, invalid rules, wrapped direction
ranges, and shutdowns with changing downwind order and state chunking in both
Downwind and Iterative. Its synthetic three-turbine runs also check that wake
deficits remain on unmanaged turbines.

`tests/2_models/turbine_models/test_power_mask.py` covers derating, boost
continuity, Betz-limit thrust saturation, invalid transition widths, NaN masks,
selection, zero-width transitions, and shutdown.

`tests/2_models/test_ref_point_fields.py` covers meso/micro reference disk
membership, per-reference heights, circular wind-vector means, scalar means,
loading bounds, invalid radii, empty neighborhoods, and the exact-point default.
The smoothing fixtures are synthetic CFD grids and run with a single engine.

Public model-family tests use parametrized class paths and
`tests/_model_smoke_helpers.py`. Extend that matrix when a new public model fits
an existing family. A focused unit test is still required for distinctive
mathematics, validation, or failure behavior; the smoke helper proves only that
the public model can participate in a realistic algorithm path.

When adding a registered model, test both the concrete class and name-based
selection where the registration is public. Assert the `FC` dimensions and `FV`
outputs declared by the base contract.

### Engines And Parallel Code

Prefer in-process API tests. Constructing
`foxes.Engine.new(engine_type="process", ...)` in a test is supported; spawning
a separate CLI or shell process is usually unnecessary and is fragile in
conda-forge feedstock CI.

Engine-facing changes should compare numerical results with a simple/single
backend and exercise more than one chunk. Cover worker failure propagation,
resource cleanup, ordering, and shared/cache state when those paths change.
Keep worker entry points importable and serializable, and keep runtime imports
outside `TYPE_CHECKING` when workers execute them.

The real MPI subprocess smoke test is an established, narrow exception,
disabled by default. It runs only when
	`FOXES_RUN_MPI_TESTS=1`, `mpi4py.futures` is importable, and `mpiexec` or
	`mpirun` is available.

Do not copy this exception into ordinary unit tests. Example tests no longer
spawn CLI/shell processes or skip under `CONDA_BUILD`.

## Running Examples

Every example directory owns exactly one `run-all` marker and one
`run-all-quick` command marker in its README. Use `run-all: skip "reason"`
instead of a normal command for an example that must run outside the aggregate
runner, such as a Slurm job. Additional tutorial commands are not aggregate
runner entries. A README can declare required local input files for normal mode
in a `run-all-requires` marker. List example-relative paths or glob patterns
using shell quoting. Each must match at least one file; the runner reports
unmatched patterns and skips that example. Quick mode ignores this marker.
Every Python script remains a monolithic tutorial, with a
callable `main(argv=None)` and normal CLI launch. This is an explicit exception
to the usual function-size guideline.

```console
uv run python examples/run_all.py --dry
uv run python examples/run_all.py --quick --nofig
uv run python examples/run_all.py --include compare_wakes --nofig
```

The runner copies each example into a temporary directory, restores the working
directory, FOXES configuration (including UTM state), backend/interactive mode,
and removes its figures and generated files even on failure. Run the runner on
the main thread; it reclaims closed figure cycles before starting the next
example. Normal aggregate runs also discard files; run an individual script to
retain its outputs.
`--quick` selects bounded local fixtures independently of `--nofig`.
`--nofig` suppresses images, including animation files and their point grids.
Explicit numerical slices, point data, NetCDF writers and input reductions
remain enabled. All Python scripts accept `-R/--results`, defaulting to
`farm_results`, and subsequent `-o/--outputs` with intention-specific defaults.
They use `ret_dict=True` to print actual result keys without dataset-specific
reports or dataframe conversions. `-r` retains its rotor meaning; reference
points use `--ref_xy`. Sequential keeps its iterator/plugin path and processes
accumulated farm data through the output-only API.
Use `--exclude` for unavailable integrations in normal mode. To resume a
manual run, pass the zero-based index printed in the run or skip message to
`-s/--step` and keep the same include/exclude filters. See
[ADR-0023](adr/0023-in-process-example-runs.md).

## Documentation

Execute the user-oriented output notebook with
`uv run pytest --nbmake notebooks/outputs.ipynb --nbmake-timeout=300 -q`.
It is a visual gallery using 288 synthetic weighted wind cases, 12 public-curve
turbines and one process engine reused throughout. Examples cover efficiency
layouts/maps, turbine REWS traces, turbine, point, native support and binned-value
wind roses, horizontal/vertical wake fields, turbine curves, rotor sampling and
two embedded GIFs. The native support rose uses a model-book preset, and a
short custom animation demonstrates `Animator` outside the algorithm.
Horizontal maps and animations use 240-by-160 grids;
vertical maps use 240-by-100 grids. Flow examples select individual cases, and
the movies select 24 independent steady states rather than a time history.
GIFs are embedded before their temporary files are removed. Keep the gallery
focused on pictures and interpretation; the
[Outputs guide](source/outputs.rst) describes result selection and model-book
choices; the [models API](source/api_models.rst) lists the output classes.
Validate actual rendered figures and GIF frame counts in an isolated copy, and
save the source notebook with all cell outputs and execution counts cleared.
Use natural terms such as results, farm results and results classes in this
user-facing tutorial, rather than collectors. Dynamic-wake and timelines
notebooks calculate keyed farm results before creating animations through
`calc_outputs`; other notebooks retain valid dataset-return workflows.

Public Python APIs follow [docstring conventions](docstrings.md). Types remain in
annotations; NumPy-style docstrings describe the scientific and runtime
contract. Sphinx uses Napoleon and AutoAPI for package references and MyST-NB
for Markdown/notebook content.
Napoleon renders attribute descriptions as fields so AutoAPI owns their API
entries. A post-processing hook separates constructor docstrings before AutoAPI
combines them with class documentation, preserving NumPy section boundaries.
AutoAPI includes public re-exports so references resolve at their documented
import paths. Intersphinx supplies links to the Python and scientific-library
APIs. Source-code links stay on the documented module instead of following
imported or inherited members into unrelated modules.

For a publishing-equivalent Sphinx build, use the same command as CI:

```console
uv sync --extra doc
uv run sphinx-build -E -b html -D nb_execution_mode=auto docs/source docs/build/html
```

Sphinx defaults to `nb_execution_mode = "auto"` for production. For local
previews and documentation-only testing, pass `-D nb_execution_mode=off`
without changing the production configuration. GitHub Pages builds also
explicitly select `auto` so notebooks with cleared outputs execute and publish
their figures, tables and animations.
Execution failures stop publishing (`nb_execution_raise_on_error = True`).
Generated outputs belong in the build directory, not in committed notebook
sources. Run notebook validation separately with `nbmake` when notebook changes
require it.

For strict reference and link checks, keeping notebook execution disabled:

```console
uv run sphinx-build -E -n -b html -D nb_execution_mode=off docs/source docs/build/html
uv run sphinx-build -b linkcheck -D nb_execution_mode=off docs/source docs/build/linkcheck
```

Notebook pages are still parsed so their references can be checked. Distinguish
broken links from external sites that refuse automated requests; report blocked
checks rather than silently ignoring them.

Open `docs/build/html/index.html` for local inspection. `docs/build/` and
generated AutoAPI pages under `docs/source/_autoapi/` are build output; do not
edit or commit them as source. Authored templates and static assets under
`docs/source/_templates/` and `docs/source/_static/` are maintained source files.

Update the relevant `docs/source/` page when public behavior, setup, an input
format, or an example changes. Keep examples executable. The root
`CHANGELOG.md` is the changelog source; `docs/source/CHANGELOG.md` is a symlink
to it.

### Changelog

Every development change adds a concise bullet to the final version section,
whose heading must match `project.version` from `pyproject.toml`. Keep the
full-changelog link correct.

- Put every entry under a topic. Write each topic as a top-level list item
  ending in a colon, with individual changes as indented bullets. Do not use
  Markdown subheadings for topics or leave changes ungrouped.
- Use the affected FOXES sub-package as the default topic. The standard
  sub-package topics are **Algorithms**, **Config**, **Core**, **Data**,
  **Engines**, **Inputs**, **Models**, and **Utils**. Also use **Examples**,
  **Tests**, **Documentation**, and **Bug fixes** for the corresponding
  entries. Add other topics when they fit better, following prior releases
  for precedent. Include only topics with entries in that version.
- Put every user-relevant correction under **Bug fixes** when writing the
  entry, not just at release review. State what was wrong and what now works.
  If the same change also adds a capability, document it separately under the
  appropriate topic. Do not present the correction as a new feature.

For example, a release affecting only some topics might use:

```markdown
- Core:
  - <Describe a change to a core module.>
- Inputs:
  - <Describe a change to an input module.>
- Models:
  - <Describe a model change.>
- Bug fixes:
  - <Describe the first bug fix.>
  - <Describe the second bug fix.>
```

## CI Parity

GitHub Actions runs the Python tests and notebooks on every supported Python
version, currently 3.10 through 3.14. GitLab CI runs pre-commit, tests, and
notebooks in its configured uv/Python image. A local change that passes only on
the newest interpreter is not sufficient.

All GitHub workflows use the published `astral-sh/setup-uv@v10.3.3` tag.
The `v10` major-version tag does not exist. Before updating action references,
verify that the exact tag or branch exists upstream and that configured inputs
remain supported; a release's major version does not guarantee a matching tag.

The normal CI commands are:

```console
uv sync --extra test
uv run pre-commit run --all-files
uv run pytest tests
uv run pytest --nbmake notebooks
```

Distribution-build jobs deliberately use the PyPA build frontend directly.
That CI implementation is an exception to the local `uv run` rule, not a model
for ordinary development commands.

## Release-Sensitive Changes

`pyproject.toml` is the package-version source and Sphinx reads it directly.
Release tags use `v<version>`; publish CI rejects a tag that does not match the
project version.

Before a release-sensitive change is complete, check:

1. Public imports and console entry points.
2. Model-book names, factory templates, YAML/WindIO contracts, and packaged data
	names.
3. The xarray result variables, dimensions, coordinates, and ordering.
4. The matching changelog section and user documentation.
5. Tests and notebooks across the supported Python floor and ceiling where the
	change is version-sensitive.

## Generated And Transient Paths

Do not edit these as implementation sources:

- `build/`, `dist/`, and `foxes.egg-info/`
- `docs/build/` and generated AutoAPI output
- Python, pytest, mypy, Ruff, notebook, and pre-commit caches
- Dask worker space, local logs, scratch files, and ordinary `results/` output

Some result-like files are intentional test/reference assets. Confirm that a
tracked test owns the file before changing it, and regenerate it only when the
task explicitly changes that expected contract.

## Change Checklists

### Model Or Algorithm

- Identify the core base class and required input/output variables.
- Preserve dimensions, state/turbine order, lifecycle, and chunk-local behavior.
- Keep model instance state read-only while running; verify the ownership of
	chunk data and run-level aggregation under threads and worker copies.
- Update exports and `ModelBook` only when the feature is public/name-selectable.
- Add focused mathematics/validation tests and realistic integration coverage.
- Update affected API docs and examples, and always add the current changelog
	entry required by the completion gate.

### Engine Or Data Container

- Test a small chunk, multiple chunks, empty/minimal axes where valid, and error
	propagation.
- Compare public results with the single/simple execution path.
- Check cleanup, serialization, imports in workers, and deterministic ordering.
- Measure representative memory and runtime; do not move a full target/state
	array into every task to simplify slicing.
- Run the broad consistency tests after focused engine tests pass.

### Input Or Output Adapter

- Validate external schema, names, dimensions, and values at the boundary.
- Keep optional imports isolated to the adapter.
- Test a valid sample, malformed input, and a relevant edge case in-process.
- Document the format and provide a runnable public example when appropriate.
- For plots or other visual output, follow the
	[project visualization conventions](../.github/instructions/visualization.instructions.md).
	FOXES uses free design; external publication requires a separate design and
	accessibility review.
