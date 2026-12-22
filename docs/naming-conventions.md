# FOXES Naming And Typing Conventions

## Purpose

This document defines stable FOXES vocabulary and naming rules for Python code,
scientific data, model registries, tests, documentation, and public contracts.
Use the same term at every layer unless an external format requires a mapping.
See [architecture](architecture.md) for ownership and runtime contracts and
[development](development.md) for contributor commands.

Record a broadly consequential change to these rules in an
[ADR](adr/README.md). Do not rename an established public identifier solely to
make it match a newer style preference; model names, variable names, dimensions,
configuration keys, and xarray fields are compatibility-sensitive.

## General Rules

- Prefer a precise domain term over a generic noun such as `item`, `manager`,
	`handler`, or `data_object`.
- Use singular names for one object and plural names for collections. Preserve
	established collective types such as `States` and `PartialWakesModel`.
- Keep the same noun in code, docstrings, tests, YAML, and user documentation.
- Use an established FOXES abbreviation only when it appears below or in the
	public constants. Do not create near-synonyms for shortness.
- Name booleans as predicates or flags (`initialized`, `running`, `accept_nan`),
	counts with `n_`, indices with `_i` or `_index`, and starting offsets with
	`_i0` where that established convention applies.
- Include physical units in docstrings and metadata, not in a public variable
	name, unless the existing external contract already includes the unit.
- Preserve external names at I/O boundaries and translate them once into FOXES
	vocabulary.

## Domain Vocabulary

| Preferred term | Meaning | Avoid or distinguish from |
|---|---|---|
| FOXES | Farm Optimization and eXtended yield Evaluation Software | `Foxes` when naming the project |
| state | One ambient-condition sample; it may, but need not, represent a time | `timestep` unless time semantics are required |
| states | The `States` provider for one or more ambient conditions | A raw xarray dataset or generic `data` |
| wind farm / `farm` | The `WindFarm` and its ordered turbines | Site, layout, or results when those are meant specifically |
| turbine | A positioned `Turbine` in a wind farm | Turbine type or turbine model |
| turbine type | A model that supplies physical turbine characteristics such as power and thrust curves | Turbine instance or controller |
| turbine model | A model applied in the turbine model chain | Turbine type |
| model | A `foxes.core.Model` or derived calculation component | Algorithm or engine |
| model book / `mbook` | The `ModelBook` registry of named model instances and factories | A module import or arbitrary dictionary |
| model-book name | A key used to select a registered model | Python class name |
| factory name | A parameterized model-book name parsed by an `FDict` factory | Constructor call or class name |
| algorithm / `algo` | The object that assembles and orchestrates a complete farm or point calculation | Numerical model or execution backend |
| engine | The backend that chunks, dispatches, and collects calculations | Algorithm or worker process |
| farm results | The xarray dataset returned by `calc_farm()` | `FData`, which is an internal chunk container |
| point results | The xarray dataset returned by `calc_points()` | `TData`, which is an internal target container |
| ambient | The unwaked/reference value, represented by established `FV.AMB_*` variables | Inflow when a specific input source is meant |
| reference disk | Closed horizontal neighborhood of a meso/micro reference point, controlled by `ref_point_radius` in metres for loading-time micro calibration averages | Turbine-target smoothing or a three-dimensional neighborhood |
| wake model | A model for wake deficits or related wake effects | Wake frame, wake deflection, or superposition |
| wake frame | The coordinate/order representation used to locate wakes | Wake model |
| wake superposition | The rule that combines multiple wake contributions | Partial-wake model |
| partial wakes | Rotor/target overlap integration for a wake model | Wake superposition |
| target | One requested evaluation location group | Turbine or target point |
| target point | One quadrature/evaluation point belonging to a target | Arbitrary public point result |
| chunk | The subset of states and/or points handled by one engine task | Full calculation or physical spatial region |

## Python Symbols And Files

- Modules, functions, methods, parameters, and local variables use
	`snake_case`; classes use `PascalCase`; module constants use `UPPER_CASE`.
- Name a workflow's sole algorithm instance `algo`. When algorithms have
	distinct roles, prefix each name with `algo_`, as in `algo_outputs`.
- Existing scientific/public spellings such as `MData`, `FData`, `TData`,
	`ModelBook`, `WindFarm`, `PCtFile`, and the `FV` values remain canonical.
- Prefix non-public implementation details with one underscore. Do not export a
	private helper through a package `__init__.py`.
- Public re-exports use the explicit form `from .module import Name as Name`, as
	established throughout `foxes`. Keep the package root intentionally small.
- Package and source directories use lowercase names. Example directories use
	descriptive `snake_case`. Tests use `test_<subject>.py` and
	`test_<behavior>()` or an equally explicit behavior name.
- Put code in the module that owns the concept described in
	[architecture](architecture.md#module-boundaries). Do not name a miscellaneous
	module `helpers.py` when an existing focused module owns the behavior.
- Use `from __future__ import annotations` consistently with the surrounding
	module. Production annotations must remain valid for Python 3.10.
- Apply the [code-quality rules](development.md#code-quality) for logical-block
	comments, blank lines and natural readability, and the
	[docstring standard](docstrings.md) for polished public documentation.

### Output Names And Result Keys

`Output` is the core chunk-local output contract; `OutputList` is an ordered
chain, not a list of physical variables. Adopted concrete classes belong in
`foxes.models.outputs`. `ModelBook.outputs` maps output model-book names and
factories to these instances.

Newly adopted consumers use the snake-case names `farm_layout`,
`rose_plot`, `states_rose_plot`, `wind_rose_bin_plot`,
`slice_data`, `slices_data` and `flow_plot`. Slice-family factories append
`_<plane>_<reduction>`, where plane is `xy`, `xz` or `yz` and reduction is
`states` or `mean`. Names are selectors, not physical variable lists; constructor
configuration remains on the selected output model.

`support_rose_plot` selects `SupportWindRosePlotOutput` for native histogram
frequencies at all regular-grid or scattered binned-state support points.
Binned-field results keep the original scientific field name. If it is also
a binning field, prefix only that bin dimension, coordinate and bounds
attribute with `bin_`, for example `bin_AMB_REWS` and `bin_AMB_REWS_bounds`.

The final adoption adds `state_turbine_map`, `state_turbine_table`,
`point_calculator`, `rotor_point_plot` and `turbine_type_curves`.
These names follow the same constructor-defined lifecycle. YAML `plt` is an
exception handled directly by the reader, not a model-book output.
Arbitrary-point results include metre coordinates
`x`, `y`, `z`; mean fields have `(FC.POINT,)` dimensions.

For plotting outputs, `show` controls blocking display, `plot` selects figures
instead of numerical results, and `nofig=True` disables image-producing modes
before initialization and point-grid requests. Numerical modes remain active;
`image_only=True` marks numerical companion probes used only by downstream plots.
Constructor `show` defaults are false; model-book plotting presets/factories
enable it. These flags do not rename result keys or alter retained payloads;
disabled image outputs add no result.
The calculation option `ret_dict=True` retains public result keys even for a
single selected model with one result; it does not rename keys or change payloads.
Each output names its own initial-result entries with `output.var(...)`, such as
`output.var("plot_pars")`, and explicitly manages the corresponding stash fields.
There is no shared attribute registry or ownership bundle. Finalization consumes
these private keys rather than exposing them as public results.

`FC.FARM_RESULTS` names the unaggregated in-memory farm dataset and the shared
intermediate payload key used by farm collectors and writers. Farm and point
interval writers use `output.var("file_intervals")` for unfinished files,
separate from shared result keys. A writer's file
`index` is distinct from the engine's `chunki_states`: count/period intervals
can span chunks or split a single chunk.

`FC.POINT_RESULTS` names point-output buffers and the unified internal target
dataset. Public point results rename `FC.TARGET` to `FC.POINT`. The model-book
`"default"` farm-field selection, used by `"farm_results"` and
`"farm_results_default"`, selects turbine position, diameter, wind/yaw direction,
ambient density, thrust coefficient, ambient/waked rotor-equivalent wind speed,
turbulence intensity and power, and state weights. It is not an implicit list of
every wake input; request `"farm_results_all"` explicitly when all farm variables
are required. Point calculations requested through
`calc_outputs` merge this baseline with explicit output farm-field requirements;
an unrestricted requirement retains all fields. Model-specific extra inputs
belong in the output's farm-field requirements.

Count/chunk filenames use six-digit zero-padded indices. Calendar files use
`YYYY-MM-DD`, `YYYY-Www`, `YYYY-MM` or `YYYY` suffixes. Weekly `YYYY` is the ISO
week year (`iso_year`), not necessarily the sample's calendar `year`. See
Point chunk filenames include both state and target chunk indices:
`<base_name>_<state chunk:06d>_<target chunk:06d>.nc`. The indices come from
engine-supplied `MData`; point writers do not define calculation chunks.

Collector-only modules are `farm_results` and `point_results`; the matching
`farm_results_writers` and `point_results_writers` modules own every single-file, count,
chunk and calendar writer. No singular writer module or generic `ResultsWriter`
remains. Unaggregated point files retain internal `state`, `target` and
`target_point` dimensions and every target point, unlike the algorithm's public
`(state, point)` conversion.

`aggregate_turbines` selects `None`, `wind_farm`, `cluster` or `all`;
`aggregate_points` selects `None` or `all`. Independent `aggregate_states`
removes the state dimension after per-turbine/point weight normalization.
Grouping replaces `turbine` with `farm`/`cluster` or removes the spatial axis
for `all`. Missing memberships use the reserved `<unassigned>` group label.
Farm collector keys are `FC.FARM_RESULTS`, `FC.FARMS_RESULTS`,
`FC.CLUSTER_RESULTS` and `FC.TOTAL_FARM_RESULTS`, respectively; state reduction
uses `FC.MEAN_FARM_RESULTS`, `FC.MEAN_FARMS_RESULTS`,
`FC.MEAN_CLUSTER_RESULTS` and `FC.MEAN_TOTAL_FARM_RESULTS`. Point collectors use
`FC.POINT_RESULTS` or `FC.TOTAL_POINT_RESULTS` for retained or aggregated points,
and `FC.MEAN_POINT_RESULTS` or `FC.MEAN_TOTAL_POINT_RESULTS` with state reduction.
These keys are fixed. Farm and point totals have distinct keys and can be
combined. Collectors with the same key share intermediate fields and require
distinct final keys through `result_name_map` when combined.
These keys are distinct from `*_results_all`, which
selects available fields without grouping.
Writers inherit the domain-specific options. See
[ADR-0027](adr/0027-domain-result-aggregation.md).
`FarmResultsWriter(file_name=...)` and `PointResultsWriter(file_name=...)` write
one dataset with exactly the configured filename and no interval suffix. They
expose no dataset result of their own. Both reuse their base collector's shared
aggregation-specific payload.
`PointResultsWriter` retains every target-point position for unaggregated point
results. Both are selected by constructor or by the model-book `_write` suffix,
which writes `<stem>.nc`.

Model-book families imply named turbine grouping: `farms_results` selects
`aggregate_turbines="wind_farm"` and `cluster_results` selects
`aggregate_turbines="cluster"`. `total_results` selects `aggregate_turbines="all"`
and combines every turbine; `farm_results` retains individual turbines. Public
dataset keys are determined by aggregation rather than field/filter presets.

Every collector and count/chunk/calendar writer supports the ordered components
`<family>[_amb|_waked][_<variables>][_aggregate_all][_mean]`, followed for writers
by `_write_n<count>`, `_write_chunks` or `_write_<period>`. Farm and point
families also support `_write` for single-file writers. Families are
`farm_results`, `farms_results`, `cluster_results`, `total_results` and
`point_results`; `_aggregate_all` applies only to `point_results`. Named fields
include domain `default`/`all` sets and farm sets such as `analysis`. For example,
`cluster_results_amb_analysis_mean_write_month` writes monthly cluster summaries.
Writer stems follow the selected family/filter/fields/reduction. See
[ADR-0029](adr/0029-grouped-output-preset-families.md).
The all-turbine family is defined in
[ADR-0031](adr/0031-total-output-preset-family.md).

Aggregated dataset attributes use `n_states`, `n_turbines` and `n_points` for
the number of selected input entities before their respective axes were
eliminated. These are scalar counts, not counts per variable/group or weight
arrays. Retained axes do not gain aggregation-count attributes; existing
count/calendar file metadata is unchanged. See
[ADR-0028](adr/0028-aggregation-presets-and-provenance.md).

The independent point variable-set dictionary defines `default` (WS, WD, TI,
RHO, ambient counterparts and weights) and `all` (every available point field).
`point_results` and `point_results_default` select the former;
`point_results_all` selects the latter. Ambient/waked selectors follow farm
syntax: `point_results_amb`, `point_results_amb_<variables>` and
`point_results_waked_<variables>`. Writer names are
`point_results_write_n<n_states_per_file>`, `point_results_write_chunks` and
`point_results_write_<period>` for day/week/month/year. Buffered writers use
the aggregation-specific point result key, with private write options. See
[ADR-0010](adr/0010-chunk-based-farm-outputs.md).

`SliceData`, `SlicesData`, `FlowPlots2D` and `FlowAnimation` inherit shared
point-result buffers. Farm runs receive grid coordinates under `FC.POINTS`;
ordering/overlay metadata uses `var("slice_metadata")`, and partial state
selections use `var("slice_selection")` loaded masks.
`FlowAnimation` derives from `SliceData`, not the reverse; static slice and
flow-plot data have no animation configuration or animation-labelled keys.
Mean slices use shared sufficient statistics unless selections require retained
histories. Point calculators with turbine weights namespace those statistics
by their farm weight source. Farm sufficient-statistic payloads use `value`,
`count` and, for population deviations, centred `m2` arrays. Rose `sum` and
`weight` arrays are direction-by-speed bin accumulators, not scientific samples.
These private payload shapes do not change data-container dimensions or the
public xarray schemas.
Animation filenames are
`<base_name stem>_<variable>.gif` or `.mp4`, without per-chunk indices. `chunk`
selects engine indices; `states_isel` selects input-state positions, retaining
input order rather than repeating positions in every chunk. All-state selection
is `None`; partial selection is a boolean `(FC.STATE,)` loaded variable named by
`var("slice_selection")`, not an instance-held array. For point calculations,
`outputs` selects models by name, instance or list, as for farm/output-only runs;
`PointResultsOutput.variables` selects returned physical fields.
The model-book output names are `"create_gif"` and `"create_mp4"`, using
`ani.gif` and `ani.mp4` as base filenames. The `"chunk_gif_<chunk>"` and
`"chunk_mp4_<chunk>"` factories select one state chunk. Construction is
configuration only; validation and preparation are deferred to initialization.

`FlowTurbineAnimation` adds a synchronized farm-data panel to
`FlowAnimation`. Its `turbines` are original farm indices;
`turbine_variable` names a `(FC.STATE, FC.TURBINE)` farm field, independently
of the animated point `variables`. It retains the inherited per-variable
filenames. `ref_xy` and `layout_pars` configure optional flow-axis annotations.
Its model-book names are `"create_turbine_gif"` and `"create_turbine_mp4"`,
using `ani.gif` and `ani.mp4` as base filenames, like the flow-only outputs.
`layout_pars` is shared by both animation classes; `ref_xy` belongs to the
turbine-panel subclass.

`foxes.models.outputs` exports `Animator` for animation composition.
`foxes.models.seq_plugins` exports `SeqWakeDebugPlugin`,
`SeqAnimationOutputPlugin` and `SeqFlowAnimationPlugin` as iterator helpers,
not standalone chunk outputs. Their old `foxes.output` paths are removed.

`SeqAnimationOutputPlugin.outputs` selects flow-animation models or model-book
names. It is distinct from `Sequential.outputs`, which selects physical fields.
Within this adapter, chunk indices identify iterator steps rather than engine
state batches; target chunk indices are zero.

## Common Type Annotations

Infer types from the owning base class and call site rather than from a name
alone, but use these established meanings unless the local contract says
otherwise.

| Name | Usual type | Notes |
|---|---|---|
| `model` | `foxes.core.Model` or a derived class | In engine calculation paths this is usually `DataCalcModel` |
| `algo` | `foxes.core.Algorithm` | Use a concrete algorithm type only when its extra API is required |
| `farm` | `foxes.core.WindFarm` | Not an xarray dataset |
| `states` | `foxes.core.States` | May be a concrete input implementation |
| `mdata` | `foxes.core.MData` | Internal model/chunk data container |
| `fdata` | `foxes.core.FData` | Internal farm data container |
| `tdata` | `foxes.core.TData` | Internal target data container |
| `mbook` | `foxes.models.ModelBook` | Registry, not a plain mapping |
| `dbook` | `foxes.utils.DataBook` | Static/user data registry |
| `farm_results` | `xarray.Dataset` | Public farm-calculation result |
| `point_results` | `xarray.Dataset` | Public point-calculation result |
| `loaded_data` | `foxes.core.LoadedData` | Contains `coords`, `data_vars`, and `extra_data` |
| `ax` | `matplotlib.axes.Axes` | Add `None` only when the function creates an axes |
| `fig` | `matplotlib.figure.Figure` | Add `None` only when allowed by the contract |
| `wake_model` | `foxes.core.WakeModel` | A registered name may be `str` at a configuration boundary |
| `wake_frame` | `foxes.core.WakeFrame` | A registered name may be `str` at a configuration boundary |
| `wake_superposition` | `foxes.core.WakeSuperposition` | Keep distinct from partial wakes |
| `partial_wakes` | `foxes.core.PartialWakesModel` | Singular object despite the established plural name |
| `turbine_type` | `foxes.core.TurbineType` | A model-book name may be `str` |
| `turbine_model` | `foxes.core.TurbineModel` | A model-book name may be `str` |
| `rotor_model` | `foxes.core.RotorModel` | A model-book name may be `str` |
| `ground_model` | `foxes.core.GroundModel` | A model-book name may be `str` |
| `wake_deflection` | `foxes.core.WakeDeflection` | A model-book name may be `str` |
| `farm_controller` | `foxes.core.FarmController` | A model-book name may be `str` |
| `profile` | `foxes.core.VerticalProfile` | Use the concrete profile subclass when needed |
| `boundary` | `foxes.utils.geom2d.AreaGeometry` | Often optional; follow the signature |

A configuration parameter may intentionally receive a model-book name instead
of an instance. Annotate the actual boundary, including concrete mappings or
sequences of names when supported. Do not broaden an instance-only API to `str`
because another constructor resolves names.

Before using `Any` or `object`, search `foxes.core`, the nearest abstract base
class, and call sites. Prefer concrete built-in generics such as
`dict[str, np.ndarray[Any, Any]]`. Add a type alias only when it clarifies a
repeated, non-trivial contract; use the existing `LoadedData` alias rather than
redeclaring its structure. Imports needed by runtime worker code must not be
hidden behind `TYPE_CHECKING`.

## Dimensions And Structural Constants

Import `foxes.constants as FC`. Constants are part of the data contract, not
mere spelling conveniences.

| Constant | Value/concept | Use |
|---|---|---|
| `FC.STATE` | `state` | Ambient-condition axis |
| `FC.TURBINE` | `turbine` | Wind-farm turbine axis |
| `FC.TARGET_TURBINE` | `target_turbine` | Receiving turbine axis after the source turbine axis in farm pair data |
| `FC.TARGET` | `target` | Target axis |
| `FC.TPOINT` | `target_point` | Points within each target |
| `FC.POINT` | `point` | Public point-result axis |
| `FC.POINTS` | `points` | Run-owned calculation locations supplied to farm-output chunks |
| `FC.XY` | `xy` | Two-component horizontal coordinate axis |
| `FC.XYH` | `xyh` | Three-component x/y/height coordinate axis |
| `FC.TARGETS` | `targets` | Target-coordinate data key |
| `FC.TWEIGHTS` | `tpoint_weights` | Target-point weight key |
| `FC.STATE_TURBINE` | `state-turbine` | Composite dimension identifier |
| `FC.STATE_TARGET_TPOINT` | `state-target-tpoint` | Composite target-data identifier |

Farm variables ordinarily lead with `(FC.STATE, FC.TURBINE)`. Target variables
ordinarily lead with `(FC.STATE, FC.TARGET, FC.TPOINT)`, and `FC.TARGETS` adds
`FC.XYH`. Dimensioned data containers expose arrays at their full declared
shape. Singleton input axes are represented by read-only broadcast views when
their dimensions are larger than one; static `FC.TARGETS` therefore have a
full logical state axis without materializing repeated coordinates.
State-dependent target coordinates retain distinct values along that axis.
Point calculations use these target dimensions internally;
`calc_points()` selects the single target point and exposes `FC.TARGET` as
`FC.POINT` in the returned xarray dataset. Keep dimensions as tuples of
constants. Do not substitute array shape comments for dimension metadata.

Output grid coordinates (`g_pts` in grid-data tuples) are static arrays with
shape `(n_points, 3)`, not state-by-point arrays. Grid bounds may depend on the
selected farm states, but the resulting plane is shared by those states. See
[ADR-0005](adr/0005-static-output-grid-coordinates.md).

Adopted slice outputs use `plane` for the constructor choice `"xy"`, `"xz"` or
`"yz"` and `reduction` for `"states"` or `"mean"`. `grid_pars` defines the
requested coordinates, while `get_calc_points(algo)` generates the grid only
when the algorithm requests it. `result_name` names a composed
output's returned value; private metadata keys use `Model.var()`.
Slices share `FC.POINT_RESULTS` or `FC.MEAN_POINT_RESULTS` with point collectors,
writers and other point consumers. These are intermediate aggregation keys;
final output keys remain independent.
The algorithm selector remains `outputs`, accepting names, instances and lists.
Public point results retain `FV.X`, `FV.Y` and `FV.H` coordinate fields for
precomputed reuse. NumPy slices use `(a, b, variable)` or
`(state, a, b, variable)`; xarray fields use `(b, a)` or `(state, b, a)`,
where `a` and `b` are the two axes named by `plane`.

Use established count and chunk names: `n_states`, `n_turbines`, `n_targets`,
`n_tpoints`, `chunk_size_states`, `chunk_size_points`, `chunki_states`,
`chunki_points`, `n_chunks_states`, `n_chunks_points`, and `states_i0`. Use
`sel` for label/value selections and `isel` for positional selections where the
API follows xarray terminology.

For reference-calibrated sector fields, `wd_bin_map` maps sorted local
wind-direction bin positions to original field-state positions. Keep bin
positions distinct from field-state indices; MEMI mappings are reference-point
dependent.

## Physical Variables

Import `foxes.variables as FV`. Use constants such as `FV.WS`, `FV.WD`,
`FV.TI`, `FV.RHO`, `FV.P`, and `FV.CT` instead of string literals. Use the
corresponding `FV.AMB_*` constant for unwaked values. Preserve canonical case,
including intentionally unusual existing names such as `FV.p` and `FV.AMB_p`.

Wake growth uses `FV.K = FV.K_0 + FV.K_1 * TI`, where `FV.K_0 = "k0"`
is the dimensionless intercept and `FV.K_1 = "k1"` the dimensionless multiplier.
Python configuration uses `k_0`/`k_1`; model-book names use `k0_<value>` and
`k1_<value>`, or `ambk0_<value>` and `ambk1_<value>` for ambient TI.
Keep the underscore before the value to distinguish coefficients from the
unchanged constant `k<value>` syntax. WindIO retains `k_a`/`k_b` at its
boundary, translated to multiplier/intercept respectively. See
[ADR-0042](adr/0042-wake-growth-coefficients.md).

Ambient and ordinary fields are selected through output `variables`,
`ambient_vars` and `waked_vars` options. When selected together during an
ambient-only calculation, ordinary and `FV.AMB_*` counterparts both represent
unwaked values; their names do not imply wake effects were run.

`PowerMask.P_lim` is the boost-transition width in the same power units as
`FV.P` and `FV.MAX_P`, not an absolute power cap. `SectorManagement` turbine
indices refer to original farm order; `FV.ORDER` maps calculation columns to
those original indices while scientific fields are in downwind order.
Output preparation restores physical fields through the inverse permutation
but retains `FV.ORDER` itself as downwind-sequence metadata. Do not interpret
it as the column identity of already farm-ordered public physical fields.

- Coordinates: `FV.X`, `FV.Y`, `FV.H`, `FV.D`, and `FV.TXYH`.
- Wind: `FV.WS`, `FV.WD`, `FV.UV`, `FV.U`, and `FV.V`.
- Turbulence and atmosphere: `FV.TI`, `FV.TKE`, `FV.RHO`, `FV.T`, and `FV.p`.
- Turbine operation: `FV.OPERATING`, `FV.YAW`, `FV.YAWM`, `FV.P`, `FV.CT`,
	`FV.CAP`, and `FV.MAX_P`.
- Derived evaluation: `FV.YLD`, `FV.P75`, `FV.P90`, `FV.EFF`, `FV.CAPF`,
	and the rotor effective wind-speed variables.

`FV.P75` and `FV.P90` name annual exceedance yields in GWh/a, not power
percentiles. Their ambient counterparts are `FV.AMB_P75` and `FV.AMB_P90`;
all four participate in ambient mappings, extensive-variable sets and yield
rounding. In `TurbineEvaluation`, `FV.YLD` and these probability yields are
annualized per-state values, not weighted contributions. `power_uncert` is
relative uncertainty (`0.1` means 10 percent), not a percent-valued input.
`FV.CAP` remains nominal power in the turbine type's power unit.
Scientific model containers retain native turbine units. Output datasets instead
convert `FV.P`, `FV.AMB_P`, `FV.CAP` and `FV.MAX_P` to the smallest power unit
among the farm's turbine types before aggregation, without introducing unit-based
groups. The common unit is recorded in each field's `attrs["units"]` and dataset
attribute `power_unit`. A uniform farm keeps its type's `P_unit`.

Known output variables and coordinates use xarray `units` attributes: `m`,
`m/s`, `deg`, `kg/m3`, `m2/s2`, `K`, `Pa`, `GWh/a` and `1` for dimensionless
quantities. Rose frequencies use `%`; rotor-frame coordinates and quadrature
weights use `1`. Renaming preserves unit metadata. Unknown custom fields are
not assigned speculative units. See
[ADR-0032](adr/0032-output-dataset-units.md).

Select derived farm fields through output variables, for example
`FarmResultsOutput(variables=[FV.CAPF, FV.EFF, FV.YLD])` or the
`farm_results_analysis` model-book collector. `PrepareForOutput` applies
`TurbineEvaluation` automatically for missing selected metrics; no manual
turbine-model registration is needed. An unrestricted selection collects only
available fields. Collectors/writers perform physical aggregation through
`aggregate_turbines`, `aggregate_points` and `aggregate_states`, not a separate
evaluation API.

Create temporary model-specific keys with `model.var(variable)` and recover the
base name with `model.unvar(name)`. Do not reproduce its prefixing logic by
concatenating `model.name` manually.

## Data Container Names

Use `mdata`, `fdata`, and `tdata` only for their corresponding core containers.
Use `farm_results` and `point_results` for public xarray results. A plain NumPy
array should be named for its physical quantity or role, not `data` when a more
specific name is available.

For `LoadedData`:

- `coords` contains coordinates or dimensioned coordinate tuples.
- `data_vars` contains `name -> (dimension_tuple, ndarray)` entries.
- `extra_data` contains non-array or specially managed additional data.

Do not call all three channels `data`, and do not put a dimensioned model array
in `extra_data` merely to avoid declaring its dimensions.

## Models, Registries, And Factories

- Concrete model classes use descriptive `PascalCase` names. Their default
	`Model.name` starts from the class name but can be replaced by a model-book key.
- Model-book collection names are plural `snake_case`, for example
	`rotor_models`, `wake_models`, `wake_frames`, and `ground_models`.
- Registered keys are public identifiers. Follow the established family style;
	do not normalize existing mixed-case turbine names or underscored model names.
- Factory templates use angle-bracket placeholders, for example
	`grid_n<n>_m<m>`. For rotor-plane grids, `n` counts horizontal cells and `m`
	counts vertical cells before clipping. Placeholder names match converted
	constructor concepts and include validation.
- Coefficient tokens accept standard floating-point notation and compact
	leading-zero notation: `0.04` and `004` both represent `0.04`. Use the shared
	factory coefficient parser for wake growth, `kTI` and deflection coefficients.
- `new()` means family-specific subclass lookup by class name. Do not document or
	call a general `Model.new()` because none exists.
- A variable ending in `_model` is an instance unless its annotation explicitly
	allows a registered name. Use `_models` for a sequence/mapping of selections.

Before adding or renaming a registered key, check `ModelBook`, examples, YAML
files, docs, and tests. Preserve factory caching and ensure errors list useful
available alternatives.

## Public APIs, Configuration, And CLI

- Constructor and YAML keys use the owning Python parameter name unless an
	external schema requires an adapter.
- `crop_to_farm` names automatic farm-derived horizontal and rotor-height
	selections on dataset-backed states. Disabling it preserves explicit data
	selections and interpolation policy; it does not mean extrapolation.
- Configuration values belong to `foxes.config`; environment variables use an
	uppercase `FOXES_` prefix when a process-wide override is genuinely needed.
- Console-script names declared in `pyproject.toml` are public. Keep reusable
	logic importable below the argument parser.
- Monolithic example scripts reserve `-R/--results` for calculation result
	selectors and `-o/--outputs` for subsequent output models. `-r` selects rotor
	models, `--ref_xy` selects the reference point, and `-v` selects verbosity.
	`-nf/--nofig` omits images and image-only point evaluation, not numerical
	writers or input reductions.
- Filesystem parameters end in `_file`, `_path`, or `_dir` according to what the
	caller may supply; do not use those suffixes interchangeably.
- Error messages name the relevant model or container and the expected versus
	actual variable, dimensions, shape, key, or backend.
- State support-point diagnostics use `grid_point_plot`, `wrf_point_plot`, or
	`support_point_plot` for the output path. Their `_pars` suffix names support
	marker options; `_farm_pars` names the separate shared farm-layout renderer's
	overlay options. Use the same grid-point names for regular, scattered,
	Weibull, binned, and turbine-backed states.
- Temporary loading-farm reference turbines use the names `reference point`
	and `reference point <n>` so layout plots can distinguish them from farm
	turbines and provide a reference-point legend entry.
- The `grid_point_plot_stride` and `support_point_plot_stride` options name
	positive per-axis sampling steps for diagnostic rendering only. They do not
	select or reduce scientific input data or reference points.

## Documentation Names

Use [docstring conventions](docstrings.md) for required coverage, NumPy-style
structure, scientific contracts, examples, and review. This document remains
authoritative for the names used inside those docstrings.

- Section entries use the exact signature parameter or semantic return name.
- Use established `FC` dimensions, `FV` variables, model-book keys, and domain
	terms rather than prose-only synonyms.
- Link to the owning public API rather than inventing a friendlier name that
	users cannot search for.

## Test Names

The top-level numbered test areas retain their established meanings:

- `0_consistency`: cross-implementation and engine consistency
- `1_verification`: comparison with analytical or reference expectations
- `2_models`: model-family and model-integration behavior
- `3_examples`: executable example coverage
- `4_utils`: utility contracts

Name focused tests after observable behavior. Use parametrization identifiers
that expose the model, engine, or case being tested. Reuse
`tests/_model_smoke_helpers.py` for the model-family integration matrix instead
of creating parallel smoke-test terminology.

## ADR Naming

- File format: `NNNN-short-kebab-case-title.md`
- Start at `0001` and increment monotonically.
- Keep an ADR title stable after merge unless a later ADR supersedes the
	decision.
