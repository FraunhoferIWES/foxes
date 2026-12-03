.. _outputs:

Outputs
=======

Use ``outputs`` to choose what a FOXES calculation returns, writes or plots:

* :ref:`Farm results <farm-result-outputs>`: Data for each state and turbine,
  optionally combined over turbines or states.
* :ref:`Point results <point-result-outputs>`: Flow quantities at evaluation
  points.
* :ref:`Files and figures <output-files-and-figures>`: Result files, tables,
  wind farm layouts, wind roses, flow slices and animations.

All concrete output models are implemented in the
:doc:`foxes.models.outputs <_autoapi/foxes/models/outputs/index>` sub-package.
For runnable examples of layouts, heat maps, wind roses, rotor and turbine
plots, flow slices, and movies, see the :doc:`output gallery <notebooks/outputs>`.

.. _output-selection:

Calculation functions
---------------------

Choose the calculation function based on the inputs you already have:

.. list-table::
    :header-rows: 1
    :widths: 20 40 40

    * - Entry point
      - Inputs and work
      - Output behavior
    * - ``calc_farm``
      - Calculate turbine/farm physics from the configured states and turbines.
      - Produce farm results and, optionally, evaluate points requested by
        an output.
    * - ``calc_points``
      - Calculate at caller-supplied ``points`` using provided ``farm_results``,
        or reuse optionally supplied ``point_results``.
      - Use the supplied locations or results instead of any configured grid.
    * - ``calc_outputs``
      - Reuse supplied results and calculate missing farm/point inputs when needed.
      - Use the supplied point results or the locations requested by an output.

Pass a name from :class:`ModelBook.outputs <foxes.models.model_book.ModelBook>`,
a configured output instance, or a list of names and instances. For example,
the default farm output returns an ``xarray.Dataset``:

    .. code-block:: python

        farm_results = algo.calc_farm(outputs="farm_results")

To choose individual variables, pass a configured output object. For example,
power with and without wake effects can be selected as

    .. code-block:: python

        import foxes.variables as FV
        from foxes.models.outputs import FarmResultsOutput

        power_results = algo.calc_farm(
            outputs=FarmResultsOutput(variables=[FV.P, FV.AMB_P]),
        )

``outputs`` selects models, not physical variable names. If you select one
output and it returns one result, you get that result directly. Otherwise,
you get a dictionary keyed by result name. Set ``ret_dict=True`` to always
get a dictionary. If you select only result writers, the dictionary is empty;
the results are in the files. Pass ``None`` or an empty list to collect no
outputs.

To keep only ambient values for fields such as power or wind speed, set
``ambient_vars=True, waked_vars=False`` on ``FarmResultsOutput`` or
``PointResultsOutput``. You can also name individual fields in ``variables``,
for example ``PointResultsOutput(variables=[FV.AMB_WS])``. These choices
filter the results; they do not turn off wake calculations. Use ``ambient=True``
on the calculation call to skip wake effects.

For large flow grids, use ``calc_outputs`` with existing farm results or
``calc_points`` with explicit locations. Both can split the work over states
and points. To reduce the result size, select fewer fields, use a coarser
grid, or request a state mean. See :ref:`writing-results` for file options
that avoid keeping the entire result in memory.
See the :ref:`calculation lifecycle <calculation-lifecycle>` for how these
calls fit together.

Output classes
--------------

Output classes are useful when you need constructor options that are not
available through a preset. Configure an instance, then pass it to
``calc_farm``, ``calc_points`` or ``calc_outputs``.

.. _farm-result-outputs:

Farm results
^^^^^^^^^^^^

Use :class:`FarmResultsOutput
<foxes.models.outputs.farm_results.FarmResultsOutput>` to collect selected
fields as an ``xarray.Dataset``. Without aggregation, physical fields have
dimensions ``(state, turbine)`` and retain the original turbine order. Known
variables include their units.

To write the selected results into one NetCDF file instead, use
``FarmResultsWriter``. It supports the same turbine and weighted state
aggregations:

    .. code-block:: python

        from foxes.models.outputs import FarmResultsWriter

        algo.calc_farm(
            outputs=FarmResultsWriter(
                file_name="mean_clusters.nc",
                variables=[FV.CAP, FV.YLD, FV.EFF, FV.CAPF, FV.AMB_CAPF],
                aggregate_turbines="cluster",
                aggregate_states=True,
                write_nc_pars={"pack": True},
            ),
        )

The writer creates ``mean_clusters.nc`` and returns no dataset. Select a
collector alongside it if you also need an in-memory result. For a ready-made
power output, ``farm_results_P_write`` writes ``farm_results_P.nc``.

.. _point-result-outputs:

Point results
^^^^^^^^^^^^^

Use :class:`PointResultsOutput
<foxes.models.outputs.point_results.PointResultsOutput>` with ``calc_points``
to collect flow fields at supplied coordinates:

    .. code-block:: python

        import numpy as np
        import foxes.variables as FV
        from foxes.models.outputs import PointResultsOutput

        points = np.array([[400.0, 0.0, 90.0], [600.0, 0.0, 90.0]])
        point_results = algo.calc_points(
            farm_results,
            points,
            outputs=PointResultsOutput(variables=[FV.WS]),
        )

Unaggregated point collectors return ``(state, point)`` fields in supplied
order, regardless of the calculation function or result name. They retain
the first position within each target. Static coordinates keep their
``(state, point)`` dimensions as read-only views; copy them before modifying
them in place. Point writers return no dataset and use
``(state, target, target_point)`` in unaggregated NetCDF files to retain every
position within a target. At ordinary evaluation points there is exactly
one ``target_point``. Both collectors and writers
support point aggregation and weighted state means. With ``variables=None``,
``ambient_vars`` and ``waked_vars`` still filter the final fields, even when
other outputs share the same points or a reduction needs an excluded field.

Reusing results and composing outputs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``point_results`` to reuse a point dataset without recalculating the flow.
Keep its state labels and location coordinates. The result follows the
dataset's state order unless you request a different subset or order with
``states_sel``. For example, keep wind speed in memory and write it to NetCDF
in the same call:

.. code-block:: python

    from foxes.models.outputs import PointResultsOutput, PointResultsWriter

    results = algo.calc_outputs(
        point_results=point_results,
        outputs=[
            PointResultsOutput(variables=[FV.WS]),
            PointResultsWriter(file_name="wind_speed.nc", variables=[FV.WS]),
        ],
    )
    wind_speed = results["point_results"]

When no points or point results are supplied, the first output that requests
locations supplies the grid for the whole call. ``calc_outputs`` also uses
that output's ambient setting unless you pass ``ambient`` explicitly. Use
separate calls for different grids or wake settings. For slice outputs, the
shared points must form a rectangular grid in the requested plane; multiple
planes must use a common grid at the configured positions. For vertical slices,
FOXES allows for floating-point roundoff when comparing projected coordinates
at large map offsets.

For state-dependent configured locations, ``calc_outputs`` matches coordinate
rows to the supplied farm result state labels and order. Explicit
``states_sel`` takes precedence.

If two collectors would return the same key, give them distinct names with
``result_name_map``.

.. _output-files-and-figures:

Other output classes
^^^^^^^^^^^^^^^^^^^^

The :doc:`output model API <_autoapi/foxes/models/outputs/index>` documents
constructor options for the other output classes:

* Farm and point result writers save a single NetCDF file or split results
  into several files. See :ref:`writing-results` for when to use each.
* ``PointCalculator``, ``SliceData`` and ``SlicesData`` collect configured
  point or flow-slice data. ``PointCalculator`` returns static ``x/y/z``
  coordinates as one-dimensional point arrays. ``FlowPlots2D`` plots a flow slice.
* ``FarmLayoutOutput``, ``RosePlotOutput``, ``StatesRosePlotOutput``,
  ``SupportWindRosePlotOutput`` and ``WindRoseBinPlot`` create layout and
  wind-rose figures. Choose a turbine or a location for a frequency rose, use
  the native support rose for binned wind data, or colour wind bins by a
  quantity such as turbine efficiency.
* ``StateTurbineMap``, ``StateTurbineTable``, ``RotorPointPlot`` and
  ``TurbineTypeCurves`` show values across states and turbines, rotor sampling
  points, and the turbine type's power and thrust curves.

Farm layout export
^^^^^^^^^^^^^^^^^^

Automatically sized layout plots use at most 16 million canvas pixels at
the larger of the configured figure and save DPI. If this prevents the
smallest rotor from reaching four pixels on screen, FOXES warns. An explicit
``figsize`` is not capped. ``get_figure`` and ``write_plot`` use supplied
axes without closing their figure. For farms with geographic coordinates,
``write_xyh`` exports exactly ``lon lat x y h``: degrees for longitude and
latitude, metres for projected coordinates and hub height.

``FarmLayoutOutput(operation="write_json")`` writes the same structure returned
by ``get_layout_dict``. The top-level key is the farm name. The keys under
``turbines`` are consecutive stringified positions starting at ``"0"``.
Import follows numeric position order, regardless of the ordering in the
file. Position keys are independent of turbine IDs and names; duplicate names
are preserved.

.. code-block:: json

   {
     "Example farm": {
       "turbines": {
         "0": {"id": 12, "name": "T01", "UTMX": 432890.0, "UTMY": 5872738.0},
         "1": {"id": 4, "name": "T01", "UTMX": 433390.0, "UTMY": 5872738.0}
       }
     }
   }

JSON Schema for the layout file:

.. code-block:: json

   {
     "$schema": "https://json-schema.org/draft/2020-12/schema",
     "type": "object",
     "minProperties": 1,
     "maxProperties": 1,
     "additionalProperties": {
       "type": "object",
       "required": ["turbines"],
       "properties": {
         "turbines": {
           "type": "object",
           "propertyNames": {"pattern": "^(0|[1-9][0-9]*)$"},
           "additionalProperties": {
             "type": "object",
             "required": ["id", "name", "UTMX", "UTMY"],
             "properties": {
               "id": {"type": "integer"},
               "name": {"type": "string"},
               "UTMX": {"type": "number"},
               "UTMY": {"type": "number"},
               "D": {"type": "number"},
               "H": {"type": "number"},
               "turbine_models": {"type": "array", "items": {"type": "string"}}
             }
           }
         }
       }
     }
   }

``add_from_json`` also checks that positions are consecutive and coordinates
and dimensions are finite. Write IDs without fractional or exponent notation.
The exporter writes ``id``, ``name``, ``UTMX`` and ``UTMY``. The reader also
accepts optional rotor diameter ``D`` and hub height ``H`` in metres and a
list of ``turbine_models`` names; these are not written by the exporter.

Legacy files keyed by turbine name are rejected, even when those names are
numeric. To convert a legacy file, move each name key into its record's
``name`` field, rekey the records by consecutive position, and put the
records under ``turbines`` inside the farm object.

.. _model-book-outputs:

Model-book outputs
------------------

Use a model-book name for a ready-made output configuration. Names are
selectors for output models, not variable names. For example:

    .. code-block:: python

        farm_results = algo.calc_farm(outputs="farm_results")
        power_results = algo.calc_farm(outputs="farm_results_P")

Entries can also be retrieved from ``algo.mbook.outputs`` and configured before
use. For example, configure a flow plot and run it using existing farm results:

    .. code-block:: python

        output = algo.mbook.outputs["flow_plot_xz_mean"]
        output.grid_pars = {"n_img_points": (30, 20)}
        output.show = False
        figure = algo.calc_outputs(outputs=output, farm_results=farm_results)

Farm result entries
^^^^^^^^^^^^^^^^^^^

The farm-result families differ in how they combine turbines:

* ``farm_results`` keeps results for each turbine.
* ``farms_results`` combines turbines with the same wind-farm membership.
* ``cluster_results`` combines turbines with the same cluster membership.
* ``total_results`` combines all turbines.

The grouped families sum power and capacity and average wind speeds; efficiency
and capacity factors are calculated from the combined power. Append ``_mean``
for weighted means over states, for example ``cluster_results_analysis_mean``.

Farm variable sets
""""""""""""""""""

Append a variable-set name to a farm-result entry. The default set is selected
when omitted. ``AMB_`` fields are ambient values without wake effects; ``weight``
contains state weights.

.. list-table::
    :header-rows: 1
    :widths: 15 55 30

    * - Name
      - Variables
      - Use
    * - ``default``
      - ``X``, ``Y``, ``H``, ``D``, ``WD``, ``YAW``, ``AMB_RHO``,
        ``AMB_REWS``, ``REWS``, ``AMB_TI``, ``TI``, ``CT``, ``AMB_P``, ``P``,
        ``weight``
      - Standard results and inputs for later point calculations.
    * - ``all``
      - Every available farm field; depends on configured models.
      - Keep additional model-specific fields.
    * - ``P``
      - ``AMB_P``, ``P``, ``weight``
      - Compare ambient and waked power.
    * - ``wsP``
      - ``AMB_REWS``, ``REWS``, ``AMB_P``, ``P``, ``weight``
      - Relate rotor-equivalent wind speeds to power.
    * - ``wstiP``
      - ``AMB_REWS``, ``REWS``, ``AMB_TI``, ``TI``, ``AMB_P``, ``P``,
        ``weight``
      - Include turbulence intensity.
    * - ``rhowstiP``
      - ``AMB_RHO``, ``AMB_REWS``, ``REWS``, ``AMB_TI``, ``TI``,
        ``AMB_P``, ``P``, ``weight``
      - Include ambient density as well as wind, turbulence and power.
    * - ``analysis``
      - ``CAP``, ``AMB_CAPF``, ``CAPF``, ``EFF``, ``weight``
      - Include capacity and performance metrics.

For example, ``farm_results_wsP`` collects the ``wsP`` fields. Add ``_amb`` or
``_waked`` before the set name to select only ambient or waked variables, as in
``farm_results_amb_wsP``. The ``analysis`` set requests capacity and performance
metrics; ``farm_results_all`` only retains fields already available.

Point result entries
^^^^^^^^^^^^^^^^^^^^

``point_results`` collects the default point-variable set and
``point_results_all`` collects every available point field. Point-variable sets
are independent of farm-variable sets:

.. list-table::
    :header-rows: 1
    :widths: 15 55 30

    * - Name
      - Variables
      - Use
    * - ``default``
      - ``WD``, ``WS``, ``TI``, ``RHO``, ``AMB_WD``, ``AMB_WS``,
        ``AMB_TI``, ``AMB_RHO``, ``weight``
      - Standard flow fields and state weights.
    * - ``all``
      - Every available point field; depends on configured models.
      - Keep additional fields from point models.

Append ``_aggregate_all`` to combine points and ``_mean`` to calculate weighted
state means, for example ``point_results_all_aggregate_all_mean``. Here ``_all``
selects variables, while ``_aggregate_all`` combines points. Point collectors
and writers do not define coordinates: supply points to ``calc_points``, use
precomputed point results, or choose an output that requests its own points.
``point_calculator`` likewise needs configured points or supplied point data.

.. _writing-results:

Writing results
^^^^^^^^^^^^^^^

Append a writer suffix to a farm- or point-result entry to write NetCDF files:

* ``_write`` writes the complete selected result to one file, for example
  ``farm_results_P_write`` or ``point_results_write``.
* ``_write_n<count>`` writes a file for every ``count`` states, regardless
  of engine chunk size. For example, ``farm_results_P_write_n100`` writes up to
  100 states per file, starting with ``farm_results_P_000000.nc``.
* ``_write_chunks`` writes one file per calculation chunk.
  Chunk writers write on the worker without sending their file data back to
  the parent. Other outputs in the same call still receive their own fields.
* ``_write_day``, ``_write_week``, ``_write_month`` or ``_write_year`` writes
  calendar-period files from chronological datetime states. Weeks are ISO
  weeks (Monday through Sunday). For example,
  ``cluster_results_amb_analysis_mean_write_month`` writes monthly summaries
  by cluster.

For large results, choose chunk files or a fixed state count to avoid buffering
the whole run. Calendar writers keep the current period until the next starts
or the run ends. Count and calendar writers can write ready files in parallel,
depending on the engine and NetCDF backend. All writes finish before a successful
return. Within one run, a second count or calendar write to the same resolved
path raises an error before overwriting it. If the run fails, files already
written remain on disk. Separate runs can reuse a path.
Mean interval writers can share a run with mean collectors requesting other
fields, including when the writer averages wind direction.

Combine writer suffixes with variable sets, ambient or waked filters, and
aggregation. Without a variable-set name, count writers use all available
fields; the other writers use ``default``. Use distinct filenames or output
directories when combining writers. Select a collector alongside a writer if
you also want to keep results in memory:

    .. code-block:: python

        results = algo.calc_farm(
            outputs=["farm_results", "farm_results_P_write_n100"],
        )

Plotting and flow outputs
^^^^^^^^^^^^^^^^^^^^^^^^^

Common model-book entries include:

* ``farm_layout`` for a farm layout; ``state_turbine_map`` and
  ``state_turbine_table`` for farm fields by state and turbine.
* ``rose_plot``, ``states_rose_plot``, ``support_rose_plot`` and
  ``wind_rose_bin_plot`` for wind-rose plots.
* ``point_calculator``, ``rotor_point_plot`` and ``turbine_type_curves`` for
  point data and turbine views.
* ``slice_data_<plane>_<reduction>``,
  ``slices_data_<plane>_<reduction>`` and
  ``flow_plot_<plane>_<reduction>`` for flow slices. ``plane`` is ``xy``,
  ``xz`` or ``yz``; ``reduction`` is ``states`` or ``mean``.
* ``create_gif`` and ``create_mp4`` for flow animations, with
  ``create_turbine_gif`` and ``create_turbine_mp4`` adding turbine traces.

Choose a mean slice for a single view across wind cases, or a state slice or
animation to see how the flow changes between cases. Flow animations use the
same colour scale for every frame of a variable.

Ready-made plotting entries display figures by default. For a headless run,
set ``show=False`` to suppress display while still creating figures. For flow
plots and roses, use ``plot=False`` to return numerical results instead.
See the :doc:`output model API <_autoapi/foxes/models/outputs/index>` for
options and return values.
