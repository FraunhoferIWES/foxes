.. _inputs:

Inputs
======

Every *foxes* case needs at least the following two inputs from the user in order
to be able to run: :ref:`Wind farm layouts <wind-farm-layouts>` and
:ref:`Ambient inflow states <ambient-inflow-states>`.

Some models need additional data. For example, ``PCtFile`` reads one row per
wind speed from a turbine curve CSV, with columns ``ws`` (m/s), ``P`` (in the
configured power unit) and ``ct`` (dimensionless) by default. See
:ref:`turbine-types` for a configuration example and other curve formats.

.. _wind-farm-layouts:

Wind farm layouts
-----------------

The first step is to create an empty wind farm object:

    .. code-block:: python

        farm = foxes.WindFarm()

In *foxes* runs, only one wind farm object is present. However, several
physical wind farms can be added to the object, such that multiple wind farms
are being represented. Turbine types and turbine models can vary for each
wind turbine, such that this is no limitation of usage but merely a *foxes*
code design choice.

Wind turbines are added to the wind farm, usually by calling one of the functions
of the sub-package :doc:`foxes.input.farm_layout <_autoapi/foxes/input/farm_layout/index>`. Typical choices are:

* :func:`add_from_csv<foxes.input.farm_layout.add_from_csv>`: Reads a :ref:`farm-layout-csv` file or a pandas *DataFrame*,
* :func:`add_from_file<foxes.input.farm_layout.add_from_file>`: Selects the CSV or :ref:`farm-layout-json` reader by file suffix,
* :func:`add_from_wrf<foxes.input.farm_layout.add_from_wrf>`: Reads a WRF wind farm input folder, optionally with turbine files in TBL format,
* :func:`add_from_eww<foxes.input.farm_layout.add_from_eww>`: Reads a :ref:`EuroWindWakes layout <eurowindwakes-layout>` and optional power curves,
* :func:`add_grid<foxes.input.farm_layout.add_grid>`: Adds a regular grid of turbines with identical properties,
* :func:`add_row<foxes.input.farm_layout.add_row>`: Adds a row of turbines with identical properties.
* :func:`add_random<foxes.input.farm_layout.add_random>`: Adds turbines at random positions with identical properties.

It is also possible to manually add a single turbine to the wind farm. For doing so,
plug an object of the :class:`Turbine<foxes.core.turbine.Turbine>` class into the
:meth:`add_turbine<foxes.core.WindFarm.add_turbine>` function of the
:class:`WindFarm<foxes.core.wind_farm.WindFarm>` class.

The ``turbine_models`` argument is a list of :ref:`Turbine models <turbine-models>`
named in the ModelBook. The CSV and JSON readers can also read per-turbine model
names from the file.

For turbine positions in longitude and latitude, use ``input_is_lonlat=True``.
All turbines are projected into the same UTM zone, including those on opposite
sides of a zone boundary or the antimeridian. Use ``utm_zone="from_farm"`` to
infer the zone from the farm centre if none is configured, or specify a common
zone such as ``utm_zone="32U"``. An explicit zone must match any zone already
configured. Supply projected inputs, such as layout boundaries and projected
inflow data, in that same zone.

The zone stays configured for the whole Python session. When calculating
independent farms one after another, call ``foxes.config.reset_utm_zone()``
before creating the next farm, so that it can select its own zone. Otherwise a
farm far outside the first zone is projected with a noticeable rotation against
geographic north.

.. _eurowindwakes-layout:

EuroWindWakes layout
^^^^^^^^^^^^^^^^^^^^

Install the ``icon_dream`` extra to use the EuroWindWakes downloader. To
download the latest release from Zenodo, pin a specific release, or list
the published versions, use:

.. code-block:: console

    eww2foxes ./eww
    eww2foxes ./eww --version v2
    eww2foxes --list-versions

Each published release has its own directory, for example
``eww/v2/eww_opendatabase.csv`` and ``eww/v2/power_curves/``. Existing
unversioned files are left untouched. Pass those two paths to
``add_from_eww`` as the data source and ``csv_dir`` for a farm created with
``input_is_lonlat=True``, and pass the ``ModelBook`` as ``mbook`` to register
the curves. To work offline, read previously downloaded files directly. If an
existing release directory is incomplete, move it aside before retrying or
choose another output directory.

The ``--url_db`` and ``--url_pc`` overrides write directly to the chosen
output directory. Use a fresh output directory when changing those URLs.

.. _farm-layout-csv:

Farm layout CSV
^^^^^^^^^^^^^^^

CSV is the standard layout format. Use a header row and one row per turbine.
The required columns default to
``x`` and ``y`` and contain planar coordinates in metres (not longitude and
latitude). Use ``col_x`` and ``col_y`` for other column names. Optional
columns can supply a turbine name (``col_name``), ID (``col_id``), hub
height (``col_H``) and rotor diameter (``col_D``), with heights and diameters
in metres. The reader uses those optional columns only when configured.

For example, save this as ``farm_layout.csv``:

.. code-block:: text

    x,y,H
    432890.0,5872738.0,90
    433390.0,5872738.0,90

Then read it with:

    .. code-block:: python

        foxes.input.farm_layout.add_from_file(
            farm,
            "farm_layout.csv",
            col_x="x",
            col_y="y",
            col_H="H",
            turbine_models=["NREL5MW"],
        )

To read a file created by ``FarmLayoutOutput(operation="write_csv")``,
use ``col_name="name"``, ``col_H="h"`` and ``col_D="D"`` to load the
exported names and dimensions. The exported ``index`` is the row position,
not the original turbine ID. Supply ``turbine_models`` or map a turbine type
column with ``col_turbine_type``.

.. _farm-layout-json:

Farm layout JSON
^^^^^^^^^^^^^^^^

As an alternative to CSV, use :func:`add_from_json<foxes.input.farm_layout.add_from_json>`
or ``add_from_file`` to read a ``.json`` layout. The single top-level key is
the farm name. The keys under ``turbines`` are consecutive stringified positions
starting at ``"0"``. FOXES reads the records in numeric position order,
regardless of their order in the file. Position keys are independent of
turbine IDs and names, so duplicate names are preserved. ``UTMX`` and
``UTMY`` contain projected coordinates in metres.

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
The reader accepts optional rotor diameter ``D`` and hub height ``H`` in metres
and a list of ``turbine_models`` names. The :ref:`farm-layout-export` writes
only ``id``, ``name``, ``UTMX`` and ``UTMY`` for each turbine.

Legacy files keyed by turbine name are rejected, even when those names are
numeric. To convert a legacy file, move each name key into its record's
``name`` field, rekey the records by consecutive position, and put the
records under ``turbines`` inside the farm object.

.. _ambient-inflow-states:

Ambient inflow states
---------------------

The atmospheric inflow data are referred to as *ambient states* or simply as *states*
in *foxes* terminology. They are understood as a list of conditions, which are used
for computing all required background data at any arbitrary evaluation point.

Either those states come with associated statistical weights (for example in the case of
a wind rose), or they do not specify it, in which case they are interpreted as equal weight
conditions (for example in the case of timeseries data).

The full list of currently implemented ambient states can be found in the
:doc:`foxes.input.states <_autoapi/foxes/input/states/index>` sub-package. Typical choices are:

* :class:`Timeseries<foxes.input.states.states_table.Timeseries>`: Spatially homogeneous timeseries data,
* :class:`MultiHeightTimeseries<foxes.input.states.multi_height.MultiHeightTimeseries>`, :class:`MultiHeightNCTimeseries<foxes.input.states.multi_height.MultiHeightNCTimeseries>`: Height dependent timeseries data,
* :class:`FieldData<foxes.input.states.field_data.FieldData>`: Field data, (time, z, y, x) or (time, y, x) dependent.
* :class:`NEWAStates<foxes.input.states.newa_states.NEWAStates>`: WRF data files in `NEWA <https://map.neweuropeanwindatlas.eu/>`_ format,
* :class:`StatesTable<foxes.input.states.states_table.StatesTable>`: Spatially homogeneous data with weights,
* :class:`OnePointFlowTimeseries<foxes.input.states.one_point_flow.OnePointFlowTimeseries>`: Horizontally homogeneous data translated into inhomogeneous flow,
* :class:`WeibullSectors<foxes.input.states.weibull_sectors.WeibullSectors>`: Spatially homogeneous Weibull wind speed distributions organized in wind direction sectors.
* :class:`WRGStates<foxes.input.states.wrg_states.WRGStates>`: Wind resource data, i.e., a regular grid of wind roses expressed via Weibull parameters

Ambient inflow CSV
^^^^^^^^^^^^^^^^^^

For ``StatesTable`` and ``Timeseries``, use a header row and one row per
state. The first column is the state label by default; ``Timeseries`` parses
it as a timestamp. Provide columns for the variables you request in
``output_vars``, unless they are supplied by ``fixed_vars`` or a profile.
Column names match FOXES variable names by default. Use ``var2col`` to map
FOXES variable names to other headers and ``read_pars`` to override the CSV
reading options. An optional ``weight`` column gives one weight per state.

For example, a ``Timeseries`` with ``output_vars=["WS", "WD", "TI", "RHO"]``
can read:

.. code-block:: text

    time,WS,WD,TI,RHO
    2026-01-01 00:00:00,8.0,270,0.08,1.225
    2026-01-01 00:10:00,9.0,275,0.09,1.225

``WS`` is in m/s, ``WD`` is the meteorological direction in degrees (wind
coming from), ``TI`` is a fraction, and ``RHO`` is in kg/m³.

``MultiHeightTimeseries`` uses the same timestamp index. With
``heights=[50, 100]``, a height-dependent variable such as wind speed uses
columns ``WS-50`` and ``WS-100`` (heights in metres). An unsuffixed column,
such as ``RHO``, supplies one value per timestamp at all heights.
``OnePointFlowTimeseries`` uses the ``Timeseries`` table format and takes the
reference location separately as ``ref_xy``.

``WeibullSectors`` uses one row per direction sector with columns ``WD``,
``Weibull_A`` (scale in m/s), ``Weibull_k`` (shape) and ``weight`` (sector
weight). Set ``read_pars={"index_col": "WD"}`` to use the sector bearings
as the index, and supply wind-speed bin edges in ``ws_bins``.

Ambient inflow NetCDF
^^^^^^^^^^^^^^^^^^^^^

* ``MultiHeightNCTimeseries`` expects one-dimensional time and height
  coordinates, named ``time`` and ``H`` by default (override with
  ``time_coord`` and ``h_coord``). Height-dependent variables such as ``WS``
  and ``WD`` must have dimensions ``(time, H)`` in that order. Variables
  that are uniform across heights, such as ``RHO`` in some datasets, and
  optional ``weight`` values have dimensions ``(time,)``. Use ``var2col``
  to map FOXES names to NetCDF variable names.
* ``FieldData`` uses one-dimensional axes for a regular horizontal grid.
  Its default coordinate names are ``Time``, ``height``, ``UTMY`` and
  ``UTMX``, with projected coordinates and heights in metres. A
  height-dependent wind field can use dimensions
  ``(Time, height, UTMY, UTMX)``. For a field with no height axis, set
  ``h_coord=None`` and use ``(Time, UTMY, UTMX)``. Coordinate names can be
  changed with ``states_coord``, ``h_coord``, ``y_coord`` and ``x_coord``.
  The default ``time_format`` parses strings such as ``2026-01-01_00:00:00``;
  pass ``time_format=None`` if the coordinate is already decoded.
  Use ``var2ncvar`` for data variables and ``weight_ncvar`` to specify a
  weight variable.
* ``SingleStateField`` uses the same regular-grid structure without a state
  axis. The usual dimensions are ``(height, y, x)`` or ``(y, x)`` with
  ``h_coord=None``.
* ``NEWAStates`` reads NEWA-format WRF NetCDF with dimensions
  ``(time, height, south_north, west_east)`` for wind fields and auxiliary
  latitude and longitude arrays ``XLAT`` and ``XLON`` on the horizontal grid.
  Supply ``fixed_vars={"TI": 0.08}`` for a constant turbulence intensity of
  8%. The input then does not need a ``TKE`` field unless you request it
  separately.
* ``WeibullSectors`` reads ``Weibull_A``, ``Weibull_k`` and ``weight`` along
  a ``WD`` coordinate. Use ``var2ncvar`` to map different names. Provide
  speed-bin edges via ``ws_bins`` or a ``WS`` coordinate of bin centres.

For large dataset-backed inputs, ``load_mode="fly"`` reads wind fields as
each chunk needs them, while ``load_mode="lazy"`` uses Dask-backed arrays.
Both reuse loaded fields for the same states within a chunk, while still
interpolating separately at each set of evaluation points.

In-memory field inputs
^^^^^^^^^^^^^^^^^^^^^^

Dataset-backed states such as ``FieldData`` and ``ICONStates`` also accept an
``xarray.Dataset`` as ``data_source``. During initialization, preprocessing
derives spatial selections from the farm bounds, retaining neighbouring grid
points for interpolation. Explicit ``isel`` and ``sel`` selections and the
derived bounds are applied before preparing model arrays and state chunks.
The source dataset is not cropped in place, so fresh states for another farm
can reuse the same full-grid input. Retaining that input across calculations
remains the caller's responsibility.

Set ``crop_to_farm=False`` on ``DatasetStates``-derived inputs when point or
output grids extend beyond the farm horizontally or vertically. This disables
automatic farm-derived spatial selections, while explicit ``sel``, ``isel`` and
``height_bounds`` remain effective. The default keeps farm cropping enabled.
Retaining more support increases loaded model data; it does not enable
extrapolation or change interpolation settings. WindIO disables this switch for
all dataset-backed resources.

State support-point plots
^^^^^^^^^^^^^^^^^^^^^^^^^

Spatial state classes provide optional diagnostics for checking support points
against the farm layout. The exact argument names depend on the state class; see
the :doc:`states API <_autoapi/foxes/input/states/index>`. Plot strides and
styling options affect only the diagnostic image, not loaded data or
interpolation.

Creating a single mean field
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :func:`create_dataset_mean_from_states<foxes.input.states.create.create_dataset_mean_from_states>`
evaluates states on a Cartesian grid and reduces them using state weights. Wind
speed and direction are averaged as vectors; an optional ``MAIN_WD`` identifies
the dominant direction sector. The resulting dataset can initialize
:class:`SingleStateField<foxes.input.states.SingleStateField>`. See the function
API for grid selection, batching, cropping, and diagnostic-plot options.
