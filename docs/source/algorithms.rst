Algorithms
==========

An algorithm brings together your wind farm, ambient conditions (called
*states*), and models to calculate turbine performance or flow at other
locations.

.. _choosing-an-algorithm:

Choose an algorithm
-------------------

* **Downwind** evaluates turbines in one sweep. For standard downwind wakes,
  it combines all incoming wake effects at each turbine before using that
  turbine's updated conditions to calculate wakes farther downstream.
* **Iterative** repeats the farm calculation until it converges or reaches
  the iteration limit. Use it when combining downwind wakes with blockage
  (induction) models that affect upstream turbines.
* **Sequential** gives you one state's results at a time. Use it when your
  workflow needs to act on each state before moving to the next.

Common parameters
-----------------

* ``farm`` and ``states`` define the turbines and the ambient conditions to
  simulate.
* ``wake_models`` lists the models to use for effects such as wind speed
  deficits and added turbulence.
* ``rotor_model`` controls how flow is sampled across the rotor.
  ``partial_wakes`` controls how wake effects are averaged over the rotor.
* ``wake_frame`` sets the path a wake follows. ``wake_deflection`` adjusts
  that path, for example when a turbine is yawed.
* ``ground_models`` adds effects such as wake reflection at the ground.
  Like ``partial_wakes``, it can be set for each wake model separately.
* ``farm_controller`` determines how and in what order the turbine models run.
* ``max_wake_length_km`` cuts off contributions beyond the specified axial
  distance in kilometres. Downwind deficit and added turbulence use the
  downstream wake coordinate; turbine induction is cut off upstream and,
  for models with a downstream effect, downstream as well. The boundary
  itself is included. This applies to farm calculations, ``calc_points()``,
  and point-derived outputs. Rotor calculations use the axial station at
  which the model evaluates the wake profile.

  Separately, the wake frame still trims each contiguous slice to its first
  and last eligible targets within the same three-dimensional distance from
  the source. A target can set an endpoint if any of its points is in range
  in any state of the chunk. Targets outside that three-dimensional distance
  may remain inside the slice, but only contribute if they pass the axial
  cutoff. Some wake frames, such as streamlines, also use the limit when
  constructing wake trajectories.
* ``mbook`` overrides the default model book used to look up models by name.
  ``dbook`` overrides the default data book used to find files such as
  turbine power curves.
* ``population_params`` configures a parameter study that evaluates multiple
  sets of model inputs for each state.
* ``verbosity`` controls how much progress information FOXES prints.

See the :doc:`Models guide <models>` for available model choices and the
:doc:`algorithm API <api_algorithms>` for defaults and algorithm-specific
parameters.

For runnable examples, see the :ref:`example notebooks <example-notebooks>`.
