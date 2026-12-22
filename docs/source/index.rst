
.. image:: ../../Logo_FOXES.svg
    :align: center

.. versionchanged:: 1.10.5
    The default wake frame is now named ``straight_mean_wd``. It orders turbines
    by the farm-mean wind direction and aligns each wake with its source
    turbine's wind direction. See :ref:`wake-frames`.

.. versionadded:: 1.10.5
    Select ``straight`` for envelope-based turbine ordering in spatially
    varying wind. A finite wake length uses contiguous slices and an axial
    cutoff in farm and point calculations.

.. versionchanged:: 1.10.4
    Bug fixes and performance improvements.

.. versionchanged:: 1.10.4
    Dataset-backed inflow in ``fly`` and ``lazy`` modes reuses input fields
    when sampling at hubs and rotors. See :ref:`ambient-inflow-states`.

.. versionadded:: 1.10.4
    Select ``IEA22MW`` to use the bundled IEA 22 MW reference turbine.
    See :ref:`turbine-types`.

Welcome to FOXES
================

*Farm Optimization and eXtended yield Evaluation Software*

*FOXES* is a modular Python package for wind-farm and wake modelling by
Fraunhofer IWES. Typical applications include:

* Wind farm optimization, e.g. layout optimization or wake steering,
* Wind farm post-construction analysis,
* Wake model studies, comparison and validation,
* Wind farm simulations invoking complex model chains.

FOXES uses vectorized calculations and supports local or distributed execution.
Wind-farm optimization is provided by the separate
`foxes-opt <https://github.com/FraunhoferIWES/foxes-opt>`_ package.

Requires Python 3.10 through 3.14.

Source code repository (and issue tracker):
    https://github.com/FraunhoferIWES/foxes

Please report issues in the repository's issue tracker.

License
-------
    MIT_

.. _MIT: https://github.com/FraunhoferIWES/foxes/blob/main/LICENSE

Citation
--------

Please cite the JOSS paper "FOXES: Farm Optimization and eXtended yield
Evaluation Software".

.. image:: https://joss.theoj.org/papers/10.21105/joss.05464/status.svg
    :target: https://doi.org/10.21105/joss.05464
    :alt: JOSS paper DOI: 10.21105/joss.05464

BibTeX:

.. code-block:: bibtex

    @article{
        Schmidt2023,
        author = {Jonas Schmidt and Lukas Vollmer and Martin D{\"o}renk{\"a}mper and Bernhard Stoevesandt},
        title = {FOXES: Farm Optimization and eXtended yield Evaluation Software},
        doi = {10.21105/joss.05464},
        url = {https://doi.org/10.21105/joss.05464},
        year = {2023},
        publisher = {The Open Journal},
        volume = {8},
        number = {86},
        pages = {5464},
        journal = {Journal of Open Source Software}
    }

Contents
--------

.. toctree::
    :maxdepth: 2

    citation
    installation
    overview
    inputs
    algorithms
    outputs
    models
    notebooks/parallelization
    parameter_files
    examples
    optimization
    api
    notebooks/data
    testing
    CHANGELOG

Contributing
------------

#. Fork *foxes* on *github*.
#. Create a branch (`git checkout -b new_branch`)
#. Commit your changes (`git commit -am "your awesome message"`)
#. Push to the branch (`git push origin new_branch`)
#. Create a pull request `here <https://github.com/FraunhoferIWES/foxes/pulls>`_

Acknowledgements
----------------

Development of *FOXES* was supported by:

* BMWK projects *Smart Wind Farms* (0325851B), *GW-Wakes* (0325397B), and *X-Wakes* (03EE3008A)
* BMBF project *H2Digital* (03SF0635)
* Horizon Europe projects *FLOW* (101084205) and *AIRE* (101083716)
* Research platform *Wind - Reallabor 70 GW Offshore Wind* (ZN4468), funded by
  the *zukunft.niedersachsen* program
