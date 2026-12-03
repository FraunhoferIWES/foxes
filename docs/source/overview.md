# Overview - how to setup foxes

Running a wind farm simulation with `foxes` requires the following steps, usually reflected in a Python script, notebook or an input parameter file:

1. _Optional:_ Create the so-called `model book`, which contains all selectable models. You can also choose to rely on pre-defined models and skip this step.
2. Create ambient meteorological conditions, called `states` in `foxes` terminology
3. Create the `wind farm`, collecting all turbine information
4. Choose an [algorithm](algorithms.rst) and configure its parameters and models.
5. Run calculations via the algorithm (`algo.calc_farm()`, `algo.calc_points()` or `algo.calc_outputs()`). The outputs can be specified by the parameter `outputs=...` in the calculation functions.

The details will become clear in the sections on [Inputs](inputs.rst), [Outputs](outputs.rst) and [Models](models.rst), and the [Examples](examples.rst).

(calculation-lifecycle)=
## Calculation lifecycle

In a typical batch run, start with turbine results and reuse them if you need
flow at other locations or additional outputs:

```text
Set up the algorithm with farm, states and models
                      |
                      v
calc_farm(): evaluate ambient flow at the turbines
                      |
                      v
     Apply wake effects (skip if ambient=True)
                      |
                      v
       Farm results (such as turbine power)
          |                           |
          v                           v
    calc_points()               calc_outputs()
    Flow at chosen locations    Files, plots or summaries
```

`calc_outputs()` can also reuse point results or calculate missing data as
needed. Use `outputs` to choose what a call returns, writes or plots. This
is separate from `ambient=True`, which skips wake effects in a calculation.
See [Outputs](outputs.rst) for examples, including how to select only ambient
fields.
