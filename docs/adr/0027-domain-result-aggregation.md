# ADR-0027: Domain Result Collection, Writers And Aggregation

- Status: Accepted; naming and unit handling have since changed (see below).
- Date: 2026-11-11
- Supersedes: Module ownership in [ADR-0026](0026-analogous-point-result-outputs.md)
  and deferred aggregation in [ADR-0022][turbine-evaluation].
- Implementation reference: FOXES v1.10.5 (`dev`), not the v1.9 output API.

## Context

The generic `ResultsWriter` handled farm data despite its name, and separate
writer modules split closely related file policies. Users also needed
aggregation without collecting every state into a dataset first.

State weights may differ by turbine or point. Averaging weights across entities
before applying a partial state selection can change the physical result.

## Decision

- Keep `FarmResultsOutput` and `PointResultsOutput` in separate collector modules
  and group each domain's writers in its `*_results_writers` module. Collectors
  and writers share reduction rules instead of offering a separate generic writer.
- Farm collectors/writers accept `aggregate_turbines=None | "wind_farm" |
  "cluster" | "all"`. Point collectors/writers accept
  `aggregate_points=None | "all"`. Both independently accept
  `aggregate_states=True` to reduce selected states to a mean.
- Group original-order turbines by first membership appearance. Include missing
  memberships as `<unassigned>`; reject an actual membership using that reserved
  label. Grouping by farm or cluster replaces the turbine dimension; aggregating
  all turbines or points removes the corresponding spatial dimension.
- Sum extensive farm fields, such as power and yield. Average intensive fields
  and use circular means for directions. Point fields are intensive.
- Normalize state weights separately per turbine or target/target-point over
  the selected states before spatial grouping. Ignore zero-weight NaNs and
  reject negative or nonfinite weights and zero total weight. Recompute
  efficiency and capacity factor from the reduced powers and capacity rather
  than averaging ratios.
- Merge weighted sums, weight totals and directional sine/cosine sums before
  normalizing. This avoids giving small and large chunks equal influence.
  Writers reduce independently within each file interval or engine tile.

## Current Usage

| Grouping | Model-book selector | Default key in a result dictionary |
| --- | --- | --- |
| Per turbine | `farm_results` | `farm_results` |
| By wind farm | `farms_results` | `farms_results` |
| By cluster | `cluster_results` | `cluster_results` |
| All turbines | `total_results` | `total_farm_results` |
| Per point | `point_results` | `point_results` |
| All points | `point_results_aggregate_all` | `total_point_results` |

Use the `_mean` selector suffix to reduce states, for example
`farms_results_mean`, which returns `mean_farms_results` in a result dictionary.
`point_results_all` selects all fields, whereas `point_results_aggregate_all`
combines all points. To rename finalized results without changing intermediate
collection keys, use `result_name_map`.

[ADR-0029][grouped-presets] introduced the grouped preset families.
[ADR-0032][output-units] superseded rejection of mixed native power units:
power and capacity are converted to a common unit before reduction. Read the
field's `units` attribute instead of assuming kW. Scientific model inputs
stay in their native units; yield remains in GWh/a.

Count and calendar point writers combine target tiles for the whole interval.
A chunk writer sees only its own tile. Point aggregation does not infer farm
or cluster membership.

## Verification

[Aggregation regressions][aggregation-tests] cover the physical reductions,
uneven chunks, partial state selections, invalid weights and result keys.
[Unit regressions][unit-tests] cover conversion when turbine power units differ.

[turbine-evaluation]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/docs/adr/0022-output-selected-turbine-evaluation.md
[grouped-presets]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/docs/adr/0029-grouped-output-preset-families.md
[output-units]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/docs/adr/0032-output-dataset-units.md
[aggregation-tests]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/tests/2_models/test_result_aggregation.py
[unit-tests]: https://github.com/FraunhoferIWES/foxes/blob/27e56f13726c830c62d8c933922a61a69eae71c6/tests/2_models/test_output_units.py
