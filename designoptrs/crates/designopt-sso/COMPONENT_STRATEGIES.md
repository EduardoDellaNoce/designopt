# Component trimming strategies

Native prefix replay and exact-proposal caching run only with built-in rankings and concrete native regions.
Custom rankers and dynamic providers keep their complete observable call sequence.
Geometry-query, membership-row, or construction caps also retain the original strategy schedule.
This restriction protects callback state and admission order. Logical pass counts remain unchanged.
Internal work counters record only actual proposal, membership, and construction operations.

`component_excluded_removed` counts rejected rows inside that component before the proposal and outside after it.
Previously outside rows add no credit. This can change the preferred component even with the same raw proposal masks.

The `component_strategies` module supplies four independent choices.
A whole trimmer replaces the trimming algorithm.
Cut, component, and pass rankers replace three selection decisions inside the native algorithm.
Changing a ranking function does not replace the whole trimmer.

The ordinary component entry points keep their existing default path when no strategy is configured.

## Inputs and results

`ComponentTrimmingInput` borrows frozen source regions, their coordinate layout, and prepared full-design rows.
Each row has authoritative acceptability, usefulness, and ordering-score values.
Design coordinates must be finite.
Ordering scores can contain positive infinity, but cannot contain NaN or negative infinity.
All arrays must align with the sample rows.

The optional `protected` mask identifies extra rows that every accepted change must retain.
Each protected row must initially belong to the region product.
Viable rows are acceptable and useful rows.
Viability guides ranking and supplies pass anchors.
It does not require retaining every viable row.
Every accepted cut must retain at least one initially viable product row.

`trim_components_with_strategies` accepts the input, existing `ComponentTrimmingOptions`, an explicit generator,
an optional exclusion-order callback, and mutable `ComponentTrimmingStrategies`.
It returns `ComponentStrategyOutcome` with the qualified trim and its separate work counts.
Unavailable geometry can prevent initial membership validation.
Then `trimming` is `None`; the counts record the unavailable status.
The workflow keeps the previously accepted region product.
It does not invent membership labels for unqueried rows.
Qualified `component_measures` belong to the unchanged returned geometry.
The workflow reuses them instead of repeating the measurement.
This one search also serves the plain `trim_components`, which supplies no strategy.

## Three ranking decisions

`ComponentRankingStrategies.cut` ranks proposals within one component.
`component` compares the best available proposals from different components.
`pass` compares complete exclusion-order and anchor passes.
`ComponentPassDiagnostic.regions` borrows the actual candidate region product.
`cuts` borrows its accepted cut records in application order.
Each `ComponentPassCut` identifies its component, target, anchor, and actual `RegionCut`.
This context remains available when optional detailed diagnostics are disabled.
A pass ranker can inspect geometry independently of the whole trimmer.
These borrowed values remain valid only during the callback.
Reading them adds no coordinator queries and does not request a measure.
Each callback returns `ComponentStrategyResult<Vec<f64>>`.
The vector must be nonempty and finite.
Validation occurs before the vector participates in selection.

The algorithm compares vectors lexicographically.
It compares entries in order and uses the first unequal entry.
Larger values win.
An exact tie keeps the earlier proposal, component, or pass.
Different vector lengths use the ordinary lexicographic prefix rule.
The sequence order remains deterministic for given geometry, evidence, controls, and generator state.

Missing cut and component rankers use `ComponentCutRanking`.
The sample-count policy preserves viable rows, removes exclusions, and compares local populations.
The measure policy remains an explicit, more expensive alternative.
Missing pass ranking preserves viable rows, removes exclusions, and retains nonexcluded rows.

For example, this ranker explicitly prefers the later component:

```rust,ignore
let mut choose_component = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
    Ok(vec![diagnostic.component as f64])
};
let strategies = ComponentTrimmingStrategies {
    rankings: ComponentRankingStrategies {
        component: Some(&mut choose_component),
        ..Default::default()
    },
    ..Default::default()
};
```

## Lazy measures and opaque trials

`ComponentCutDiagnostic` exposes observed global and component-local sample counts.
Its `component_measure`, `total_measure`, and `weighted_measure` methods are fallible.
The first measure read builds the concrete `trial=true` geometry when needed.
It measures that trial and the current peer components.
Later reads from the same diagnostic reuse that exact observation.
Both unavailable and available observations stay in the same per-trial cache.

No cache survives a different proposal, changed geometry, pass, or invocation.
Snapshot identifiers, descriptors, and dependency metadata never enable measure reuse here.
The default count rankers request no trial measures.
The selected output still needs an actual final measure.
Retaining detailed cut diagnostics can also require selected-output measurements.

Regions with exact proposal masks can supply ranking counts without a trial refit.
Other regions require an actual trial and reclassification before ranking.
Within one trimming call, an exact-mask proposal depends only on its component, target, members, and keep labels,
because such a region does not change during the search. The coordinator stores these proposals for reuse.
Only the unanchored pass of each order stores entries, so the store holds at most one entry per order, target, and component.
Later orders and anchored passes look the entries up. A single pass of one order stores nothing.
An anchored pass leaves the unanchored path where it protects its anchor, so its own proposals were not reused:
in the native test suite and the component lesson, every reused proposal came from an unanchored pass.
A reused proposal does not add to `proposals_generated`. Results do not depend on the store.
Selection always performs a fresh `trial=false` application.
The coordinator then checks actual membership and whole-set containment.
An available trial never substitutes for an unavailable final application.
Another available component remains eligible after a failed trial or final application.

Native containment requires the geometry layer's nominal proof.
A rounded distance within a tolerance does not supply that proof.
`ArithmeticUnavailable` remains unavailable and cannot authorize whole-trimmer output.
Finite sample agreement alone never proves whole-set containment.

## Whole trimming algorithms

`ComponentWholeTrimmer::trim` receives the immutable prepared request, checked controls, and generator.
`ComponentTrimmingControls.options()` borrows the original pass, measure, and geometry settings as an immutable reference.
The backing configuration field is private.
Changing a local clone of the returned value does not change native controls.
Its `run_builtin` method invokes the native algorithm with the same rankers and shared counts.
Every delegated pass checks the original pass cap.
Delegation validates its input and complete rejected-row permutations before any new geometry query.
An invalid delegated row index returns an input error instead of indexing the sample arrays.
Callbacks can use `FnMut` and borrowed caller state.
They do not require universal `Send` or `Sync` bounds.

`ComponentTrimmerOutput` contains proposed regions and `ComponentExternalWork`.
It cannot replace sample labels or supply authoritative inside counts.
The coordinator checks one region per component, matching dimensions and unchanged declared domains.
It requests whole-set containment proofs and reclassifies the original rows.
It recomputes viable retention and residual exclusions from the original labels.
It checks every explicit protected row.
Validation makes no design-model calls.

Invalid domains, expansion, or lost protected evidence return an input error.
An unavailable containment proof retains the input geometry and reports its exact status.
The coordinator never accepts that proposed geometry.
Original callback failures propagate with their original shared error variant and message.

## Work and completion evidence

`ComponentStrategyWork` counts observed native passes, proposals, trial/final applications, queries,
classification rows, measure requests, containment requests, and ranking callback calls.
These counters describe coordinator work.
They do not claim to measure a callback's private algorithm.
Provider operations retain unknown observations instead of assigning zero internal work.

`ComponentExternalWork` separately stores optional reported pass, construction, completion, and provider facts.
`None` means unavailable.
When a pass cap applies, the whole trimmer must report passes and completion.
When a construction cap applies, it must report its construction count.
Reported pass counts must obey the configured pass cap.
Callbacks must honor controls before their own internal work.
The coordinator cannot inspect arbitrary captured code.

`ComponentStrategyWork` holds simple counts of passes, proposals, region constructions, measures, containment proofs, and ranker calls.
These counts are metadata. No count stops the search, because logical design budgets are the only caps of a run.
An unavailable proposal is dropped, and `unavailable` keeps its status in encounter order.
A rank-deficient hull trial is rejected instead. It adds no status to `unavailable`, and the trim result counts it in `rank_deficient_trials`.
Opaque provider work stays in the separate optional provider observations.
