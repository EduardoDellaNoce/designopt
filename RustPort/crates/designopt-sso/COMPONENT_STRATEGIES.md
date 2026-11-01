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
It returns `ComponentStrategyOutcome` with the qualified trim and its separate work ledger.
A query cap can prevent initial membership validation.
Then `trimming` is `None`; the ledger records the exact work-limit signal.
The workflow keeps the previously accepted region product.
It does not invent membership labels for unqueried rows.
Qualified `component_measures` belong to the unchanged returned geometry.
The workflow reuses them and the attached evidence instead of repeating validation outside the query caps.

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
`ComponentTrimmingControls.options()` borrows the original pass, construction, measure, and geometry settings.
`limits()` borrows the original operation-wide query and membership-row limits.
Both accessors return immutable references.
The backing configuration fields are private.
Callbacks cannot replace those references, widen a cap, or reset a cumulative ledger.
Changing a local clone of either returned value does not change native controls.
Its `run_builtin` method invokes the native algorithm with the same rankers and shared work ledger.
Wrapping the built-in algorithm cannot reset its cumulative caps.
Every delegated pass checks the authoritative original pass cap retained by the shared tracker.
Construction, query, membership, measure, and geometry checks also retain their original controls.
Repeated delegation keeps consumed work and unresolved row reservations from every earlier call.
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
Reported counts must obey the configured limits.
Callbacks must honor controls before their own internal work.
The coordinator cannot inspect arbitrary captured code.

`ComponentStrategyLimits` adds optional operation-wide geometry-query and membership-row caps.
These caps include mandatory output validation.
Native row-cost accessors prepare exact costs without classifying rows or invoking providers.
The coordinator reserves those rows before each public classification-bearing operation.
Hull evidence attachment costs supplied rows plus fitted vertices. A pending hull costs the supplied rows.
Planar and corner updates classify final retained evidence rows once after pruning, anchors, and deduplication.
Empty-cut refresh uses that same preparation lifecycle.
Box refits use supplied labels and add no classification rows.
Mixed-label nonempty hull refits classify prior evidence against the fresh hull before merging it.
Their cost depends on retained labels. An all-inside hull refresh costs zero classifications.
Pending hull prior evidence includes its capped seed corners and attached evidence.
An empty-cut fitted hull attachment costs supplied rows plus vertices.
Planar and corner proposal masks cost supplied rows times the actual distinct nonzero directions.
An empty keep mask costs zero. Direction preparation performs no classification.
Native pending regions attach their first evidence under this same ledger before measured trimming.
Explicitly initialized envelopes retain their existing lifecycle.
Dynamic regions retain their separate provider admission path and optional private work observations.

`membership_admissions` distinguishes admitted internal work from observed completion.
Each record identifies its operation, admitted rows and calls, and optional completed rows and calls.
A rejected admission adds no record and performs no outer query or construction.
A successful wrapper confirms its complete known native classification cost.
A failed wrapper can hide whether an internal classifier ran.
Its completion fields remain `None`; the coordinator does not invent completed rows.
`membership_rows_reserved` retains that unresolved cost against the remaining row budget.
The budget includes these reservations plus `membership_evaluations`, which counts known returned rows.
When reservations remain, that counter alone is not an exact total of executed internal rows.
`classification_calls` counts direct calls entered and internal calls confirmed after successful wrappers.
An unavailable internal call count remains in the admission record instead of becoming an observed zero.

Measure requests receive the remaining row budget.
An exact measure can still run with zero available membership rows.
Generic sampled measures resolve optional evidence-derived counts and reserve possible fallback rows before entry.
Providers receive a concrete `Some(count)` request. Cached estimates add no observed classification rows or calls.
Successful exact measures release that reservation and report zero classified rows.
Failed measures retain the reservation when fallback classification could have occurred.
This conservative admission can stop later work earlier after an unavailable observation.
It protects the cap without asserting unobserved completion.
Opaque provider work stays in the separate optional provider observations.
Native reservations do not claim to measure a provider's private algorithm.
The existing per-operation geometry and measure limits also remain active.

A provider completion flag cannot override an observed cap or unavailable proof.
`CompletionUnavailable` identifies safe geometry without an external completion certificate.
The external evidence distinguishes explicitly incomplete searches from unknown completion.
Such output can preserve useful progress, but cannot certify convergence.
Native work remains available separately from unknown external work.
The workflow retains strategy work at result level even when iteration history is disabled.

## Callback errors and language bindings

`ComponentStrategyError::Callback` preserves an original `DesignOptError`.
`GeometryUnavailable` skips unavailable candidate geometry and records incomplete search evidence.
These signals are separate so a user error cannot silently become a search miss.
An empty or nonfinite rank remains an input error.
Handling an unavailable measure inside a callback cannot make that unavailable trial eligible again.

Native diagnostics and controls live only for the synchronous callback.
Language bindings must not retain borrowed native handles beyond that call.
Bindings can use owned request/reply generators to request a lazy measure or built-in delegation.
Each reply must belong to the current request and generator state.
Eager measure calculation changes work and failure behavior and does not implement this interface.

The focused fixtures are `tests/component_strategy_choices.rs`.
They test actual retained geometry and numerical signals.
They do not establish complete Python interface parity or continuous global optimality.

## Sample-based ranking diagnostics

`viable_volume()` lazily computes the retained viable rows' bounding-box volume times their fraction among rows inside that box.
It uses sample evidence and requires no candidate-region measure estimate.
Cut and pass diagnostics cache that calculation independently from geometric measure queries.
`ComponentTrimResult.viable_volume` and cut records retain this value when available.
Anchor preferences are soft: preserving candidates win when available, while other viable candidates remain eligible.
Explicit protected-row masks remain strict constraints.
