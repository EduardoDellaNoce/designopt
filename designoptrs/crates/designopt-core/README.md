# designopt-core

`designopt-core` holds the numerical building blocks that every other DesignOptRs crate uses:
design boxes, requirement deficits, model mappings, sampling, finite differences, geometry, and distances.
Use it directly when you build your own design study, or read it to learn Rust through real numerical code.
It is plain Rust on `ndarray` and `f64`, with no Python or sibling-crate dependency.

## Install

```shell
cargo add designopt-core ndarray@0.17 rand@0.9 rand_chacha@0.9
```

## Label sampled designs

Sample a box, convert one response to requirement deficits, and label each design good or bad:

```rust
use designopt_core::{
    DeficitConversionPolicy, DesignBox, Result, measure_to_deficit, sample_latin_hypercube, score_deficits,
};
use ndarray::{Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() -> Result<()> {
    let domain = DesignBox::new(array![0.0, 0.0], array![2.0, 2.0])?;
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let designs = sample_latin_hypercube(&domain, 8, &mut rng)?; // one design per row
    let responses = designs.sum_axis(Axis(1)).insert_axis(Axis(1)); // x1 + x2
    let policy = DeficitConversionPolicy { upper_limit: Some(array![2.0]), ..Default::default() };
    let (deficits, _factors) = measure_to_deficit(responses.view(), &policy)?;
    let (good, scores) = score_deficits(deficits.view(), None)?;
    println!("good: {good}\nscores: {scores}");
    Ok(())
}
```

For a sequence you can extend, use `halton_sample` or `sobol_sample`.
Start the next block at the number of points already drawn. Keep the same scrambling settings.
For balanced Sobol blocks, start at zero and double the total sample count at each extension.
The [Joe–Kuo license](src/_sobol/LICENSE.txt) covers the embedded Sobol direction numbers.

## Requirement deficits

Every solver in DesignOptRs judges a design through signed requirement deficits, one per requirement:

- A nonpositive deficit satisfies the requirement. A positive deficit violates it.
- Negative infinity disables a requirement. Positive infinity marks a design that the model rejected.
- A design is good when every deficit is nonpositive. Labels depend only on these signs.
  Scores only rank designs: nonpositive for good designs, positive for bad designs.

`measure_to_deficit` turns physical responses and their lower and upper limits into deficits.
Its normalization factors make requirements with different units comparable.

## Capabilities

| Capability | Entry points | When to use it |
| --- | --- | --- |
| Domains and models | `DesignBox`, `DesignEvaluation`, `DesignEvaluator` | The box and the model contract that every solver takes. A closure is an evaluator. |
| Deficits and labels | `measure_to_deficit`, `PreparedDeficitConversion`, `score_deficits`, `score_deficits_with_policy` | Turn responses into deficits, labels, and ranking scores. Prepare once for repeated batches. |
| Model mappings | `MappedDesignEvaluator`, `FixedVariableMapping`, `CallableMapping`, `SurrogateMapping` | Connect a system model to its requirements, fix some variables, or put a surrogate in its place. |
| Functional variables | `ContinuousVariableMapping`, `InterpolationCurve` | Optimize a curve through its node values. |
| Uniform and space-filling samples | `sample_box`, `sample_latin_hypercube_with_options`, `sample_full_factorial` | Independent draws; Latin hypercubes for even coverage with few rows; full grids for small dimensions. |
| Samples inside a region | `sample_box_region`, `sample_hit_and_run` | Rejection sampling for a moderate acceptance rate; hit-and-run when acceptance is tiny. Hit-and-run rows form a correlated chain. |
| Derivatives | `differentiate`, `differentiate_stencil`, `gradient_from_function_values` | Bound-aware finite differences; custom stencils and grouped outputs; reuse of stored model values. |
| Ordinary differential equations | `integrate_ode_runge_kutta` | Fixed-step explicit Runge-Kutta methods. There is no error control, so choose the time grid. |
| Signals | `filter_first_order`, `derivative_with_low_pass_filter`, `spencer_smoothing`, `signal_derivative` | Filter or differentiate measured time series. |
| Geometry and distances | `box_measure`, `Ellipsoid`, `compute_affine_rank`, `PreparedDistanceMetric`, `pairwise_distances` | Measures of boxes and ellipsoids, rank tests, and nine distance metrics with checked parameters. |
| Sample selection | `boundary_samples`, `select_max_distance`, `sort_min_distance`, `region_limit_line_search` | Find designs near a class boundary, spread a selection, or order points into a short path. |
| Classification metrics | `confusion_matrix`, `classification_metrics` | Accuracy, precision, recall, and Matthews correlation of predicted labels. |
| Utilities | `parallel`, `choice_names`, `format_general`, `sha256_hex`, `rename_staged` | Opt-in worker threads with serial results, choice-name matching, `%g` number text, SHA-256 digests, and staged file output. |

Latin hypercube options add orthogonal-array strength two, candidate ranking by maximin distance or correlation,
discrepancy-reducing column swaps, and modified Lloyd relaxation.
Swaps keep the Latin strata. Lloyd relaxation evens out spacing but can remove the strata.

The API documentation (`cargo doc -p designopt-core --open`, or [docs.rs](https://docs.rs/designopt-core))
states the domain, defaults, errors, and result fields of each item.

## Rust Basics Teaching path

The source carries Rust Basics Teaching (RBT) comments. Search for `// RBT-` to find them.
They explain Rust language mechanisms at real uses in this crate. Follow the numbered order, not the file order.
[The Rust Programming Language](https://doc.rust-lang.org/book/) gives the broader explanations.
Ordinary `//` comments teach the language. `///` and `//!` comments document the API.

### Values and owned data

| Stop | Symbol and source | Language focus |
| --- | --- | --- |
| RBT-01 | [lib.rs](src/lib.rs): `pub use ndarray;` and `mod typed_mapping;` | Workspace, crate, module, `use`, reexport, paths |
| RBT-02 | [lib.rs](src/lib.rs): `DesignOptError` and `Result<T>` | Enum, `String`, `Result`, type alias, attributes, derive, macros |
| RBT-03 | [lib.rs](src/lib.rs): `DesignBox` and `DesignBox::new` | Struct, `impl`, `Self`, ownership, move, return expression |
| RBT-04 | [lib.rs](src/lib.rs): `DesignBox::lower` and `DesignBox::contains` | Shared borrow, reference lifetime, ndarray view, indexing |
| RBT-05 | [lib.rs](src/lib.rs): `DesignBox::grow` | `let`, mutability, `Clone`, `Copy`, `for`, ranges, `if` expression |
| RBT-06 | [lib.rs](src/lib.rs): `DesignEvaluation::new` | Iterators, `any`, closures, `zip`, `enumerate`, patterns |

### Samples and reusable model interfaces

| Stop | Symbol and source | Language focus |
| --- | --- | --- |
| RBT-07 | [sampling.rs](src/sampling.rs): `sample_latin_hypercube` | `?`, `Vec`, `collect`, exclusive borrow, numeric casts |
| RBT-08 | [sampling.rs](src/sampling.rs): `SamplingResult`, `SamplingHistory` | `Option` for optional evidence |
| RBT-09 | [conversion.rs](src/conversion.rs): `expand` | `match`, pattern guards, wildcards |
| RBT-10 | [lib.rs](src/lib.rs): `DesignEvaluator` and `impl<F> DesignEvaluator for F` | Trait, generic implementation, `where` bounds, `FnMut`, static dispatch |
| RBT-11 | [scoring_policy.rs](src/scoring_policy.rs): `score_deficits_with_callbacks` | Trait object, dynamic dispatch |
| RBT-12 | [typed_mapping.rs](src/typed_mapping.rs): `FeasibilityFunction` and `CallableMapping` | Higher-ranked lifetime bound, stored callback, `Box`, `'static` bound |

### A prepared setting and an optimized kernel

| Stop | Symbol and source | Language focus |
| --- | --- | --- |
| RBT-13 | [conversion.rs](src/conversion.rs): `PreparedDeficitConversion::prepare` | Shadowing, borrowed setting into owned data |
| RBT-14 | [distance.rs](src/distance.rs): `domain_unscaled_sum` | Slice, fixed array, const generic argument, tuple destructuring (optional on a first pass) |

### Tests and compile-time choices

- RBT-15: read `box_boundaries_fixed_coordinates_and_extreme_sampling` and then
  `mutable_evaluator_preserves_rows_and_validates_deficits` in [shared_contract.rs](tests/shared_contract.rs).
  Each file in `tests` compiles as a separate crate that calls the public interface.
  `#[test]` marks a test. `unwrap()` and `expect("reason")` panic on `Err`, which fails the test.
- RBT-16: read `#[cfg(test)]` in [distance_matrices.rs](src/distance_matrices.rs). It compiles the next module
  only in test builds. The [Python crate root](../designopt-python/src/lib.rs) uses `#[cfg(feature = "python")]`,
  which its [Cargo manifest](../designopt-python/Cargo.toml) declares. Cargo features select compiled code.
  A runtime `if` does not remove code from compilation.

### Apply the same mechanisms

- [BottomUpMapping](src/mapping.rs) uses the trait and closure pattern of RBT-10.
- [FunctionalCurve](src/functional_factory.rs) uses the stored callback and lifetime pattern of RBT-12.
- [StencilEvaluationAdapter](src/stencil_differentiation.rs) borrows a model through the trait object of RBT-11.

Then read the [operation bridge](../designopt-bridge/README.md), the [C++ guide](../../cpp/README.md),
and the [Julia guide](../../julia/DesignOptRsWrapper/README.md).

## Learn more

- [DesignOptRs examples](../../examples/README.md): `sampling_methods`, `signal_filtering`, and `runge_kutta_oscillator`
  use this crate directly.
- [CONTRIBUTING.md](../../CONTRIBUTING.md) explains the local tests.
