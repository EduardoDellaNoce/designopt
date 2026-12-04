# designopt-sso

`designopt-sso` finds solution spaces: regions of designs that all meet their requirements.
A point optimum usually sits on a requirement boundary, so a small deviation makes it bad.
A solution space gives each variable a range of good values instead. This range gives design freedom,
and it lets teams work on separate variables in parallel.
The crate grows and trims boxes and component regions from sampled evidence, and it keeps that evidence for inspection.

## Install

```shell
cargo add designopt-sso designopt-core ndarray@0.17 rand@0.9 rand_chacha@0.9
```

## Find a solution space

Requirements are deficits that must be nonpositive (see [`designopt-core`](../designopt-core/README.md#requirement-deficits)).
`optimize_box_seeded` grows a box from an initial design and trims bad samples out of it.
`estimate_solution_space_purity` then checks the box with new, independent samples.

```rust
use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_sso::{BoxSsoOptions, PurityRegion, estimate_solution_space_purity, optimize_box_seeded};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() -> Result<()> {
    let domain = DesignBox::new(array![0.0, 0.0], array![2.0, 2.0])?;
    let initial = DesignBox::new(array![1.0, 1.0], array![1.0, 1.0])?;
    // x1 * x2 >= 0.5 and x1^2 + x2^2 <= 3, written as deficits.
    let mut evaluator = |x: ArrayView2<'_, f64>| {
        let mut deficits = Array2::zeros((x.nrows(), 2));
        for (row, design) in x.rows().into_iter().enumerate() {
            deficits[[row, 0]] = 0.5 - design[0] * design[1];
            deficits[[row, 1]] = design[0].powi(2) + design[1].powi(2) - 3.0;
        }
        DesignEvaluation::new(deficits, Array2::zeros((x.nrows(), 0)))
    };
    let result = optimize_box_seeded(&mut evaluator, &initial, &domain, &BoxSsoOptions::default(), 5)?;
    let found = &result.candidate_box;
    println!("{:?}: {:.2} to {:.2}", result.termination_reason, found.lower(), found.upper());

    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let check = estimate_solution_space_purity(&mut evaluator, PurityRegion::Box(found), 1000, &mut rng)?;
    if let Some(estimate) = check {
        println!("95% purity interval: {:?}", estimate.purity_interval);
    }
    Ok(())
}
```

The box comes from finite samples, so its sampled purity is evidence, not proof.
Read `termination_reason` and `termination_reasons` before you use the box: an iteration or evaluation limit is not convergence.

## Concepts

- Each sampled design is labeled good (all performance requirements met) and physically feasible
  (all physical feasibility requirements met).
  `RequirementSpace` combines these labels into acceptable designs, which a region may contain,
  and useful designs, which a region should keep. The default `Omega2` accepts good designs
  and treats physically feasible designs as useful.
- Exploration grows the region, samples it, and trims the bad samples out. Consolidation samples and trims without growth.
- Trimming is a greedy search for the face cuts that keep the largest measure. The default measure is
  the volume times the useful fraction of the contained samples. Weighted volume and minimum length are alternatives.

## Capabilities

| Capability | Entry points | When to use it |
| --- | --- | --- |
| Box solution spaces | `optimize_box`, `optimize_box_seeded`, `optimize_box_with` | One independent range per variable. The simplest result to communicate and to use. |
| Component solution spaces | `components::optimize_components` | Variables that interact within groups: each group gets a box, convex hull, planar, or corner region. |
| Independent purity check | `estimate_solution_space_purity` | Confirm a result with new samples and a 95 percent Wilson interval. |
| Trimming and leanness | `trim_box`, `make_box_lean`, `components::trim_components` | Run the trimming step alone on your own samples. |
| Composite evaluators | `evaluation::MultiFidelityEvaluator`, `evaluation::CompensationEvaluator` | Multi-fidelity: an approximate model evaluates every design, and a detailed model replaces selected rows. Compensation: for each A-space design, search the B-space (late-decision variables) for an acceptable design. |
| Product families | `family::optimize_product_family`, `family::optimize_box_product_family_exhaustive` | Several products that share components: search which variables they can share. |
| Batch studies | `batch::run_batch`, `batch::prepare_box_batch_cases` | Many runs from a table of cases, for option comparisons and replicates. |

Each run keeps its counts, termination facts, and timings. With a `ChaCha8Rng` generator, it also keeps
the generator state before its first draw, so a clone of `initial_rng_state` repeats the run. `retain_history` adds per-iteration records.
Progress callbacks see every iteration, and the runs write progress records through the [`log`](https://docs.rs/log) facade.

The API documentation (`cargo doc -p designopt-sso --open`, or [docs.rs](https://docs.rs/designopt-sso))
holds each algorithm, option, default, and result field.

## Learn more

- [DesignOptRs examples](../../examples/README.md): `tutorial_02_box_solution_space`, `tutorial_05_compensation`,
  `tutorial_07_batch_analysis`, `tutorial_08_requirement_spaces`, `tutorial_09_component_solution_space`,
  and the `product_family_*` lessons.
- [`designopt-regions`](../designopt-regions/README.md) provides the component region geometry.
- [CONTRIBUTING.md](../../CONTRIBUTING.md) explains the local tests.
