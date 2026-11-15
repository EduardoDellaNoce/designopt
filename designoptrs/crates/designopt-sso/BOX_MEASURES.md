# Native weighted box measures

Box measures rank candidate boxes during solution space optimization.
Both policies below match the formulas in the DesignOptPy `designoptpy.sso.box` module.
The Rust functions return checked `designopt_core::Result<f64>` values.
Neither measure certifies feasibility at unsampled designs.

## Public API

```rust
use designopt_core::{DesignBox, Result};
use designopt_sso::{box_measure_minimum_length_with_weights, box_measure_volume_with_weights};
use ndarray::array;

fn main() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![4.0, 9.0])?;
    let weights = array![0.5, 1.0];
    let volume = box_measure_volume_with_weights(&bounds, 0.25, weights.view())?;
    let minimum = box_measure_minimum_length_with_weights(&bounds, 0.25, weights.view())?;
    assert_eq!(volume, 4.5);
    assert_eq!(minimum, 8.0);
    Ok(())
}
```

Both functions take these arguments, in order:

1. `bounds: &DesignBox`, with finite ordered endpoints and at least one dimension.
2. `useful_fraction: f64`, with policy-specific handling below.
3. `weights: ndarray::ArrayView1<'_, f64>`, with one value or one value per dimension.

All weights must be finite and strictly positive.
A single weight repeats across every axis. This repetition is scalar broadcasting.
Empty and mismatched weight vectors return `InvalidInput`.
Weights are validated before any measure arithmetic, including for fixed-coordinate boxes.
No input is modified.

Existing `box_measure_volume(bounds, useful_fraction)` and
`box_measure_minimum_length(bounds, useful_fraction)` remain available.
They use a broadcast weight of one.
The reference-coordinate variant adds `box_measure_volume_with_reference(bounds, fraction, weights, reference)`.
Its reference box must match dimensions and have strictly positive widths.

## Weighted volume

For interval lengths `length_i = upper_i - lower_i`, return:

```text
useful_fraction * product(length_i.powf(weight_i))
```

The useful fraction must be finite and lie in `[0,1]`.
Validate it even when a fixed coordinate makes the volume zero.
With lengths `[4,9]`, weights `[0.5,1]`, and useful fraction `0.25`, the result is `0.25 * 2 * 9 = 4.5`.
Scalar weight two gives `0.25 * 16 * 81 = 324`.
The weights are exponents on individual lengths. They do not multiply the final volume.
Changing exponents changes the relative preference for expansion along each axis.

Any fixed coordinate gives a true zero product because every exponent is positive.
This zero takes precedence over other intervals with unsupported numerical magnitudes.
It avoids an artificial `0 * infinity` failure for a mathematically zero measure.

Volume delegates to the shared core `box_measure` implementation.
It splits widths into binary fractions and exponents before combining powers.
This preserves representable products when raw widths or intermediate products overflow.
The final result can be positive infinity on overflow or zero on underflow.
A zero useful fraction gives zero after option validation.
An unrepresentable weighted exponent remains a numerical error.
High-level ranking and adaptation require finite measures before using these results.

`box_measure_volume_with_reference` divides each width by its corresponding reference width before applying its power.
This expresses the result in reference-box coordinates and reduces dependence on physical units.
Reference widths must be positive. Optimizer growth handling treats a fixed domain axis separately as zero volume.

## Weighted minimum length

Return:

```text
min(length_i / weight_i)
```

With lengths `[4,9]` and weights `[0.5,1]`, the result is `min(8,9) = 8`.
Scalar weight two gives `min(2,4.5) = 2`.
Divisors rescale the interval lengths before selecting the minimum.
They therefore define the relative axis scales of this geometric policy.

The useful fraction is ignored entirely, as in Python.
NaN, infinity, and values outside `[0,1]` are accepted in this unused argument.
The previous native unweighted function validated this argument. That validation has been removed.
Invalid weights still return errors.

A fixed coordinate gives a true zero minimum.
For other intervals, calculate the endpoint difference before division when that difference is finite.
This preserves small differences between nearby endpoints.
If opposite-sign endpoints overflow during subtraction, divide each endpoint by the weight before subtracting.
For example, `[-f64::MAX, f64::MAX]` with weight two has a representable weighted length of `f64::MAX`.

An overflowing positive quotient cannot prevent another axis from supplying a smaller finite minimum.
If all weighted lengths overflow, return `Numerical`.
If a positive weighted length rounds to zero, return `Numerical` unless a fixed coordinate gives an actual zero.
This distinguishes an unrepresentable positive minimum from geometric collapse.

## Use during trimming

Capture weights in the existing custom measure callback:

```rust,ignore
let measure = |bounds: &DesignBox, fraction: Option<f64>| {
    box_measure_volume_with_weights(bounds, fraction.unwrap_or(1.0), weights.view())
};
```

Pass this closure to `trim_box_with_measure` or through `BoxSsoCallbacks.measure`.
These forms run on the calling thread, so they need `TrimOptions::workers` equal to one.
A closure that threads can share (`Fn + Sync`, such as this one) can go to `trim_box_with_sync_measure`,
which runs the anchored passes of Full mode on `workers` threads with the same result.
The callback receives `None` for a lean box without sample rows, because such a box gives no useful fraction.
The default workflow measure is then unweighted, and a custom measure decides what `None` means.
The normal workflow propagates measure errors.
Selecting a different measure can change cuts and final solution quality.
The default workflow still uses unweighted usefulness-scaled volume.

Copyright 2026 Eduardo Rodrigues Della Noce. SPDX-License-Identifier: MIT OR Apache-2.0.
