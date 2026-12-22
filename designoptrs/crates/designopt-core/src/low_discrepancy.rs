//! Low-discrepancy sequences in a design box.
//!
//! The fraction of points in a sub-box approximates its fraction of the volume.
//! Rows are dependent, even after scrambling. Filtering or thinning can destroy the balance.
//!
//! - [Halton](halton_sample) reverses the digits of each row index across the radix point
//!   (the radical inverse). Each free coordinate uses a different prime base. Large bases
//!   can produce stripes in short samples. To break these patterns, digit scrambling
//!   permutes the digits independently for each base and position. All rows share each
//!   permutation (Owen, 2017, *A randomized Halton algorithm in R*).
//! - [Sobol](sobol_sample) combines binary fractions called direction numbers by bitwise
//!   exclusive OR. Each set bit in the Gray code of the row index selects a direction.
//!   Consecutive codes differ by one bit, so a single direction updates the point.
//!   The Joe-Kuo direction numbers favor earlier coordinates. Linear matrix scrambling
//!   mixes each fractional bit with random earlier bits. A digital shift then adds
//!   random bits by exclusive OR. These operations preserve the balance of aligned blocks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::Array2;
use rand::{Rng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

use crate::sampling::validate_size;
use crate::{DesignBox, DesignOptError, Result};

// Every binary fraction with at most 53 bits is exactly representable in f64.
const BITS: usize = 53;
const SEQUENCE_SIZE: u64 = 1 << BITS;
const JOE_KUO: &str = include_str!("_sobol/new-joe-kuo-6.21201");

/// Select a block of a [Halton](halton_sample) or [Sobol](sobol_sample) sequence.
///
/// To extend a scrambled sequence, initialize the generator with the original seed
/// and advance `start_index` by the number of rows already drawn.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct LowDiscrepancyOptions {
    /// First row index. The default is zero, the lower bound before scrambling.
    /// The sum of this index and the requested row count must not exceed `2^53`.
    pub start_index: u64,
    /// Apply the sequence's random scrambling. The default is false and consumes no random draws.
    pub scramble: bool,
}

impl LowDiscrepancyOptions {
    /// Require an addressable output and a representable index range, even for an empty block.
    fn validate(&self, n_sample: usize, dimension: usize) -> Result<()> {
        if self
            .start_index
            .checked_add(n_sample as u64)
            .is_none_or(|end| end > SEQUENCE_SIZE)
        {
            return Err(DesignOptError::InvalidInput(
                "start_index + n_sample must be at most 2**53".into(),
            ));
        }
        validate_size(n_sample, dimension)
    }
}

/// Map `n_sample` consecutive Halton points into `design_box`, one point per row.
///
/// Only free coordinates receive bases. In base `b`, a block of `b^k` consecutive rows visits
/// each of the `b^k` equal unit intervals once in exact arithmetic. Rounding can move a point
/// onto an interval boundary. Zero rows retain the width of the box.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for an index range outside [`LowDiscrepancyOptions`]
/// or a matrix too large to address.
pub fn halton_sample(
    design_box: &DesignBox,
    n_sample: usize,
    rng: &mut impl Rng,
    options: &LowDiscrepancyOptions,
) -> Result<Array2<f64>> {
    options.validate(n_sample, design_box.dimension())?;
    let mut samples = Array2::zeros((n_sample, design_box.dimension()));
    if n_sample == 0 {
        return Ok(samples);
    }

    let mut primes: Vec<u64> = Vec::new();
    let mut base = 2_u64;
    for (column, mut values) in samples.columns_mut().into_iter().enumerate() {
        let lower = design_box.lower()[column];
        if lower == design_box.upper()[column] {
            values.fill(lower);
            continue;
        }
        // Every composite number has a prime divisor at most as large as its square root.
        while primes
            .iter()
            .take_while(|&&p| p <= base / p)
            .any(|&p| base.is_multiple_of(p))
        {
            base += 1;
        }
        primes.push(base);

        // A permutation may move a zero. Include all trailing zeros down to f64 precision
        // so the same scramble applies to any block selected by the caller.
        let resolution = if options.scramble {
            SEQUENCE_SIZE
        } else {
            options.start_index + n_sample as u64
        };
        let mut place = 1_u64;
        while place < resolution {
            let permutation = options.scramble.then(|| {
                let mut digits: Vec<_> = (0..base).collect();
                digits.shuffle(rng);
                digits
            });
            // The final denominator can exceed u64 for a large base.
            let denominator = place as f64 * base as f64;
            for (row, value) in values.iter_mut().enumerate() {
                let digit = ((options.start_index + row as u64) / place) % base;
                let digit = permutation
                    .as_ref()
                    .map_or(digit, |digits| digits[digit as usize]);
                *value += digit as f64 / denominator;
            }
            place = place.saturating_mul(base);
        }
        // A rounded sum in a nonbinary base can reach one.
        values.mapv_inplace(|unit: f64| {
            design_box.interpolate_coordinate(column, unit.min(1.0_f64.next_down()))
        });
        base += 1;
    }
    Ok(samples)
}

/// Generate the binary direction numbers of one Sobol coordinate as integers scaled by 2^53.
fn directions(row: Option<&str>, bits: usize) -> [u64; BITS] {
    let mut values = [0; BITS];
    let Some(row) = row else {
        // The first coordinate uses powers of one half and needs no polynomial.
        for (k, value) in values.iter_mut().take(bits).enumerate() {
            *value = 1 << (BITS - 1 - k);
        }
        return values;
    };
    // Each line of the embedded Joe-Kuo table gives the dimension, polynomial degree,
    // coefficient bits and initial numerators. The polynomial selects the earlier terms.
    let mut fields = row
        .split_ascii_whitespace()
        .skip(1)
        .map(|field| field.parse::<u64>().expect("Joe-Kuo integer"));
    let degree = fields.next().expect("Joe-Kuo degree") as usize;
    let coefficients = fields.next().expect("Joe-Kuo coefficients");
    for (k, numerator) in fields.take(bits).enumerate() {
        values[k] = numerator << (BITS - 1 - k);
    }
    for k in degree..bits {
        let oldest = values[k - degree];
        let mut value = oldest ^ (oldest >> degree);
        for lag in 1..degree {
            if coefficients & (1 << (degree - lag - 1)) != 0 {
                value ^= values[k - lag];
            }
        }
        values[k] = value;
    }
    values
}

/// Apply a random unit lower triangular binary matrix and return the digital shift.
fn scramble_directions(directions: &mut [u64], rng: &mut impl Rng) -> u64 {
    // Draw the full matrix per coordinate so that later coordinates use the same
    // scramble even when a longer block needs more directions.
    let columns: [u64; BITS] = std::array::from_fn(|k| {
        let bit = 1 << (BITS - 1 - k);
        bit | (rng.random::<u64>() & (bit - 1))
    });
    for direction in directions {
        let original = *direction;
        *direction = 0;
        for (k, column) in columns.iter().enumerate() {
            if original & (1 << (BITS - 1 - k)) != 0 {
                *direction ^= column;
            }
        }
    }
    rng.random::<u64>() & (SEQUENCE_SIZE - 1)
}

/// Map `n_sample` consecutive Sobol points into `design_box` in Gray code order.
///
/// Each row is one point. For balanced coverage, take `2^k` rows starting at a multiple
/// of `2^k`. Each free coordinate then visits every one of the `2^k` equal unit intervals
/// once. The bundled direction numbers use the D(6) criterion (Joe and Kuo, 2008).
/// Zero rows retain the width of the box.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for more than 21,201 free coordinates, an index range
/// outside [`LowDiscrepancyOptions`], or a matrix too large to address.
pub fn sobol_sample(
    design_box: &DesignBox,
    n_sample: usize,
    rng: &mut impl Rng,
    options: &LowDiscrepancyOptions,
) -> Result<Array2<f64>> {
    options.validate(n_sample, design_box.dimension())?;
    let free = design_box
        .lower()
        .iter()
        .zip(design_box.upper())
        .filter(|(low, high)| low != high)
        .count();
    if free > 21_201 {
        return Err(DesignOptError::InvalidInput(
            "Sobol sampling supports at most 21201 free coordinates".into(),
        ));
    }
    let mut samples = Array2::zeros((n_sample, design_box.dimension()));
    if n_sample == 0 {
        return Ok(samples);
    }
    let last = options.start_index + n_sample as u64 - 1;
    let bits = last.bit_width() as usize;
    let gray = options.start_index ^ (options.start_index >> 1);
    let mut rows = std::iter::once(None).chain(JOE_KUO.lines().skip(1).map(Some));
    for (column, mut values) in samples.columns_mut().into_iter().enumerate() {
        let lower = design_box.lower()[column];
        if lower == design_box.upper()[column] {
            values.fill(lower);
            continue;
        }
        let mut directions = directions(rows.next().expect("Joe-Kuo row"), bits);
        let mut point = if options.scramble {
            scramble_directions(&mut directions[..bits], rng)
        } else {
            0
        };
        // The starting Gray code selects the directions without visiting skipped points.
        for (k, direction) in directions.iter().take(bits).enumerate() {
            if gray & (1 << k) != 0 {
                point ^= direction;
            }
        }
        for (row, value) in values.iter_mut().enumerate() {
            if row > 0 {
                let index = options.start_index + row as u64;
                point ^= directions[index.trailing_zeros() as usize];
            }
            *value = design_box.interpolate_coordinate(column, point as f64 / SEQUENCE_SIZE as f64);
        }
    }
    Ok(samples)
}
