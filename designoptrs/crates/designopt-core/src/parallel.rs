//! Opt-in parallel loops over independent work items.
//!
//! Behavior: [`map_ordered`] and [`try_map_ordered`] apply one function to every item of a slice.
//! They return the outputs in input order. With one worker, every item runs on the calling
//! thread in input order, exactly as a plain loop does. With more workers, scoped threads take
//! the items one at a time from a shared counter.
//!
//! Theory: the outputs do not depend on the worker count when each item depends only on its own
//! input. The functions keep each output at the position of its input, so a caller that reduces
//! the outputs in input order (sums, minima, first errors) gets the same values as a serial loop.
//! This property is called determinism under scheduling. A shared random stream breaks it,
//! because the order of draws then depends on the schedule. A parallel caller of a random
//! method therefore needs one stream per item, for example from [`item_stream`].
//!
//! The functions use `std::thread::scope`, so a worker can borrow data of the caller.
//! A panic in a worker reaches the caller when the scope ends.
//! No thread pool lives between calls: each call starts and joins its own threads.
//! Starting a thread costs some tens of microseconds, so a parallel loop pays only when each
//! item takes clearly longer than that.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Number of threads that an opt-in parallel loop may use.
///
/// The default is one worker: every item runs on the calling thread in input order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkerCount(NonZeroUsize);

impl WorkerCount {
    /// One worker: the serial loop on the calling thread.
    pub const ONE: Self = Self(NonZeroUsize::MIN);

    /// Returns a worker count, or `None` for zero.
    ///
    /// Input: `count`, the number of threads, at least one.
    /// Output: the worker count, or `None` when `count` is zero.
    pub fn new(count: usize) -> Option<Self> {
        NonZeroUsize::new(count).map(Self)
    }

    /// Returns the number of threads that the operating system reports as available.
    ///
    /// Output: `std::thread::available_parallelism`, or one worker when the system
    /// does not report a value.
    pub fn available() -> Self {
        std::thread::available_parallelism().map_or(Self::ONE, Self)
    }

    /// Returns the number of threads.
    pub fn get(self) -> usize {
        self.0.get()
    }

    /// Returns `true` for one worker, which runs the serial loop.
    pub fn is_serial(self) -> bool {
        self.0.get() == 1
    }
}

impl Default for WorkerCount {
    fn default() -> Self {
        Self::ONE
    }
}

/// Applies `work` to every item and returns the outputs in input order.
///
/// Inputs: `workers`, the largest number of threads; `items`, the work items; and `work`,
/// which receives the index and the item. Output: one value per item, at the index of its item.
/// With one worker or at most one item, the items run on the calling thread in input order.
/// The number of threads is at most the number of items.
pub fn map_ordered<T, R, F>(workers: WorkerCount, items: &[T], work: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    match try_map_ordered(workers, items, |index, item| {
        Ok::<R, std::convert::Infallible>(work(index, item))
    }) {
        Ok(outputs) => outputs,
        Err(never) => match never {},
    }
}

/// Applies a fallible `work` to every item and returns the outputs in input order.
///
/// Inputs: as for [`map_ordered`]. Output: all outputs in input order, or the error of the
/// item with the lowest index that fails.
///
/// The returned error is the same error that a serial loop returns, which stops at its first
/// failure. Workers take indices in increasing order and finish every item that they take.
/// After a failure, no worker takes a new item. Every item below the failed index was therefore
/// taken and finished, so the lowest failed index among the finished items is the first failure
/// of the serial order. Items above that index can run before the stop takes effect; their
/// outputs are dropped. A caller that counts work inside `work` can therefore count more items
/// than a serial loop does when an item fails.
pub fn try_map_ordered<T, R, E, F>(workers: WorkerCount, items: &[T], work: F) -> Result<Vec<R>, E>
where
    T: Sync,
    R: Send,
    E: Send,
    F: Fn(usize, &T) -> Result<R, E> + Sync,
{
    let threads = workers.get().min(items.len());
    if threads <= 1 {
        // The serial loop: input order on the calling thread, stop at the first error.
        return items
            .iter()
            .enumerate()
            .map(|(index, item)| work(index, item))
            .collect();
    }

    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let finished: Mutex<Vec<(usize, Result<R, E>)>> = Mutex::new(Vec::with_capacity(items.len()));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut local = Vec::new();
                while !stop.load(Ordering::Acquire) {
                    let index = next.fetch_add(1, Ordering::AcqRel);
                    let Some(item) = items.get(index) else {
                        break;
                    };
                    let output = work(index, item);
                    if output.is_err() {
                        stop.store(true, Ordering::Release);
                    }
                    local.push((index, output));
                }
                finished
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .append(&mut local);
            });
        }
    });

    // Restore the input order, then return the first failure of that order.
    let mut finished = finished
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    finished.sort_unstable_by_key(|(index, _)| *index);
    let mut outputs = Vec::with_capacity(items.len());
    for (_, output) in finished {
        outputs.push(output?);
    }
    debug_assert_eq!(outputs.len(), items.len());
    Ok(outputs)
}

/// Returns an independent random stream for one work item.
///
/// Inputs: `seed`, the seed of the whole run, and `item`, the index of the work item.
/// Output: a ChaCha8 generator seeded with `seed` whose stream number is `item`.
///
/// ChaCha8 keeps a 64-bit stream number next to its seed. Generators with the same seed and
/// different stream numbers produce unrelated sequences, so a parallel loop gets one fixed
/// sequence per item, whatever the schedule. The sequence of item zero is the sequence of
/// `ChaCha8Rng::seed_from_u64(seed)`.
pub fn item_stream(seed: u64, item: u64) -> ChaCha8Rng {
    let mut stream = ChaCha8Rng::seed_from_u64(seed);
    stream.set_stream(item);
    stream
}
