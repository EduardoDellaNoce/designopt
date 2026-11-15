//! Opt-in parallel loops of the application studies, with progress blocks in item order.
//!
//! Behavior: [`map_with_progress`] applies one fallible function to the work items `0..count` and
//! returns the outputs in item order. Each call receives a progress sink for its lines.
//! - With one worker, the items run on the calling thread in item order, and each line reaches the
//!   progress callback of the caller as it occurs. This is the plain serial loop.
//! - With more workers, scoped threads take the items in increasing order. Each item keeps its lines,
//!   its progress block. The calling thread passes the block of an item to the progress callback when
//!   that item and every earlier item have finished. The blocks keep the item order and the text of the
//!   serial loop; only the time at which a line appears changes.
//!
//! A failed item stops the loop at that item. Its block reaches the callback, no worker takes a new
//! item, and the function returns the error of the item with the lowest index, as the serial loop does.
//! Items after it can still finish on other threads; their outputs and blocks are dropped.
//!
//! Theory: the outputs do not depend on the worker count when each item depends only on its own
//! inputs. This property is called determinism under scheduling. An item that draws random numbers
//! therefore needs its own stream (`designopt_core::parallel::item_stream`). The function
//! `designopt_core::parallel::map_ordered` returns only after the last item. This loop hands each
//! finished block to the calling thread at once through a channel, so a long study reports its
//! progress while it runs. The progress callback runs only on the calling thread.
//! Wall-clock times that an item measures include the time that it waits for a processor, so with
//! several workers they no longer measure one item alone.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;

use designopt_core::Result;
use designopt_core::parallel::WorkerCount;

/// Apply `work` to the items `0..count` and return the outputs in item order.
///
/// Inputs: `workers`, the largest number of threads; `count`, the number of items; `work`, which
/// receives the item index and a progress sink; and `progress`, the callback of the caller.
/// Output: one value per item, at the index of its item, or the error of the first failed item.
/// With one worker or at most one item, the items run on the calling thread in item order, and
/// every line reaches `progress` as it occurs. With more workers, see the module documentation.
pub fn map_with_progress<R, W>(
    workers: WorkerCount,
    count: usize,
    work: W,
    progress: &mut dyn FnMut(&str),
) -> Result<Vec<R>>
where
    R: Send,
    W: Fn(usize, &mut dyn FnMut(&str)) -> Result<R> + Sync,
{
    let threads = workers.get().min(count);
    if threads <= 1 {
        // The serial loop: item order on the calling thread, stop at the first error.
        return (0..count)
            .map(|index| work(index, &mut *progress))
            .collect();
    }

    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let (sender, receiver) = mpsc::channel::<(usize, Vec<String>, Result<R>)>();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let sender = sender.clone();
            let (next, stop, work) = (&next, &stop, &work);
            scope.spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let index = next.fetch_add(1, Ordering::AcqRel);
                    if index >= count {
                        break;
                    }
                    let mut block = Vec::new();
                    let output = work(index, &mut |line: &str| block.push(line.to_string()));
                    if output.is_err() {
                        stop.store(true, Ordering::Release);
                    }
                    // A closed channel means that the calling thread has stopped the loop.
                    if sender.send((index, block, output)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(sender);

        // The calling thread prints each block in item order as soon as all earlier items are done.
        let mut finished = BTreeMap::new();
        let mut outputs = Vec::with_capacity(count);
        for (index, block, output) in receiver {
            finished.insert(index, (block, output));
            while let Some((block, output)) = finished.remove(&outputs.len()) {
                for line in &block {
                    progress(line);
                }
                match output {
                    Ok(value) => outputs.push(value),
                    Err(error) => {
                        stop.store(true, Ordering::Release);
                        return Err(error);
                    }
                }
            }
        }
        // Every worker has ended. A worker that panicked sent no output; the scope then
        // re-raises its panic when it joins the threads, so this value is never returned.
        Ok(outputs)
    })
}
