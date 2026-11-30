//! Opt-in parallel loops of the application studies, with progress blocks in item order.
//!
//! Behavior: [`for_each_with_progress`] applies one fallible function to the work items `0..count`.
//! Each call receives a progress sink for its lines. The caller receives the events of the loop
//! through one callback: the lines of each item, then the output of that item.
//! - With one worker, the items run on the calling thread in item order, and each line reaches the
//!   callback of the caller as it occurs. This is the plain serial loop.
//! - With more workers, scoped threads take the items in increasing order. Each item keeps its lines,
//!   its progress block. The calling thread passes the block and then the output of an item to the
//!   callback when that item and every earlier item have finished. The events keep the item order and
//!   the text of the serial loop; only the time at which they occur changes.
//!
//! [`map_with_progress`] is the same loop for an infallible line callback. It returns the outputs in
//! item order.
//!
//! The loop stops at the first error in item order: an error of an item, or an error of the callback.
//! The events up to that error reach the callback, no worker takes a new item, and the function returns
//! that error, as the serial loop does. Items after it can still run on other threads; their outputs and
//! blocks are dropped. After a callback error, the sinks of the running items fail, so an item that
//! stops on a failed sink ends early.
//!
//! Theory: the outputs do not depend on the worker count when each item depends only on its own
//! inputs. This property is called determinism under scheduling. An item that draws random numbers
//! therefore needs its own stream (`designopt_core::parallel::item_stream`). The function
//! `designopt_core::parallel::map_ordered` returns only after the last item. This loop hands each
//! finished block to the calling thread at once through a channel, so a long study reports its
//! progress while it runs. The callback of the caller runs only on the calling thread.
//! Wall-clock times that an item measures include the time that it waits for a processor, so with
//! several workers they no longer measure one item alone.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignOptError, Result};

/// One event of [`for_each_with_progress`], in item order.
#[derive(Debug)]
pub enum ProgressEvent<'a, R> {
    /// One progress line of the current item.
    Line(&'a str),
    /// The output of the item with this index. Every line of the item came before it.
    Finished(usize, R),
}

/// Apply `work` to the items `0..count` and pass the lines and outputs to `events` in item order.
///
/// Inputs: `workers`, the largest number of threads; `count`, the number of items; `work`, which
/// receives the item index and a progress sink; and `events`, the callback of the caller.
/// Output: nothing, or the first error in item order, of an item or of `events`.
/// With one worker or at most one item, the items run on the calling thread in item order, and
/// every line reaches `events` as it occurs. With more workers, see the module documentation.
/// A sink fails only after the loop has stopped. An item should then return its error.
pub fn for_each_with_progress<R, W>(
    workers: WorkerCount,
    count: usize,
    work: W,
    events: &mut dyn FnMut(ProgressEvent<'_, R>) -> Result<()>,
) -> Result<()>
where
    R: Send,
    W: Fn(usize, &mut dyn FnMut(&str) -> Result<()>) -> Result<R> + Sync,
{
    let threads = workers.get().min(count);
    if threads <= 1 {
        // The serial loop: item order on the calling thread, stop at the first error.
        for index in 0..count {
            let output = work(index, &mut |line| events(ProgressEvent::Line(line)))?;
            events(ProgressEvent::Finished(index, output))?;
        }
        return Ok(());
    }

    let next = AtomicUsize::new(0);
    // No worker takes a new item after an error.
    let stop = AtomicBool::new(false);
    // The calling thread has returned an error: the sinks of the running items fail.
    let cancelled = AtomicBool::new(false);
    let (sender, receiver) = mpsc::channel::<(usize, Vec<String>, Result<R>)>();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let sender = sender.clone();
            let (next, stop, cancelled, work) = (&next, &stop, &cancelled, &work);
            scope.spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let index = next.fetch_add(1, Ordering::AcqRel);
                    if index >= count {
                        break;
                    }
                    let mut block = Vec::new();
                    let output = work(index, &mut |line: &str| {
                        if cancelled.load(Ordering::Acquire) {
                            return Err(DesignOptError::Evaluation(
                                "the parallel loop has stopped".into(),
                            ));
                        }
                        block.push(line.to_string());
                        Ok(())
                    });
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

        // The calling thread replays each block in item order as soon as all earlier items are done.
        let mut finished = BTreeMap::new();
        let mut replayed = 0;
        for (index, block, output) in receiver {
            finished.insert(index, (block, output));
            while let Some((block, output)) = finished.remove(&replayed) {
                if let Err(error) = replay(replayed, &block, output, events) {
                    stop.store(true, Ordering::Release);
                    cancelled.store(true, Ordering::Release);
                    return Err(error);
                }
                replayed += 1;
            }
        }
        // Every worker has ended. A worker that panicked sent no output; the scope then
        // re-raises its panic when it joins the threads, so this value is never returned.
        Ok(())
    })
}

/// Pass the lines and then the output of one finished item to `events`, as the serial loop does.
/// Return the error of the item or the first error of `events`.
fn replay<R>(
    index: usize,
    block: &[String],
    output: Result<R>,
    events: &mut dyn FnMut(ProgressEvent<'_, R>) -> Result<()>,
) -> Result<()> {
    for line in block {
        events(ProgressEvent::Line(line))?;
    }
    events(ProgressEvent::Finished(index, output?))
}

/// Apply `work` to the items `0..count` and return the outputs in item order.
///
/// Inputs: `workers`, the largest number of threads; `count`, the number of items; `work`, which
/// receives the item index and a progress sink; and `progress`, the callback of the caller.
/// Output: one value per item, at the index of its item, or the error of the first failed item.
/// This is [`for_each_with_progress`] with a line callback that cannot fail, so the loop stops
/// only at the error of an item.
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
    let mut outputs = Vec::with_capacity(count);
    for_each_with_progress(
        workers,
        count,
        // The sink fails only after the loop has stopped, and the loop then drops the line anyway.
        |index, sink| work(index, &mut |line| sink(line).unwrap_or(())),
        &mut |event| {
            match event {
                ProgressEvent::Line(line) => progress(line),
                ProgressEvent::Finished(_, output) => outputs.push(output),
            }
            Ok(())
        },
    )?;
    Ok(outputs)
}
