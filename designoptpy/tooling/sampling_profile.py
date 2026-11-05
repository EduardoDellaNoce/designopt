# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sample the main-thread Python stack and report where the wall time goes.

``run_all_tests.py --sample-profile PATH`` loads this module as a pytest plugin. A background
thread wakes about every 5 ms, reads the main-thread stack with ``sys._current_frames``, and
charges the wall time since its previous sample to that stack. This method is statistical
(sampling) profiling. It needs no trace hook, so it keeps working when a library replaces the
profile hook; its overhead depends on the workload. At the end of the session the plugin
writes a JSON (JavaScript Object Notation) report to ``PATH`` and prints the DesignOptPy
functions with the most time. ``python -m tooling.sampling_profile SCRIPT OUT.json`` profiles
one script, such as an example, in the same way.

The report keeps four totals per function and one per test:

- inclusive time: the function is anywhere on the stack.
- self time: the function is the innermost Python frame. Time inside C code that the frame
  called, such as a NumPy kernel, counts for that frame.
- owned time: the function is the innermost frame whose file lies in a ``src/designoptpy``
  source tree. Library time counts for the DesignOptPy function that called the library.
- library-owner pairs: the innermost frame together with the DesignOptPy function that owns it.
- test time: the sampled time while each test runs.

Limits: the sampler needs the global interpreter lock (GIL). The main thread gives the GIL to
a waiting thread at its next switch point. This point usually comes after the requested
interpreter switch interval (5 ms by default). It comes earlier when the main thread calls
code that releases the GIL, such as a file-system call. A sample is therefore taken late, and
the time since the previous sample counts for the stack at that point.

With the default interval, calls that release the GIL absorb the time of the Python code
before them. In one run, a file-status call absorbed the time of a convex-hull loop. While it
samples, the sampler therefore sets the switch interval to ``SWITCH_INTERVAL_SECONDS``
(0.1 ms). A waiting sample then usually needs about 0.1 ms instead of up to 5 ms. This
reduces the bias. It sets no deadline, because the operating system can still delay the
sampling thread.

The interval applies to every Python thread of the process. Threads of the profiled code
therefore also switch more often, which can change their contention and timing. The sampler
restores the former interval when the last running sampler stops.

A long C call that holds the GIL still delays the next sample. That sample charges the whole
gap to the stack that it sees, usually the caller of that C call. Recursion counts a function
once per sample. Other threads and child processes are not sampled. The totals describe cost;
they set no pass or fail limit. For exact call counts, use a deterministic profiler such as
``cProfile``, which adds a fixed cost to every call.
"""

from __future__ import annotations

import json
import runpy
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import FrameType
from typing import TypedDict

import pytest

INTERVAL_SECONDS = 0.005
SWITCH_INTERVAL_SECONDS = 0.0001
OWNED_FUNCTIONS_SHOWN = 10

# The switch interval is one setting of the interpreter. The first running sampler saves it,
# and the last one to stop restores it, also when samplers stop in another order.
_SWITCH_LOCK = threading.Lock()
_running_samplers = 0
_former_switch_interval = 0.0

type FunctionKey = tuple[str, int, str]
type ReportRow = dict[str, str | int | float]


class SamplingReport(TypedDict):
    """JSON-ready sampling report: totals, ranked function rows, pairs, and labels."""

    sampled_seconds: float
    samples: int
    interval_seconds: float
    owned: list[ReportRow]
    owned_by_file: list[ReportRow]
    self: list[ReportRow]
    pairs: list[ReportRow]
    inclusive: list[ReportRow]
    labels: list[ReportRow]


class StackSampler:
    """Charge sampled wall time to the functions on the main-thread stack until stopped.

    Attributes
    ----------
    inclusive, self_time, owned : dict
        Seconds per function key ``(file, first line, qualified name)`` (see the module
        docstring for the three totals).
    pairs : dict
        Seconds per ``(innermost function, owning DesignOptPy function)`` pair.
    by_label : dict
        Seconds per label, for example per running test.
    label : str
        Label that the next samples count for.
    total : float
        Sampled seconds.
    samples : int
        Number of samples.
    """

    def __init__(self) -> None:
        """Initialize empty wall-time totals and a stopped sampler for the main thread.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self.inclusive: dict[FunctionKey, float] = defaultdict(float)
        self.self_time: dict[FunctionKey, float] = defaultdict(float)
        self.owned: dict[FunctionKey, float] = defaultdict(float)
        self.pairs: dict[tuple[FunctionKey, FunctionKey], float] = defaultdict(float)
        self.by_label: dict[str, float] = defaultdict(float)
        self.label = "<outside tests>"
        self.total = 0.0
        self.samples = 0
        self._stop = threading.Event()
        # A started thread has an identifier, and the main thread is always started.
        self._main = threading.main_thread().ident or 0
        self._thread = threading.Thread(target=self._run, name="stack-sampler", daemon=True)
        self._running = False

    def start(self) -> None:
        """Shorten the interpreter switch interval and start the sampling thread.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        RuntimeError
            If this sampler was started before; a sampler runs once.
        """
        if self._thread.ident is not None:
            raise RuntimeError("a StackSampler can be started only once")
        _shorten_switch_interval()
        try:
            self._thread.start()
        except BaseException:
            _restore_switch_interval()
            raise
        self._running = True

    def stop(self) -> None:
        """Stop the sampling thread, wait until it ends, and release the switch interval.

        No explicit inputs.

        A sampler that is not running is left unchanged, so a second call does nothing.

        Returns
        -------
        None
            No return value.
        """
        if not self._running:
            return
        self._running = False
        self._stop.set()
        self._thread.join()
        _restore_switch_interval()

    def _run(self) -> None:
        """Take one sample per interval until :meth:`stop` is called.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        last = time.perf_counter()
        while not self._stop.wait(INTERVAL_SECONDS):
            frame = sys._current_frames().get(self._main)
            now = time.perf_counter()
            weight, last = now - last, now
            if frame is not None:
                self.charge(frame, weight)

    def charge(self, frame: FrameType, weight: float) -> None:
        """Add ``weight`` seconds to every total of the stack that ends in ``frame``.

        Parameters
        ----------
        frame : types.FrameType
            Innermost frame of the sampled stack.
        weight : float
            Wall time since the previous sample, in seconds.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Use a nonnegative finite weight in seconds. Inclusive totals count a recursive
        function once per sample. Self time belongs to the innermost frame. Owned time belongs
        to the first frame whose filename names a DesignOptPy source tree. These sampled wall
        times estimate cost; they do not count calls or qualify numerical accuracy.
        """
        self.total += weight
        self.samples += 1
        self.by_label[self.label] += weight
        seen: set[FunctionKey] = set()
        innermost: FunctionKey | None = None
        owned_found = False
        for key in _stack_keys(frame):
            if innermost is None:
                innermost = key
                self.self_time[key] += weight
            if not owned_found and _is_owned(key[0]):
                owned_found = True
                self.owned[key] += weight
                if key != innermost:
                    self.pairs[(innermost, key)] += weight
            if key not in seen:
                seen.add(key)
                self.inclusive[key] += weight

    def report(self) -> SamplingReport:
        """Return the ranked totals as a JSON-ready mapping.

        No explicit inputs.

        Returns
        -------
        SamplingReport
            ``sampled_seconds``, ``samples``, ``interval_seconds``, and the ranked rows of
            ``owned``, ``owned_by_file``, ``self``, ``pairs``, and ``inclusive`` (the largest
            150, 60, 150, 150, and 300). ``labels`` holds every label, largest first.
        """
        owned_files: dict[FunctionKey, float] = defaultdict(float)
        for (file, _line, _name), seconds in self.owned.items():
            owned_files[(file, 0, "")] += seconds
        return {
            "sampled_seconds": round(self.total, 3),
            "samples": self.samples,
            "interval_seconds": INTERVAL_SECONDS,
            "owned": _rows(self.owned, 150),
            "owned_by_file": _rows(owned_files, 60),
            "self": _rows(self.self_time, 150),
            "pairs": [
                {
                    "seconds": round(seconds, 4),
                    "library": f"{inner[2]} [{inner[0]}:{inner[1]}]",
                    "owner": f"{owner[2]} [{owner[0]}:{owner[1]}]",
                }
                for (inner, owner), seconds in _ranked(self.pairs, 150)
            ],
            "inclusive": _rows(self.inclusive, 300),
            "labels": [
                {"seconds": round(seconds, 3), "label": label}
                for label, seconds in _ranked(self.by_label, len(self.by_label))
            ],
        }


def _shorten_switch_interval() -> None:
    """Set the short switch interval for one more running sampler; save the first former value.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A lock protects the shared sampler count. Only the first active sampler changes the
    interpreter interval; each successful acquisition requires a matching restoration.
    """
    global _running_samplers, _former_switch_interval
    with _SWITCH_LOCK:
        if _running_samplers == 0:
            _former_switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(SWITCH_INTERVAL_SECONDS)
        _running_samplers += 1


def _restore_switch_interval() -> None:
    """Release one running sampler; the last one restores the saved switch interval.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    CPython stores this interval in whole microseconds. Adding half a microsecond before
    conversion avoids truncating a saved floating value to the preceding microsecond.
    The last active sampler therefore restores the saved representable interval.
    Call once for each successful acquisition by _shorten_switch_interval.
    """
    global _running_samplers
    with _SWITCH_LOCK:
        _running_samplers -= 1
        if _running_samplers == 0:
            # setswitchinterval truncates to whole microseconds, and a value read back from
            # getswitchinterval can lie just below one. Half a microsecond more restores it.
            sys.setswitchinterval(_former_switch_interval + 5e-7)


def _stack_keys(frame: FrameType) -> Iterator[FunctionKey]:
    """Yield the function key of each frame from the innermost frame outward.

    Parameters
    ----------
    frame : FrameType
        Innermost live Python frame of the sampled stack.

    Yields
    ------
    FunctionKey
        Function keys (filename, first source line, qualified name), from the supplied frame
        to its callers.
    """
    current: FrameType | None = frame
    while current is not None:
        code = current.f_code
        yield (code.co_filename, code.co_firstlineno, code.co_qualname)
        current = current.f_back


def _is_owned(filename: str) -> bool:
    """Return whether a source file lies in a DesignOptPy source tree, not in its tests.

    Parameters
    ----------
    filename : str
        Frame filename. Backslashes are normalized before the source-path substring check.

    Returns
    -------
    bool
        True when the path contains /src/designoptpy/. The test is textual and does not
        inspect the filesystem.
    """
    return "/src/designoptpy/" in filename.replace("\\", "/")


def _ranked[K](totals: dict[K, float], count: int) -> list[tuple[K, float]]:
    """Return the ``count`` largest totals, largest first.

    Parameters
    ----------
    totals : dict[K, float]
        Accumulated time in seconds for each hashable key.
    count : int
        Nonnegative maximum number of ranked items.

    Returns
    -------
    list[tuple[K, float]]
        Key/time pairs in descending time order, truncated to count items. Equal totals keep
        insertion order.
    """

    def descending_total(item: tuple[K, float]) -> float:
        """Return negative wall time so ascending sort lists the largest sampled totals first.

        Parameters
        ----------
        item : tuple[K, float]
            Hashable function or label key and its accumulated wall time in seconds.

        Returns
        -------
        float
            negative wall time so ascending sort lists the largest sampled totals first.
        """
        return -item[1]

    return sorted(totals.items(), key=descending_total)[:count]


def _rows(totals: dict[FunctionKey, float], count: int) -> list[ReportRow]:
    """Return the ``count`` largest function totals as report rows.

    Parameters
    ----------
    totals : dict[FunctionKey, float]
        Seconds per function key (filename, first source line, qualified name).
    count : int
        Nonnegative maximum number of function records.

    Returns
    -------
    list[ReportRow]
        Ranked records with seconds rounded to four decimal places and function, file, and
        line fields.
    """
    return [
        {"seconds": round(seconds, 4), "function": name, "file": file, "line": line}
        for (file, line, name), seconds in _ranked(totals, count)
    ]


def write_report(sampler: StackSampler, output: Path) -> None:
    """Write the report of ``sampler`` to ``output`` as JSON and create its folder.

    Parameters
    ----------
    sampler : StackSampler
        Stopped sampler.
    output : pathlib.Path
        Destination file.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    OSError
        If the folder or the file cannot be written.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sampler.report(), indent=1) + "\n", encoding="utf-8")


class SessionProfile:
    """Sample a pytest session and charge each sample to the running test.

    Parameters
    ----------
    output : pathlib.Path
        Destination of the JSON report.
    """

    def __init__(self, output: Path) -> None:
        """Store the report destination and create a sampler for this pytest session.

        Parameters
        ----------
        output : Path
            JSON sampling-report destination written when the session finishes.

        Returns
        -------
        None
            No return value.
        """
        self.output = output
        self.sampler = StackSampler()

    def pytest_sessionstart(self) -> None:
        """Start sampling.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self.sampler.start()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Iterator[None]:
        """Charge the samples taken while a test runs to its node identifier.

        Parameters
        ----------
        item : pytest.Item
            Selected pytest item whose node identifier labels samples until its protocol
            finishes.

        Yields
        ------
        None
            Control to pytest for setup, body, and teardown. The prior outside-tests label is
            restored afterward.
        """
        self.sampler.label = item.nodeid
        try:
            return (yield)
        finally:
            self.sampler.label = "<outside tests>"

    def pytest_sessionfinish(self) -> None:
        """Stop sampling and write the report. A write failure prints a message only.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self.sampler.stop()
        try:
            write_report(self.sampler, self.output)
        except OSError as error:
            print(f"Sampling profile was not saved: {error}")

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        """Print the DesignOptPy functions with the most owned time.

        Parameters
        ----------
        terminalreporter : pytest.TerminalReporter
            Pytest terminal writer receiving the most costly owned-function totals and report
            path.

        Returns
        -------
        None
            No return value.
        """
        terminalreporter.section("sampled DesignOptPy functions with the most time")
        for (file, line, name), seconds in _ranked(self.sampler.owned, OWNED_FUNCTIONS_SHOWN):
            terminalreporter.write_line(f"{seconds:9.2f} s  {name}  {Path(file).name}:{line}")
        terminalreporter.write_line(f"Sampling profile: {self.output}")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the option that names the sampling profile file.

    Parameters
    ----------
    parser : pytest.Parser
        Pytest command-line parser receiving the --designoptpy-sample-profile option.

    Returns
    -------
    None
        No return value.
    """
    parser.addoption(
        "--designoptpy-sample-profile",
        type=Path,
        help="Sample the Python stack and write the profile as JSON to this path.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Sample the session when the profile option is given.

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration containing the --designoptpy-sample-profile setting and
        plugin manager.

    Returns
    -------
    None
        No return value.
    """
    output = config.getoption("--designoptpy-sample-profile")
    if output is not None:
        profile = SessionProfile(output)
        config.pluginmanager.register(profile)
        # pytest skips pytest_sessionfinish when a later session-start hook fails; the cleanup
        # of the configuration still runs and stops a running sampler.
        config.add_cleanup(profile.sampler.stop)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one Python script under the sampler and write its report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        ``SCRIPT OUTPUT [SCRIPT ARGUMENTS ...]``. ``None`` reads :data:`sys.argv`.

    Returns
    -------
    int
        Zero after the script finishes; 2 for a wrong argument count. An exception of the
        script propagates after the report is written.

    Notes
    -----
    The script runs as ``__main__`` with its folder first on :data:`sys.path`, as
    ``python SCRIPT`` would run it.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) < 2:
        print("usage: python -m tooling.sampling_profile SCRIPT OUTPUT [ARGUMENTS ...]")
        return 2
    # Resolve both paths first: the script can change the working folder.
    script, output = Path(arguments[0]).resolve(), Path(arguments[1]).resolve()
    sampler = StackSampler()
    sampler.label = str(script)
    saved_argv, saved_path = sys.argv[:], sys.path[:]
    sys.argv = [str(script), *arguments[2:]]
    sys.path.insert(0, str(script.parent))
    sampler.start()
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sampler.stop()
        sys.argv, sys.path[:] = saved_argv, saved_path
        write_report(sampler, output)
        print(f"Sampled {sampler.total:.1f} s; profile: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
