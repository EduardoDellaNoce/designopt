# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Numerical solvers with their options and iteration record types.

Import the public solver functions from ``designoptpy.point``. Each solver module explains its
method. The ``constrained`` and ``population`` modules hold the public records and the shared
support of a solver family. ``designoptpy.point.plotting`` plots the retained solver records.

Bounded gradient methods
------------------------
Steepest descent, conjugate gradient, quasi-Newton, modified Newton, limited-memory
Broyden-Fletcher-Goldfarb-Shanno (L-BFGS), truncated Newton, spectral projected gradient
and trust region minimize one scalar inside a box of bounds. The scalar is the merit of the
``ObjectiveEvaluator``. It includes the scalarized objective and the configured constraint terms.
Every derivative, analytic or numerical, must describe that scalar.
Gauss-Newton and Levenberg-Marquardt use the same bound rules for the cost gradient ``J.T @ r``.

Projected gradient. Component i of the gradient g is blocked when the design lies at its lower
bound and ``g_i > 0``, or at its upper bound and ``g_i < 0``. The negative gradient then points
out of the box, so the bounds permit no first-order decrease along that coordinate. The projected
gradient ``pg`` is g with the blocked components set to zero. Its infinity norm is zero exactly at
a first-order stationary point of the box problem. It keeps gradient units and does not shrink
with the box width, so one tolerance has the same meaning in every box.

Stationarity test. After every gradient evaluation, the methods compare ``||pg||_inf`` with
``gradient_tolerance * max(1, ||pg_0||_inf)``, where ``pg_0`` is the projected gradient at the
initial design. Only this test gives CONVERGED. A first-order stationary point can be a saddle
point, so the test does not prove a minimum.

Stop rule. Steepest descent, conjugate gradient, quasi-Newton, and modified Newton also have a
progress rule, by default a small objective change (:func:`objective_change_within_tolerance`).
A small change shows stagnation, not stationarity. When the rule fires, one more pass evaluates
the gradient at the accepted design, also after the last permitted iteration. The stationarity
test then gives CONVERGED or STALLED.

Descent fallback. A direction d is a descent direction when ``d @ g < 0``: a small step along it
decreases the scalar. Before the line search, the method direction loses its components that
point out of the box at an active bound. A Newton or quasi-Newton direction of a model that is
not positive definite can fail the descent test, and the projection can also remove descent. The
method then uses the projected negative gradient instead and records ``descent_fallback``.

Line search and bound landing. A line search accepts a step only with evidence of decrease. A
rejected search keeps the current design. When the last trial lies exactly at the accepted
design, the method reuses its value, so the committed value is the value that selected the step.
After a positive step, a coordinate that lands within rounding of the bound ahead of it is placed
on that bound, so the next stationarity test finds it blocked.
"""
