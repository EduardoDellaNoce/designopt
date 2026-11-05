# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide numerical solvers with their options and iteration record types.

Import public solver functions from ``designoptpy.point``.
Each solver module explains its behavior and mathematical update rule.
``constrained`` and ``population`` hold the public records of a solver family and the support
that the family shares. The private ``_gradient`` module shares support between gradient methods.
Plotting functions use retained solver records through ``designoptpy.point.plotting``.
"""
