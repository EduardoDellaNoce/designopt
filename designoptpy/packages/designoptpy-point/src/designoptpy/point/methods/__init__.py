# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Numerical solvers with their options and iteration record types.

Import the public solver functions from ``designoptpy.point``. Each solver module explains its
method. The ``constrained`` and ``population`` modules hold the public records and the shared
support of a solver family; the private ``_gradient`` module supports the gradient methods.
``designoptpy.point.plotting`` plots the retained solver records.
"""
