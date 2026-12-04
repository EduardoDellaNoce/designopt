# Changelog

This file covers every DesignOptRs product: the Rust crates, the `designoptrs` Python package, the Julia wrapper, and the C++ interface.

## Unreleased

- `StencilStepSize::Automatic` infers a Hessian step from the second-derivative weights, `eps^(1/4)` for the default stencil, instead of the first-derivative weights. Automatic Hessian steps are larger and more accurate.

## 0.1.0 - 2026-11-30

First release.
