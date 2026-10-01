# Xray API

## Engine result records

The headless engine belongs to `designopt-sso`; the application consumes these
typed computation results and validates them before committing session state.

::: designopt.sso.xray.XRayProjectionResult
    options:
      show_root_heading: true

::: designopt.sso.xray.XRayOptimizationResult
    options:
      show_root_heading: true

## Box X-Ray application

::: designopt.xray
    options:
      show_root_heading: true
      members_order: source

