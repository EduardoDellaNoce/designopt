# X-Ray application programming interface (API)

## Engine result records

The engine in `designopt-sso` runs without a display.
The application validates these typed computation results before applying them to session state.
Typed records declare the fields and value types expected from the engine.
Session state holds the current domain's evaluated projections and optimization results.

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

