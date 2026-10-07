# X-Ray application programming interface (API)

Read the [`designopt.xray` reference](modules/designopt/xray.md) for signatures and source docstrings.
Use the [source module index](modules/index.md) to find individual implementation modules.
The sections below explain domain behavior and its mechanisms.

## Engine result records

The engine in `designopt-sso` runs without a display.
The application validates these typed computation results before applying them to session state.
Typed records declare the fields and value types expected from the engine.
Session state holds the current domain's evaluated projections and optimization results.


The [Box X-Ray guide](../xray.md) explains session controls and headless workflows.
The application uses the engine records to keep computed results consistent with the active domain.
