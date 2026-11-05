# Changes

## Unreleased

- The invalid-input error for an unknown workbook cell marker names DesignOptRs instead of DesignOpt:
  `unknown DesignOptRs workbook cell marker`. Only the message text changes.
- Add `workbook::read_cell_fills`: the resolved fill color of each cell of one worksheet, from `rgb`, `indexed`, and tinted `theme` colors.

## 0.1.0 - 2026-10-22

- Add bounded spreadsheet literal parsing and typed literal formatting without expression execution.
- Add paired training-workbook imports with explicit response column ordering and missing-value preservation.
- Add staged native export batches with bounded backups and handled-failure rollback.
- Promote the cached native `tempfile` dependency for production staging paths.

- Add schema-1 bounded run archives with typed metadata and bit-exact numerical arrays.
- Add bounded native XLSX reading and writing through typed cell tables.
- Check ZIP names, expanded sizes, XML dimensions, and shared-string allocation hints before workbook parsing.
- Add bounded literal CSV tables and optional numerical CSV tables.
- Retain missing cells separately from zero and explicit nonfinite numerical values.
