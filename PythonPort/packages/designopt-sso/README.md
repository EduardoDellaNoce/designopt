# designopt-sso

Solution-space optimization under `designopt.sso`: box and component optimization, candidate spaces,
bottom-up, compensation and multi-fidelity evaluators, batch analysis, plotting, X-Ray computation and
workbook parsing, plus product-family design under `designopt.sso.family`.

Install with `pip install designopt-sso`; use `designopt-sso[io]` for Excel
batch and X-Ray workbooks.

```python
from designopt.sso import BoxSsoOptions, MappingEvaluator, optimize_box
```

The interactive X-Ray shell is packaged separately as `designopt-xray`; this distribution owns only
the reusable engine and data contracts.
