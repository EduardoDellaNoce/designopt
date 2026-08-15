# designopt-core

Shared evaluation and mapping contracts, sampling, region-distance and geometry tools, numerical
differentiation and integration, metrics, workbook parsing, and plotting utilities for the DesignOpt
package family.

Install with `pip install designopt-core`; use `designopt-core[all]` for all
plotting, workbook, and color backends.

```python
from designopt.core import CallableMapping, DesignEvaluation
from designopt.core.geometry import Box
```

Select the `plot`, `io`,
or `colors` extras individually.
