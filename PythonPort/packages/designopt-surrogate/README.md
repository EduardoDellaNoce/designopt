# designopt-surrogate

Surrogate models, cross-validation, active learning, uncertainty validation, and classifier and
surrogate visualization under `designopt.surrogate`.

Install with `pip install designopt-surrogate`.

```python
from designopt.surrogate import GaussianProcessSurrogate, train_active
```

Models consume the evaluator and mapping contracts from `designopt-core`; SSO integrations use those
contracts rather than importing this package directly.
