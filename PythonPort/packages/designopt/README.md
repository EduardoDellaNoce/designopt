# DesignOpt

`designopt` is the convenience, or umbrella, distribution for the complete
DesignOpt Python package family. Installing it installs every DesignOpt library,
the X-Ray application, and all supported optional dependencies.

```shell
pip install designopt
```

This distribution intentionally contains no Python modules. Imports continue
to come from the component distributions, for example:

```python
from designopt.point import solve
from designopt.sso import optimize_box
```

Install a component distribution such as `designopt-core` or `designopt-sso`
instead when the complete dependency set is not needed. Each component and
this umbrella have independent versions.
