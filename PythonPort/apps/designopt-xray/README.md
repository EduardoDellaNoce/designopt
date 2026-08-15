# designopt-xray

The interactive X-Ray application shell. It keeps the completed Matplotlib controller and delegates
domain configuration, projection computation, session state, and Excel parsing to `designopt.sso.xray`.

Install with `pip install designopt-xray`. This app deliberately owns no X-Ray
computation, which keeps the frontend replaceable independently of the engine.

```python
from designopt_xray import create_xray_gui
```
