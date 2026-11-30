# designopt

`designopt` installs both DesignOpt implementations with one command:

```text
pip install designopt
```

The distribution holds no code. It is a meta-package: its only content is the list of
distributions that it installs.

| Installed distribution | Import name | Content |
| --- | --- | --- |
| `designoptpy` | `designoptpy` | DesignOptPy, the Python implementation, with all its packages and the Box X-Ray application |
| `designoptrs` | `designoptrs` | The Python interface of DesignOptRs, the Rust implementation |

The two implementations stay independent. Each has its own import name, documentation,
and changelog. Install only `designoptpy` or only `designoptrs` when you need one of them.

The supported Python versions are the versions that both distributions support: 3.12 to 3.14.

See the repository README for the methods and for the choice between the implementations.
