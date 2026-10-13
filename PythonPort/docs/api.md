# Application programming interface (API) reference

Use the domain guides for behavior, examples, and the principles behind each operation.
Use the [generated module reference](api/modules/index.md) for signatures, types, and source docstrings.
The documentation build discovers public source modules automatically.
`tooling/docs_api.py` generates their reference pages during the MkDocs build.
MkDocs creates the documentation site from Markdown and source documentation.
New public modules therefore do not require a repeated symbol list in this page.

## Domain guides

- [Core](api/core.md)
- [Point](api/point.md)
- [Surrogates](api/surrogates.md)
- [Solution space optimization (SSO)](api/sso.md)
- [Truss](api/truss.md)
- [X-Ray](api/xray.md)

## Constants and type aliases

Public module-level attributes include constants and type aliases.
A type alias gives a reusable name to an accepted type.
Array aliases describe element types; callable aliases describe supplied function interfaces.
Constants define defaults or named settings.
Read the owning module's source documentation for their meaning and limitations.
Type aliases describe accepted interfaces; runtime validation still checks actual inputs.
