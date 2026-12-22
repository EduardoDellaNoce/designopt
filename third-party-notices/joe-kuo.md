# Joe–Kuo direction numbers

DesignOptPy and DesignOptRs use the [Joe–Kuo direction numbers](https://web.maths.unsw.edu.au/~fkuo/sobol/)
to generate Sobol samples. The authors recommend the set constructed with search criterion D(6).
The [table](../designoptpy/packages/designoptpy-core/src/designoptpy/core/_sobol/new-joe-kuo-6.21201)
contains the primitive polynomials and initial direction numbers for dimensions 2 through 21,201.
Only the spacing differs from the upstream file.

Copyright (c) 2008, Frances Y. Kuo and Stephen Joe.
The [upstream license](https://web.maths.unsw.edu.au/~fkuo/sobol/licence)
applies to the table. The distribution includes the
[license text](../designoptpy/packages/designoptpy-core/src/designoptpy/core/_sobol/LICENSE.txt)
beside the data. The [Rust table](../designoptrs/crates/designopt-core/src/_sobol/new-joe-kuo-6.21201)
has the same [license](../designoptrs/crates/designopt-core/src/_sobol/LICENSE.txt).
The DesignOptRs wheel includes this license with its distribution metadata.
