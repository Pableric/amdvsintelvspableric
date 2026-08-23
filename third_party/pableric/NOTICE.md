# Pableric Sobol block generator

These two files were copied from the sibling `sobol-benchmark-demo` checkout:

- `libsobol.so`
- `sobol.h`

Source commit: `346630e7e2a1aa54b711849cd439e73e8bfe318d`

SHA-256:

- `libsobol.so`: `7638410d4fc5d04c635c18e625d0b4120ef3f186cb022caafbccc6b2bbba7f8d`
- `sobol.h`: `4e319818e4b904e0e67b2645887a340551397565aa1f0361588df1efd028aa32`

The upstream README describes the core library as a prebuilt evaluation binary
and prohibits reverse engineering and redistribution. Keep it within those
terms. The API emits f32 values in blocks of 8,192 using its native permuted
SIMD memory layout.
