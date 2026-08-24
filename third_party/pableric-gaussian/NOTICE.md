# Private Pableric Gaussian SDK dependency

This directory contains the public C ABI and the closed-source evaluation
binary required by the private Gaussian benchmark.

- ABI: baseline, dynamic, and benchmark-only steady dimension-1 `float`
  Sobol Gaussian output
- Native block size: 8,192 values
- Required ISA: AVX-512 (`x86-64-v4` instructions are present)
- ELF build ID: `b927163a788a8914f4eefec6406107a06614d22e`
- Header SHA-256: `cb64dbc837a76051fb680635534b256b941b9cc3eb8d1a38137ccb89c4374fb5`
- Library SHA-256: `c2167b7d2dbacf92145e4c50822726c2d50bf3529364595b2370b29e567db393`

No permission is granted to publish, redistribute, modify, reverse engineer,
or use this binary commercially. Keep this repository private and obtain the
owner's permission before sharing it with another person or system.
