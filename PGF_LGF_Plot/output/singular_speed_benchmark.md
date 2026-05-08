# Singular-Point Speed Benchmark

This benchmark compares one analytical singular evaluation with an extrapolation workflow that evaluates nearby nonsingular points and fits the zero-offset value.

Options: `tol=1e-08`, `max_terms=35`, `dps=35`.
The analytical evaluator uses double-precision complex arithmetic and NumPy/SciPy lattice sums; `dps` only affects the general Lerch fallback.
Period-dependent singular constants are warmed up before timing, matching repeated PGF-table population where those constants are reusable.

| case | analytical median (ms) | extrapolation median (ms) | analytical speedup | extrapolated abs. error |
| --- | ---: | ---: | ---: | ---: |
| pgf_1d_self | 0.002 | 0.430 | 252.72x | 3.214e-04 |
| pgf_1d_axis | 0.003 | 0.423 | 136.39x | 2.825e-04 |
| pgf_2d_self | 0.001 | 1.732 | 1925.01x | 1.306e-05 |
| pgf_2d_axis | 0.140 | 2.439 | 17.42x | 2.893e-04 |
| pgf_3d_self | 0.001 | 2.890 | 3210.89x | 1.838e-05 |
| lgf_1d_self | 0.001 | 0.153 | 218.96x | 3.229e-04 |
| lgf_1d_axis | 0.002 | 0.148 | 92.19x | 2.716e-04 |
| lgf_2d_self | 0.001 | 0.409 | 584.76x | 3.219e-04 |
| lgf_2d_axis | 0.030 | 0.404 | 13.51x | 2.725e-04 |
| lgf_3d_self | 0.001 | 3.635 | 4543.09x | 3.219e-04 |

The extrapolation timings include all offset evaluations and the polynomial fit.
Large speedups are expected near singular axes or planes because nonsingular spectral and Bessel series converge slowly as the offset approaches zero.
