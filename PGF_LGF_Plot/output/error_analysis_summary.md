# Error Analysis Experiment

The entry experiment compares representative singular formulas against a reference with `max_terms=600` and `tol=1e-14`.
The convolution experiment uses a one-dimensional cyclic row of a two-dimensional LGF table with `N=64` and a neutral random source.

| case | requested tol. | abs. error |
| --- | ---: | ---: |
| pgf_1d_axis_lerch | 1e-04 | 5.315e-05 |
| pgf_1d_axis_lerch | 1e-08 | 3.870e-09 |
| pgf_1d_axis_lerch | 1e-12 | 5.151e-13 |
| pgf_2d_axis_ewald | 1e-04 | 5.722e-17 |
| pgf_2d_axis_ewald | 1e-08 | 5.551e-17 |
| pgf_2d_axis_ewald | 1e-12 | 5.551e-17 |
| lgf_2d_axis_near | 1e-04 | 5.761e-09 |
| lgf_2d_axis_near | 1e-08 | 3.766e-13 |
| lgf_2d_axis_near | 1e-12 | 0.000e+00 |
| lgf_3d_self_ewald | 1e-04 | 0.000e+00 |
| lgf_3d_self_ewald | 1e-08 | 0.000e+00 |
| lgf_3d_self_ewald | 1e-12 | 0.000e+00 |

| requested tol. | output L2 error | spectral bound | L1 bound |
| ---: | ---: | ---: | ---: |
| 1e-04 | 8.770e-09 | 1.837e-08 | 1.837e-08 |
| 1e-08 | 5.814e-13 | 1.333e-12 | 1.333e-12 |
| 1e-12 | 3.580e-16 | 7.475e-16 | 1.499e-15 |

| grid size | periodic dimensions | size ratio | N log N ratio |
| ---: | ---: | ---: | ---: |
| 128 | 1 | 1.99 | 2.08 |
| 128 | 2 | 3.97 | 4.33 |
| 128 | 3 | 7.91 | 9.03 |
