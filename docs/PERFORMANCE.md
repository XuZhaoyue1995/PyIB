# Performance: where the time goes and what was changed

Measured on 2026-11-17 on one workstation: Intel i9-9900K (8 cores), NVIDIA RTX
2080 (8 GB), Windows 11, Python 3.12.5, NumPy 2.5.3, SciPy 1.18.1, CuPy 13.6.0,
float64.  The machine was shared: other work kept the CPU at 22–56% load during
the measurements.  Every number is a single run, not an average.  They describe
this case on this machine and are not a general speed guarantee.

Case: the oscillating-sphere benchmark set-up of [VALIDATION.md](VALIDATION.md)
at 16 cells per diameter (147,456 cells, 467,232 edges, 804 markers, time step
T/280, four inner iterations, `cg_check_interval = 20`), from the start of the
run.  Times are the sums of the per-step times in `history.csv`; mesh
construction and operator assembly are not included.  "As found" is the source
before this work (commit `a7003dd` plus the uncommitted CPU-backend changes of
2026-10-05).

## Profile of the code as found

| | CPU | CUDA |
|---|---:|---:|
| Share of the step in the Helmholtz CG | 99.1% | 97.0% |
| Sparse product `A @ p` | 88.7% of the step, 74 ms each | 60.1%, 2.1 ms each |
| Rest of one CG iteration (vector updates, dot products) | 9 ms | 1.3 ms |
| Everything outside the CG (velocity, convection/diffusion, IB) | < 1% | < 3% |

The assembled operator `A = R I V P C` has 119.8 non-zeros per edge row
(56 million at D16).  At 32 cells per diameter that is about 436 million
non-zeros, 5.2 GB as a CSR matrix: on the 8 GB card the first step of the D32
case did not finish in 5.4 minutes and 7.4 GB had spilled into shared system
memory.

## Changes

1. **Factored operator** (`solver.operator = "factored"`, the new default).  The
   same operator is applied as three sparse factors,
   `A p = (R I) (V ((P C) p))`, with about 23 non-zeros per edge row in total
   instead of 120.  `"assembled"` keeps the single product matrix.
2. **In-place CG updates.**  The vector updates of one CG iteration are done
   without temporaries (NumPy `out=`; on CUDA two fused kernels with
   multiply-add contraction switched off).  The multiplies and adds per element
   are the same as before.
3. **`threads` CPU backend** (`solver.cpu_sparse_backend = "threads"`).  SciPy's
   CSR kernel applied to row blocks on a thread pool; no compiled extension, any
   platform, bit-identical to SciPy.  See [CPU_ACCELERATION.md](CPU_ACCELERATION.md).
4. **Optional floor of the CG stopping test** (`solver.cg_reference_speed`, off
   by default).  The stopping test of the Helmholtz solve is
   `r·z < |psi|^2 tol1^2 + tol2^2 (r·z)_0`.  For a body moving through fluid at
   rest `|psi|^2` is tiny, the absolute part vanishes, and the solve is carried
   much further than for the same flow seen from the body (the IBFast record of
   its constrained solve describes the same effect).  With
   `cg_reference_speed = U` the term `|psi|^2` is bounded below by
   its value for a uniform stream of speed `U` on the same mesh.  This changes
   the accepted iterate, so it changes the results at the level shown below
   (first 40 steps, and whole six-period runs at D16, D32 and D40); it is a
   trade the user chooses, not a default.

## Measured times

CUDA, D16, first 40 steps:

| Configuration | Time | Speed-up | Body force against "as found" (max over the 40 steps, relative to the largest force) |
|---|---:|---:|---|
| As found | 176.5 s | 1.00 | — (two runs of the as-found code differ by 2.5e-14 over 12 steps: CUDA runs are not bit-reproducible) |
| New, `operator = "assembled"` | 169.5 s | 1.04 | 8.4e-14 |
| New, `operator = "factored"` (default) | 81.5 s | 2.17 | 2.5e-13; same CG iteration counts in every step |
| New, factored, `cg_reference_speed = 0.02` (peak body speed) | 22.4 s | 7.9 | 3.6e-7; 6,040 instead of 23,740 iterations (sum over the steps of the largest inner solve) |
| New, factored, K-matrix correction on | 80.7 s | — | different method (see [K_MATRIX.md](K_MATRIX.md)); 25.6 s of it is rebuilding `K` every step |
| New, factored, K-matrix on, `cg_reference_speed = 0.02` | 43.2 s | — | 3.0e-6 against the K-matrix run without the floor |

CPU, D16, first 3 steps:

| Configuration | Time | Speed-up |
|---|---:|---:|
| As found (SciPy, assembled) | 450.0 s | 1.00 |
| New, factored, SciPy | 125.2 s | 3.6 |
| New, factored, `threads` backend, 8 threads | 100.5 s | 4.5 |
| New, assembled, `threads` backend, 8 threads | 238.4 s | 1.9 |

After the change one CPU CG iteration takes 25 ms instead of 83 ms; the three
factor products are 19.5 ms of it.

CUDA, D32 (1,179,648 cells, 3,637,824 edges): the as-found code could not run
on this card (see above).  With the factored operator the first 12 steps took
468 s (22–75 s per step during the start-up, where the inner solves need up to
2,220 iterations).

## The stopping floor over whole runs

Measured from 2026-11-17 to 2026-11-22 on the same workstation: the six-period
benchmark runs of [VALIDATION.md](VALIDATION.md) with the factored operator on
CUDA, without and with `cg_reference_speed = 0.02`.  Times are again sums of
the per-step times in `history.csv`.

| | D16 (1,680 steps) | D32 (3,360 steps) | D40 (4,200 steps) |
|---|---:|---:|---:|
| Without the floor | 2,135 s (1.27 s per step) | 43,698 s (13.0 s per step) | 100,142 s (23.8 s per step) |
| With the floor | 1,254 s (0.75 s per step) | 13,502 s (4.02 s per step) | 37,442 s (8.91 s per step) |
| Speed-up, total time | 1.70 | 3.24 | 2.67 |
| Speed-up, median time per step | 1.83 | 2.89 | 2.44 |
| Speed-up, first 10 steps | 2.87 | 6.60 | 6.28 |
| Iterations of the largest inner solve, sum over the sampled steps | 151,300 → 47,240 | 439,120 → 183,900 | 603,600 → 283,020 |
| Body force against the run without the floor (largest difference over the run, relative to the largest force) | 5.6e-7 | 4.0e-6 | 6.9e-6 |

- The floor saves most during the start-up, where the inner solves need most
  iterations; the 40-step figure of the table above (81.5 s against 22.4 s) is
  such a start-up figure.  Over a whole run the gain is 1.7 at D16 and between
  2.4 and 3.2 at D32 and D40.
- The two D16 runs were made on the same day, each alone on the GPU.  The D32
  and D40 runs without the floor are the validation reruns; they ran in several
  legs while the workstation was in other use and contain slow stretches, so
  for them the ratio of the median times per step is the safer figure.
- D40 does not fit the 8 GB card with CuPy's default memory pool.  Both D40
  runs used a capped pool with fallback to direct allocations, set up by the
  launching script and not part of PyIB.  Whether that is why the gain at D40
  is smaller than at D32 was not measured.
- The error figures of the benchmark change by at most 1.3e-4 percentage points
  with the floor (table in [VALIDATION.md](VALIDATION.md)).

The runs are recorded in `checks/validation-reruns-20261122.json`.

## 0.3.0: where a step with the floor spends its time, and what was changed

Measured on 2026-11-30 and 2026-12-01 on the same workstation (RTX 2080, CuPy
13.6, float64, factored operator, `cg_reference_speed = 0.02`, which is what
the default `"auto"` resolves to on the benchmark).  Another program held
about 3 GB of the card and the machine was in other use.  A speed-up is quoted
only where the two runs were made one after the other in the same way.

### Index lists

Single runs of the first 60 steps at D16 and 40 steps at D32 of the benchmark.
The parts of a step were timed with a device synchronisation before and after
each part; the times per step are from runs without that instrumentation.

With the floor the CG no longer dominates as it did: in `0.2.0` a third of a
D16 step and a fifth of a D32 step were spent outside it, and inside it one
assignment cost as much as a factor product.  Both had the same two causes,
neither of them arithmetic:

- **Boolean masks used as indices.**  `vector[mask] = 0` and `array[mask]` make
  the backend turn the mask into a position list on every call (on CUDA with a
  scan and a size read-back).  The masks in question never change (internal
  faces, Dirichlet edges, boundary families).  One such assignment per CG
  iteration took 0.35 ms at D16, where the three factor products together take
  0.66 ms.
- **CuPy's reduction along a short axis.**  `(a * b).sum(axis=1)` over the three
  components of 3.6 million rows took 54 ms; written as two additions it takes
  0.6 ms.  This made `integr_c2f`, called four times per step, a tenth of the
  step.

The position lists are now built once and the component sums are written out
on CUDA (NumPy keeps its own reduction).  The same elements are combined in the
same order as before.

| | D16 `0.2.0` | D16 `0.3.0` | D32 `0.2.0` | D32 `0.3.0` |
|---|---:|---:|---:|---:|
| Time per step | 0.713 s | 0.359 s | 4.88 s | 3.47 s |
| Speed-up | | 1.99 | | 1.41 |
| One CG iteration (in the run) | 1.45 ms | 0.90 ms | 6.62 ms | 5.94 ms |
| `integr_c2f`, per call | 17.2 ms | 0.73 ms | 116 ms | 4.7 ms |
| Share of the step: Helmholtz CG | 66.0% | 74.7% | 80.9% | 93.3% |
| Share: `integr_c2f` | 11.0% | 0.8% | 10.4% | 0.5% |
| Share: convection and diffusion | 10.9% | 10.0% | 4.5% | 2.7% |
| Share: velocity from the stream function | 9.2% | 9.8% | 3.3% | 2.4% |
| Share: immersed boundary and the rest | 3.0% | 4.6% | 0.9% | 1.0% |

Results: on the CPU five cases give bit-identical `history.csv` columns and
final fields with the old and the new source (the three bundled examples named
below, the bundled K-matrix example and 20 steps of the D8 oscillating sphere
with the floor).  CPU runs are compared under the same BLAS thread setting; a
different number of threads changes the last digits of the dot products.  On
CUDA, where two runs of the same code already differ in the last digits, the
body force of the new source stays within 5.8e-15 (D16, 60 steps) and 3.0e-15
(D32, 40 steps) of the old one.  The lists cost three integers per face of
device memory.

What one CG iteration consists of after the change, D32, each piece timed in
isolation: the three factor products 4.7 ms, two dot products 0.7 ms, the two
fused vector updates 1.0 ms.

### Whole runs

Six periods of the benchmark on CUDA, sums of the per-step times in
`history.csv`.  The runs of `0.3.0` were made on 2026-11-30 one after the
other with the solver source of commit `9a37986`; the runs of `0.2.0` are
those of the table of the previous section, made between 2026-11-17 and
2026-11-22.  All were started by the same launching script, which caps CuPy's
memory pool.

| | D16 (1,680 steps) | D32 (3,360 steps) |
|---|---:|---:|
| `0.2.0`, default (no floor) | 2,135 s | 43,698 s |
| `0.2.0`, `cg_reference_speed = 0.02` | 1,254 s (median 0.700 s per step) | 13,502 s (4.04 s) |
| `0.3.0`, floor switched off (`cg_reference_speed = 0`) | 1,946 s | not run |
| `0.3.0`, default (automatic floor) | 735 s (0.428 s) | 12,112 s (3.64 s) |
| `0.3.0`, default with `cg_precision = "mixed"` | 736 s (0.433 s) | 6,908 s (2.05 s) |

- Default against default, a D16 run takes 2.9 times less time and a D32 run
  3.6 times less.  Most of that is the floor becoming the default; the runs
  of the two versions were made days apart under different loads, so these two
  ratios are approximate.
- Rows of `0.3.0` can be compared with each other: mixed precision is 1.75
  times faster at D32 and gives nothing at D16.
- The first six-period D16 run with the index lists took 565 s.  It was started
  without the launching script and is therefore not comparable with the
  1,254 s of `0.2.0`; an earlier state of this document compared the two.
- At D32 the whole run gained less against `0.2.0` (13,502 s to 12,112 s) than
  the 40-step runs above (4.88 s to 3.47 s per step).  The two whole runs were
  made nine days apart; on 2026-11-30 another program held 3 GB of the card.
- D40 was not run with `0.3.0`.

### Mixed precision (optional)

`solver.cg_precision = "mixed"` runs the CG iterations in float32 on float32
copies of the three operator factors inside a float64 refinement loop.  Each
cycle starts from the float64 residual, runs float32 CG until that residual is
reduced by 1e-4 or the remaining float64 tolerance is reached, and adds the
correction in float64.  The stopping test of the solve is the float64 one,
evaluated on the float64 residual after every cycle.  A cycle that does not
halve the residual is followed by float64 cycles.

| | D16 | D32 |
|---|---:|---:|
| Time per step, float64 → mixed, first steps (60 at D16, 40 at D32) | 0.364 s → 0.342 s | 3.469 s → 2.218 s |
| Six periods, stepping time | 735 s → 736 s | 12,112 s → 6,908 s |
| CG iterations of the largest inner solve, sum over the sampled steps | 47,240 → 52,380 | 183,900 → 198,000 |
| Body force against the float64 run (largest difference / largest force) | 4.5e-7 | 3.8e-6 |
| Body-force harmonic-vector error, change in percentage points | −1.1e-5 | −1.5e-5 |
| Corrected surface-pressure error, change in percentage points | +6.2e-6 | +5.3e-5 |

- It needs more device memory than float64, not less: the float32 values of
  the factors are kept next to the float64 ones (4 bytes per non-zero; the
  index arrays are shared).
- It was measured with the floor.  In a trial without the floor at D16 it was
  slower than float64 (1.57 s against 1.30 s per step): the float32 cycles
  cannot reach the tighter tolerance and float64 cycles follow.
- CPU, D16, first four steps, single runs: 7.72 s to 5.80 s per step on one
  thread and 6.20 s to 4.28 s with the `threads` backend on 8 threads; body
  force within 5.1e-7.  No whole run was made on the CPU.
- Not available with the `openmp` backend, with the K-matrix correction or with
  `runtime.precision = "float32"`; off by default.

### K-matrix correction

`K` is factorised as a banded sparse matrix instead of a dense one; the
measurements are in [K_MATRIX.md](K_MATRIX.md).  In short: rebuilding `K` at
D32 on the CPU takes 0.83 s instead of 10.2 s; on CUDA at D16 the first 40
steps with the correction take 58.9 s instead of 69.0 s, and 25.4 s instead of
34.9 s with the floor; at D32 the first 5 steps with the floor take 19.7 s
instead of 67.0 s with the dense inverse.  The automatic floor does not apply to runs with the
correction; `solver.cg_reference_speed` can be set for them as before.

The measurements are recorded in `checks/index-lists-20261130.json` and
`checks/speed-20261201.json`.

## Results unchanged?

- **`operator = "assembled"`, K-matrix off, CPU:** bit-identical to the as-found
  code on the three bundled examples that were compared
  (`cpu_fixed_sphere_smoke`, `cpu_oscillating_sphere_smoke`,
  `cpu_fixed_sphere_re100_d8_gate`): every `history.csv` column except the
  timing, and `s`, `vc`, `ib_force_L`, `ib_force_E`, `momentum_residual`,
  `body_force` of `final_field.npz`.
- **`operator = "factored"` (default), CPU, same examples:** same CG iteration
  counts; body force differs by 1.6e-16 to 6.3e-13 and the final velocity field
  by at most 1.8e-10, relative to their largest values.
- **CUDA:** see the table; the differences are at the level of the run-to-run
  differences of the as-found code itself.

The comparisons are recorded in `checks/upgrade-20261117.json`.

## What was not done

- No better preconditioner: the CG still uses the diagonal one and needs several
  hundred to a few thousand iterations per solve on these meshes.  A trial of
  general-purpose preconditioners on the CPU (first inner solve of step 3,
  relative residual 1e-6) did not pay:

  | Preconditioner | D8: iterations / solve time | D16: iterations / solve time |
  |---|---:|---:|
  | Diagonal (PyIB) | 128 / 1.6 s | 195 / 19 s |
  | Symmetric Gauss-Seidel | 58 / 14 s | 86 / 153 s |
  | Smoothed-aggregation multigrid (`pyamg`, V-cycle) | 41 / 4.3 s | 60 / 53 s |
  | Ruge-Stueben multigrid (`pyamg`, V-cycle) | 40 / 4.7 s | 58 / 53 s |

  Incomplete LU without fill failed on the singular operator.  A method that
  uses the curl structure of the operator was not tried.
- The remaining CUDA cost at D32 is memory traffic of the factor products and
  vector updates on an 8 GB consumer card; no structured (matrix-free) kernel
  was written.  The dot products of an iteration were not fused with the vector
  updates (0.7 ms of 6.4 ms at D32).
- Threading the NumPy vector updates of the CG on the CPU was tried and
  reverted: no gain was measured; they are bound by memory bandwidth.
- One device only: there is no multi-GPU or distributed-memory path.
- `K` of the K-matrix correction is still assembled and factorised on the host
  every step for a moving body; with the banded factorisation that takes 0.16 s
  at D16 and 0.83 s at D32 on the CPU.  With the correction, D32 on CUDA was
  run for 5 steps only and no six-period run was repeated.
- The `openmp` backend (Linux only) was rebuilt and checked for bit-identical
  results on WSL on 2026-11-17, not timed, and not rebuilt for `0.3.0`.
