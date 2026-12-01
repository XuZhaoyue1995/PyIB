# PyIB 0.3.0

PyIB is a Python immersed-boundary solver with CPU and CUDA backends.
Repository: <https://github.com/XuZhaoyue1995/PyIB>.
Sole software author: **Zhaoyue Xu**.

**Release scope: the CPU/CUDA solver, pressure-field reconstruction and
surface-pressure correction.** Solver and pressure numerical validation
has been completed on the D32/D40 oscillating-sphere benchmark (Re₀ = 0.2).
The release includes the measured errors and their supporting evidence.

## Current postprocessing — 2026-09-25

Pressure reconstruction and surface-pressure correction retain their
validated numerical implementation. Surface integration reports pressure
force only. Wall-shear recovery and surface-total-force output are excluded
from this release. See [postprocessing](docs/POSTPROCESSING.md).

D32/D40 simulations completed six periods using CUDA and float64. Runtime
force harmonic-vector errors are 5.2690% / 4.1190%; corrected surface-pressure
relative area/time L2 errors are 2.5300% / 2.2224%. Periodic convergence,
joint grid/time refinement and source identities are documented in
[VALIDATION.md](docs/VALIDATION.md). The
[validation summary](checks/pressure-validation-20260925.json) and
[evidence archive](checks/pressure-validation-20260925.zip) accompany the release.

## Changes in 0.3.0 — 2026-12-01

Version `0.3.0` (tag `v0.3.0`) shortens the runs and does not change the
method: the floor of the CG stopping test is set automatically for a sphere
oscillating in fluid at rest, boolean-mask indexing was replaced by index
lists, a mixed-precision Helmholtz solve is available as an option, and `K` of
the K-matrix correction is factorised as a banded matrix.  Two defaults
changed with it (`solver.cg_reference_speed = "auto"`,
`ib.k_matrix.k_solver = "auto"` selecting `"banded"`); how to restore the
runs of `0.2.0` is in [CHANGELOG.md](CHANGELOG.md).

The D16 and D32 benchmark cases were run over six periods with the solver
source of `0.3.0` (one 8 GB workstation GPU) with the default settings and
with mixed precision.  The default runs give 5.2690% for the D32 body-force
error and 2.5299% for the D32 corrected pressure error, the figures of the
`0.2.0` run with the floor; the archived figures without the floor are
5.2690% and 2.5300%.  **D40 was not run with `0.3.0`**; its figures above are
those of `0.1.0rc2`, reproduced by `0.2.0`.  The K-matrix changes were checked
against the dense method on the CPU at D8 and D16 and on CUDA at D16 (40
steps) and D32 (5 steps); no six-period run with the correction was repeated
([record](checks/speed-20261201.json)).

## Changes in 0.2.0 — 2026-11-22

Version `0.2.0` (tag `v0.2.0`) adds to `0.1.0rc2`: a factored Helmholtz operator
and in-place CG (faster, smaller; the new default), an optional K-matrix force
correction (off by default), a two-sided surface-pressure correction for
triangulated surfaces, a `threads` CPU backend, an optional floor of the CG
stopping test and the BSD 3-Clause license.  What was measured and what was
not is in
[CHANGELOG.md](CHANGELOG.md), [docs/PERFORMANCE.md](docs/PERFORMANCE.md),
[docs/K_MATRIX.md](docs/K_MATRIX.md) and [docs/VALIDATION.md](docs/VALIDATION.md).
The D32/D40 results above were produced by `0.1.0rc2`.  Both runs were
repeated in full with the solver source of `0.2.0` between 2026-11-17 and
2026-11-21 (one 8 GB workstation GPU, default factored operator) and
reproduced the four error
figures to the digits shown; the six-period runs with the optional stopping
floor changed them by at most 1.3e-4 percentage points
([record](checks/validation-reruns-20261122.json)).

## Distribution and attribution

`SOURCE_MANIFEST.json` verifies current numerical files and retains original
hashes for changed files. Optional CPU CSR parallel multiplication and explicit
execution identity have been added; the CG/time-stepping and pressure methods
are retained. The historical D32/D40 evidence retains its original source
identities. Installation and commands are described in
[README.md](README.md).

The original manuscript in `paper/IB_GPU_Solver_Paper_CN_JCP.pdf` remains
unchanged, including its original author information.  It is kept in the
repository only; the source distribution and the source archives of the
release do not contain it. Software attribution is recorded in `AUTHORS.md`
and `CITATION.cff`.

The source tree is licensed under the BSD 3-Clause License ([LICENSE](LICENSE))
since 2026-11-17; `0.2.0` was the first release under it. The `0.1.0rc2` release
was published before the license was chosen and carried none. The license
covers the software only; the manuscript in `paper/` is excluded ([note](paper/README.md)).
