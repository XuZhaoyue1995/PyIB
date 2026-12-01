# Changelog

## 0.3.0 — 2026-12-01 (changes since `0.2.0`)

A release about running time.  The method is unchanged; two defaults change,
and with them the results at the level stated below.

Numbers were measured on 2026-11-30 and 2026-12-01 on the workstation of the
earlier measurements (i9-9900K, RTX 2080 8 GB, CuPy 13.6, float64), single
runs, while it was in other use and another program held about 3 GB of the
card.  Speed-ups are quoted only from runs made one after the other under the
same conditions.  Tables and conditions are in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md),
[docs/K_MATRIX.md](docs/K_MATRIX.md) and
[docs/VALIDATION.md](docs/VALIDATION.md); the record is
`checks/speed-20261201.json`.

### Changed defaults

- **The floor of the CG stopping test is automatic.**
  `solver.cg_reference_speed` is `"auto"` by default.  For an oscillating
  sphere in fluid at rest (`physics.inflow_speed = 0`) without the K-matrix
  correction it resolves to the peak body speed `2 pi f A` when the case is
  read; for every other case it resolves to `0`, which is the behaviour of
  `0.2.0`.  A number sets the speed, `0` switches the floor off
  (`--cg-reference-speed SPEED|auto`).  On the benchmark the floor changes the
  published error figures by at most 1.3e-4 percentage points and shortens the
  six-period runs 1.7 (D16), 3.2 (D32) and 2.7 (D40) times; both were measured
  for `0.2.0` ([docs/VALIDATION.md](docs/VALIDATION.md)).  With this source the
  default D16 and D32 runs reproduce those runs with the floor: body force
  within 1.5e-14 and 1.2e-11, the same CG iteration counts at every sampled
  step.
- **`K` of the K-matrix correction is factorised as a banded matrix.**
  `ib.k_matrix.k_solver = "auto"` selects the new `"banded"`; `"inverse"` and
  `"cholesky"`, the dense methods of `0.2.0`, are kept.  Results change at
  rounding level: body force within 4.4e-10 of the dense run over 560 steps at
  D8 (CPU) and within 5.2e-10 over 40 steps at D16 (CUDA).

### Faster

- **Index lists instead of boolean masks; component sums written out on
  CUDA.**  Boolean masks used as indices (internal faces, Dirichlet and inlet
  edges, boundary families) were turned into position lists on every call; the
  lists are now built once.  CuPy's reduction along the three components in
  `integr_c2f` is written as two additions.  Benchmark with the floor on CUDA,
  runs one after the other: 0.713 s to 0.359 s per step at D16 and 4.88 s to
  3.47 s at D32.  The same elements are combined in the same order: five CPU
  cases are bit-identical to `0.2.0`, and on CUDA the body force stays within
  1e-14 over the six-period D16 run with the same CG iteration counts.
- **Banded factorisation of `K`.**  `K = B G^-1 B^T` has 147 non-zeros per row
  on the sphere benchmark (1.5% of the matrix at D32) and was formed, factorised
  and inverted as a dense matrix every step for a moving body.  It is now
  reordered to a band and factorised block by block.  CPU, each operation timed
  alone: rebuild at D32 (9,651 constraints) 10.2 s to 0.83 s, at D16 0.48 s to
  0.16 s, at D8 no change; one projection at D32 43.9 ms to 24.7 ms; stored
  factor at D32 711 MiB to 167 MiB.  CUDA at D16, first 40 steps of the
  benchmark with the correction: 69.0 s to 58.9 s, and 34.9 s to 25.4 s with
  `cg_reference_speed = 0.02`.  CUDA at D32, first 5 steps with the
  correction and that floor: 19.7 s against 67.0 s with the dense inverse
  (rebuilds 5.4 s against 49.1 s), body force within 1.1e-12.  At that size
  `"auto"` of `0.2.0` kept the dense factor on the host, where one solve with
  `K` takes 1.1 s; it takes 1.3 ms now.
- The projection of the constrained CG applies `B`, the solve with `K` and
  `B^T` on the edges `B` touches only (48,078 of 3,637,824 at D32); bit-identical
  to the product with whole edge vectors.

### Added

- **Optional mixed-precision Helmholtz solve**: `solver.cg_precision = "mixed"`
  (`--cg-precision mixed`; default `"float64"`).  The CG iterations run in
  float32 on float32 copies of the operator factors inside a float64
  refinement loop; the stopping test is evaluated on the float64 residual, and
  cycles that stop converging in float32 continue in float64.  Six-period
  benchmark on CUDA, default against mixed, one run after the other: D32
  12,112 s to 6,908 s of stepping (1.75 times), D16 735 s to 736 s (no gain).  Body force
  within 4.5e-7 (D16) and 3.8e-6 (D32) of the float64 run; error figures change
  by at most 5.3e-5 percentage points.  It needs more device memory, not less
  (the float32 values are kept next to the float64 ones), and is not available
  with the `openmp` CPU backend, with the K-matrix correction or with
  `runtime.precision = "float32"`.  Without the floor it was slower than
  float64 at D16 in a trial; it was validated with the floor only.

### Compatibility

- Result schema 8 and checkpoint schema 6 (new key `solver.cg_precision`).
- A checkpoint records the hashes of the solver source and is resumed only by
  the same source, as before; checkpoints of `0.2.0` are therefore not resumed
  by this source.
- A case that set `solver.cg_reference_speed` keeps its meaning.  A case of an
  oscillating sphere in fluid at rest that did not set it now runs with the
  floor; `"cg_reference_speed": 0` restores the run of `0.2.0`.

### Validation

- Six-period benchmark runs at D16 and D32 on CUDA with the solver source of
  commit `9a37986`: default (automatic floor), mixed precision, and at D16
  also with the floor switched off.  All pass `pyib-validate`.  Default:
  11.6866% / 3.5912% (D16) and 5.2690% / 2.5299% (D32) for the body-force and
  corrected-pressure errors, the figures of the `0.2.0` runs with the floor.
  Floor off at D16: within 1.6e-11 of the `0.2.0` run without it.
- **D40 was not run with this source.**  A D40 run was stopped at step 1,510
  of 4,200 because it made the workstation unusable for other work.  The D40
  figures in the documents are those of `0.1.0rc2` and `0.2.0`.
- The two commits after `9a37986` change the K-matrix module and one accepted
  value in the case reader and the result validator.  Three bundled examples
  without the correction are bit-identical with `9a37986` and with the released
  source on the CPU; this was not repeated on CUDA.

### Tried and not kept

- Threading the vector updates of the CG on the CPU: no gain measured (they are
  bound by memory bandwidth); reverted.
- General-purpose preconditioners for the Helmholtz solve, trial on the CPU at
  D8 and D16: symmetric Gauss-Seidel and two algebraic multigrid methods of
  `pyamg` need two to three times fewer iterations, each several times more
  expensive, and the total time is longer than with the diagonal
  preconditioner; incomplete LU without fill failed on the singular operator.
- For the K-matrix correction, the inverse of an earlier `K` as preconditioner
  for the current one: 5 to 10 iterations after a marker shift of 0.004 cells
  and 50 to 94 after 0.18 cells.

### Tests

- 77 unit tests on Windows with the OpenMP class skipped (66 in `0.2.0`): index
  lists, automatic floor, mixed precision, banded factor.

## 0.2.0 — 2026-11-22 (changes since `0.1.0rc2`, commit `a7003dd`)

First release after `0.1.0rc2`, tagged `v0.2.0`.  It also carries the CPU
backend work of 2026-10-05 (optional OpenMP CSR product, result schema 6),
which had not been released before; the changes here are built on top of it.
The solver source is that of commit `046b6f5`, with which the validation runs
below were made; the release adds documentation, check records, the version
number and the packaging change to it.

Numbers quoted here were measured on 2026-11-17 on one shared workstation
(i9-9900K, RTX 2080 8 GB, float64), single runs; the six-period validation
reruns and the six-period runs with the stopping floor followed on the same
machine until 2026-11-22.  Conditions and tables are in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) and
[docs/VALIDATION.md](docs/VALIDATION.md).

### License

- PyIB is licensed under the BSD 3-Clause License from 2026-11-17 (`LICENSE`,
  `pyproject.toml`, `CITATION.cff`). The retained manuscript in `paper/` is
  excluded. `0.1.0rc2` as released carried no license.

### Packaging

- Version `0.2.0` (`pyproject.toml`, `pyib.__version__`, `CITATION.cff`).
- The manuscript PDF of `paper/` is no longer part of the source distribution
  or of the source archives of a release (`MANIFEST.in`, `.gitattributes`); it
  stays in the repository.

### Added

- **Two-sided surface-pressure correction** (`ib_pressure_surface.py`,
  `pyib-postprocess --two-sided [--far-gauge D] [--kernel h3|h3s|h4]
  [--surface FILE] [--raw-pressure mesh|lattice]`).  Port of IBFast
  `tools/pressure_lfc.py --two-sided`: triangulated surfaces, open or closed,
  both sides, faces dropped by geometry, consistent triangle winding, optional
  far-field pressure zero.  The existing sphere-exterior correction is unchanged
  and remains the default.  On an IBFast dump of an impulsively started
  zero-thickness disc the port and the IBFast tool agree to 4e-12 in the surface
  pressure.
- **K-matrix force correction** (`ib_constraint.py`, `ib.k_matrix.enabled`,
  `--k-matrix on`; **off by default**).  Port of the constrained Picard
  iteration of IBFast (`ib_update = 'pcg'`): momentum and no-slip solved
  together by projected CG with `K = B G^-1 B^T`.  Optional constraint patches
  (`ib.k_matrix.patch_size`, `ib_patches.py`, port of IBFast
  `tools/make_ib_patches.py`).  On the D8 oscillating sphere the force history
  of PyIB and of IBFast agree to 3.4e-10 over 560 steps.
  See [docs/K_MATRIX.md](docs/K_MATRIX.md).
- **Factored Helmholtz operator** (`solver.operator = "factored"`, new default;
  `"assembled"` keeps the previous single matrix) and in-place CG vector
  updates.  D16 benchmark case: 2.17 times faster on CUDA, 3.6 times on CPU;
  the D32 case now fits an 8 GB card.  Same CG iteration counts; forces differ
  from the previous code by 1e-13 or less (relative) on the compared runs.
- **`threads` CPU backend** (`solver.cpu_sparse_backend = "threads"`): SciPy's
  CSR kernel on a thread pool, bit-identical to SciPy, no compiled extension.
- **Optional floor of the CG stopping test** (`solver.cg_reference_speed`, off
  by default) for bodies moving through fluid at rest: over the first 40 steps
  of the D16 case 3.9 times fewer CG iterations and 3.6 times less time, at a
  force change of 3.6e-7.  Over the six periods of the benchmark the runs take
  1.7 (D16), 2.9 (D32) and 2.4 (D40) times less time; the force errors are
  unchanged at four decimals and the corrected pressure errors change by at
  most 1.3e-4 percentage points.
- **Step-end residual** (`output.residual_state`): field snapshots can keep the
  momentum residual of the finished step (default with the K-matrix correction)
  instead of that of the last inner iteration (default otherwise, as before).
- A bundled K-matrix example, `examples/cpu_oscillating_sphere_d8_k_matrix.json`.
- Tests: `tests/test_ib_pressure_surface.py`, `tests/test_ib_constraint.py`,
  `tests/test_ib_operator.py` (66 tests in total on Windows with the OpenMP class skipped; 71 on Linux
  with the OpenMP extension built, none skipped).
- Documents: `docs/K_MATRIX.md`, `docs/PERFORMANCE.md`, this file.

### Changed

- Result schema 7, checkpoint schema 5: the configuration stored with a run has
  the new keys (`ib.k_matrix`, `solver.operator`, `solver.cg_reference_speed`,
  `output.residual_state`).  Results and checkpoints of earlier schemas stay
  usable with the release that wrote them; they are not migrated.
- `pyib-validate` accepts the new keys and K-matrix runs.  For those the
  per-step force-update count equals the number of inner iterations and a
  projected-CG solve that stops on its stagnation guard is accepted.

### Unchanged, and how that was checked

- With `solver.operator = "assembled"` and the K-matrix correction off, the new
  code gives bit-identical `history.csv` columns and final fields to the
  previous code on the three bundled CPU examples that were compared.
- The sphere-exterior pressure correction (`pyib-postprocess` without
  `--two-sided`) has the same code path as before; its tests pass unchanged.
- The six-period D32 and D40 validation runs were repeated in full with the new
  code (default factored operator, CUDA, an 8 GB workstation GPU) and reproduce
  the archived figures: force harmonic-vector error 5.2690% / 4.1190%,
  corrected surface-pressure error 2.5300% / 2.2224%; body force within
  6.7e-11 / 1.1e-10 of the archived histories over all sampled steps.  Both
  reruns were resumed from checkpoints after interruptions.  See
  [docs/VALIDATION.md](docs/VALIDATION.md) and
  `checks/validation-reruns-20261122.json`.

### Not done

- The standard runner (`pyib-run`) and its load correction are still set up
  for sphere cases only.  This is a limit of the bundled cases, not of the
  method: the solver core takes any set of surface markers with a prescribed
  motion, but no other geometry is bundled, tested or validated in this
  release.  Open surfaces reach the two-sided pressure correction through
  snapshots that carry their own markers and triangles (for example converted
  IBFast dumps).
- No smoothed kernel (`h3s`) in the solver; the pressure tool supports it for
  such snapshots.
- No wall-shear recovery.
- The K-matrix correction was run over six periods at D16 only, not at D32 or
  D40; see docs/VALIDATION.md.
- The D40 case does not fit an 8 GB card with CuPy's default memory pool.  The
  D40 reruns used a capped pool with fallback to direct allocations set up by
  the launching script; PyIB itself has no such option.
- `K` of the K-matrix correction is rebuilt on the host every step for a moving
  body (0.64 s per step at D16); this was not optimised.
