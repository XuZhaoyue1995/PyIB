"""Tests of the factored Helmholtz operator, the threaded CSR backend and the in-place CG."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix, random as sparse_random

from backend import GPU, FP32
import ib_case as C
from ib_cpu_sparse import ThreadedCSR, execution_identity, validate_options
from ib_sparse import FactoredOperator, build_A, build_factored


def small_case(**solver):
    return {
        "schema_version": 1, "name": "operator", "case": {"kind": "fixed_sphere"},
        "mesh": {"kind": "sphere_wake", "cells_per_diameter": 8},
        "physics": {"reynolds": 100.0, "density": 1.0, "inflow_speed": 1.0},
        "time": {"dt": 0.025, "steps": 2, "inner_iterations": 4},
        "ib": {"radius": 0.25, "center": [0.0, 0.0, 0.0], "marker_spacing": 0.0625},
        "solver": {"sparse": True, **solver},
        "output": {"sample_every": 1, "checkpoint_every": 0, "save_field": False},
    }


class ThreadedCSRTests(unittest.TestCase):
    def test_product_equals_scipy_bit_for_bit(self):
        rng = np.random.default_rng(0)
        for dtype in (np.float64, np.float32):
            for index in (np.int32, np.int64):
                matrix = sparse_random(301, 257, density=0.05, random_state=3, format="csr", dtype=dtype)
                matrix = csr_matrix((matrix.data, matrix.indices.astype(index), matrix.indptr.astype(index)),
                                    shape=matrix.shape)
                vector = rng.standard_normal(257).astype(dtype)
                expected = matrix @ vector
                for threads in (1, 2, 4, 7):
                    with self.subTest(dtype=dtype.__name__, index=index.__name__, threads=threads):
                        operator = ThreadedCSR(matrix, threads)
                        np.testing.assert_array_equal(operator @ vector, expected)
                        self.assertEqual(operator.shape, matrix.shape)
                        self.assertEqual(operator.nnz, matrix.nnz)

    def test_empty_rows_and_more_threads_than_rows(self):
        matrix = csr_matrix(([2.0, -1.0, 4.0], ([0, 3, 3], [1, 0, 2])), shape=(5, 3))
        vector = np.array([1.0, 2.0, 3.0])
        for threads in (1, 3, 16):
            np.testing.assert_array_equal(ThreadedCSR(matrix, threads) @ vector, matrix @ vector)
        empty = csr_matrix((4, 3), dtype=np.float64)
        np.testing.assert_array_equal(ThreadedCSR(empty, 2) @ vector, np.zeros(4))

    def test_wrong_vectors_are_rejected(self):
        matrix = csr_matrix(np.eye(4))
        operator = ThreadedCSR(matrix, 2)
        for bad in (np.ones(3), np.ones(4, dtype=np.float32), np.ones((4, 1)), [1.0, 1.0, 1.0, 1.0]):
            with self.assertRaises(ValueError):
                operator @ bad
        with self.assertRaises(ValueError):
            ThreadedCSR(np.eye(4), 2)

    def test_options_and_identity(self):
        validate_options("threads", 8)
        validate_options("threads", 2, precision="float32")
        for backend, threads, extra in (("threads", 0, {}), ("threads", 2, {"device": "cuda"}),
                                        ("threads", 2, {"sparse": False}), ("threads", 257, {}), ("scipy", 2, {})):
            with self.assertRaises(ValueError):
                validate_options(backend, threads, **extra)
        config = C.validate_config({"solver": {"cpu_sparse_backend": "threads", "cpu_sparse_threads": 3}})
        identity = execution_identity(config)
        self.assertEqual((identity["backend"], identity["threads"], identity["actual_threads"]), ("threads", 3, 3))
        self.assertIn("scipy_extension", identity["implementation_sha256"])
        default = execution_identity(C.validate_config({}))
        self.assertNotEqual(identity, default)                     # a checkpoint is not resumed across backends


@unittest.skipIf(GPU or FP32, "CPU float64 unit tests")
class OperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = C.build_runtime(C.validate_config(small_case(operator="assembled")))
        cls.driver, cls.core = cls.runtime.driver, cls.runtime.core
        cls.kw = dict(alpd=cls.driver.ad, visc=cls.driver.visc, rou=cls.driver.rou, dt=cls.runtime.dt)

    def test_default_operator_is_factored_and_assembled_is_selectable(self):
        self.assertEqual(C.validate_config({})["solver"]["operator"], "factored")
        self.assertEqual(self.driver.sparse_operator, "assembled")
        with self.assertRaisesRegex(C.CaseConfigError, "operator"):
            C.validate_config({"solver": {"operator": "dense"}})

    def test_factored_operator_is_the_assembled_one_up_to_round_off(self):
        assembled = build_A(self.core, **self.kw)
        factored = build_factored(self.core, **self.kw)
        self.assertIsInstance(factored, FactoredOperator)
        self.assertEqual(factored.shape, assembled.shape)
        self.assertLess(factored.nnz, 0.3 * assembled.nnz)
        rng = np.random.default_rng(1)
        for _ in range(3):
            vector = rng.standard_normal(self.core.nedge)
            a, b = assembled @ vector, factored @ vector
            self.assertLess(float(np.max(np.abs(a - b)) / np.max(np.abs(a))), 1e-12)
            matrix_free = self.core.flow_mat(vector, **self.kw)
            self.assertLess(float(np.max(np.abs(matrix_free - b)) / np.max(np.abs(matrix_free))), 1e-12)

    def test_factored_operator_without_the_viscous_block(self):
        factored = build_factored(self.core, alpd=0.0)
        self.assertIsNone(factored.viscous)
        vector = np.random.default_rng(2).standard_normal(self.core.nedge)
        reference = self.core.flow_mat(vector, alpd=0.0)
        self.assertLess(float(np.max(np.abs(factored @ vector - reference)) / np.max(np.abs(reference))), 1e-12)

    def test_helm_matvec_masks_dirichlet_edges_for_every_operator_form(self):
        vector = np.random.default_rng(3).standard_normal(self.core.nedge)
        reference = self.driver.helm_matvec(vector, self.runtime.dt)
        self.assertTrue(np.all(reference[self.driver.dir_mask] == 0.0))
        self.assertGreater(int(self.driver.dir_mask.sum()), 0)
        for operator, backend, threads in (("factored", "scipy", 1), ("factored", "threads", 3), ("assembled", "threads", 2)):
            self.driver.enable_sparse(self.runtime.dt, operator=operator, cpu_backend=backend, cpu_threads=threads)
            result = self.driver.helm_matvec(vector, self.runtime.dt)
            self.assertLess(float(np.max(np.abs(result - reference)) / np.max(np.abs(reference))), 1e-12)
        self.driver.enable_sparse(self.runtime.dt, operator="assembled")

    def test_index_lists_select_what_the_face_masks_select(self):
        core = self.core
        m1 = np.asarray(core.m1)
        np.testing.assert_array_equal(core.m1_idx, np.nonzero(m1)[0])
        np.testing.assert_array_equal(core.b_idx, np.nonzero(~m1)[0])
        np.testing.assert_array_equal(core.c1_all, core.F2C[:, 0])
        np.testing.assert_array_equal(core.c2_m1, core.F2C[m1, 1])
        self.assertGreater(core.b_idx.size, 0)
        self.assertEqual(core.m1_idx.size + core.b_idx.size, core.nface)

    def test_face_operators_equal_their_boolean_mask_form_bit_for_bit(self):
        # The operators gather with index lists built once; these are the expressions
        # with boolean masks that they replaced.
        core = self.core
        m1, F2C = core.m1, core.F2C
        rng = np.random.default_rng(4)
        face = rng.standard_normal(core.nface)
        cellvec = rng.standard_normal((core.ncell, 3))
        cell = rng.standard_normal(core.ncell)
        cdiv = (np.bincount(F2C[:, 0], face, minlength=core.ncell)
                - np.bincount(F2C[m1, 1], face[m1], minlength=core.ncell))
        np.testing.assert_array_equal(core.cdiv(face), cdiv)
        integr = (cellvec[F2C[:, 0]] * core.rf1).sum(axis=1)
        integr[m1] -= (cellvec[F2C[m1, 1]] * core.rf2[m1]).sum(axis=1)
        np.testing.assert_array_equal(core.integr_c2f(cellvec), integr)
        interp = np.empty((core.ncell, 3))
        for d in range(3):
            interp[:, d] = (np.bincount(F2C[:, 0], face * core.rf1[:, d], minlength=core.ncell)
                            - np.bincount(F2C[m1, 1], face[m1] * core.rf2[m1, d], minlength=core.ncell))
        np.testing.assert_array_equal(core.interp_f2c(face), interp * core.vol_ci[:, None])
        jump = np.empty(core.nface)
        jump[m1] = cell[F2C[m1, 1]] - cell[F2C[m1, 0]]
        jump[~m1] = -cell[F2C[~m1, 0]]
        np.testing.assert_array_equal(core.cgrad_cellscalar(cell), jump)

    def test_mask_positions_follow_a_replaced_mask(self):
        driver = self.driver
        original = driver.dir_mask
        first = driver._mask_index("dir_mask")
        np.testing.assert_array_equal(first, np.nonzero(original)[0])
        self.assertIs(driver._mask_index("dir_mask"), first)
        try:
            replaced = np.zeros_like(original)
            replaced[:3] = True
            driver.dir_mask = replaced
            np.testing.assert_array_equal(driver._mask_index("dir_mask"), [0, 1, 2])
        finally:
            driver.dir_mask = original
        np.testing.assert_array_equal(driver._mask_index("dir_mask"), np.nonzero(original)[0])

    def test_threads_backend_reproduces_scipy_runs_bit_for_bit(self):
        results = {}
        for name, solver in (("scipy", {}), ("threads", {"cpu_sparse_backend": "threads", "cpu_sparse_threads": 3})):
            runtime = C.build_runtime(C.validate_config(small_case(**solver)))
            s, s_old, vc = C._initial_state(runtime)
            for _ in range(2):
                s, vc, s_old = runtime.driver.step(s, s_old, runtime.dt, dt_old=runtime.dt, inner=4)
            results[name] = (s.copy(), runtime.driver.ib_force_L.copy(), runtime.driver.helmholtz_iterations_last_step)
        np.testing.assert_array_equal(results["scipy"][0], results["threads"][0])
        np.testing.assert_array_equal(results["scipy"][1], results["threads"][1])
        self.assertEqual(results["scipy"][2], results["threads"][2])

    def test_assembled_and_factored_steps_agree_to_solver_round_off(self):
        results = {}
        for operator in ("assembled", "factored"):
            runtime = C.build_runtime(C.validate_config(small_case(operator=operator)))
            s, s_old, vc = C._initial_state(runtime)
            iterations = []
            for _ in range(2):
                s, vc, s_old = runtime.driver.step(s, s_old, runtime.dt, dt_old=runtime.dt, inner=4)
                iterations.append(runtime.driver.helmholtz_iterations_last_step)
            results[operator] = (s.copy(), vc.copy(), iterations)
        self.assertEqual(results["assembled"][2], results["factored"][2])
        velocity = results["assembled"][1]
        self.assertLess(float(np.max(np.abs(velocity - results["factored"][1])) / np.max(np.abs(velocity))), 1e-8)

    def test_step_end_residual_is_closer_to_a_gradient_than_the_last_inner_one(self):
        # The curl-curl solve leaves dt * grad(p) in the cell residual.  The residual kept from the
        # start of the last inner iteration still contains what that iteration removed (with the
        # K-matrix correction also the last force update); the residual of the finished step does not.
        # Closed box, fluid at rest (the benchmark set-up at D = 8h): with inflow/outflow boundaries
        # the boundary update keeps a residual near the outer boundary that no inner iteration removes.
        def circulation(step_end):
            config = {
                "schema_version": 1, "name": "residual", "case": {"kind": "oscillating_sphere"},
                "mesh": {"kind": "sphere_concentric", "cells_per_diameter": 8},
                "physics": {"reynolds": 0.2, "density": 1.0, "inflow_speed": 0.0},
                "time": {"dt": 0.0062333187571226, "steps": 2, "inner_iterations": 2},
                "ib": {"radius": 0.25, "center": [0.0, 0.0, 0.0], "marker_spacing": 0.0625,
                       "k_matrix": {"enabled": True},
                       "motion": {"kind": "oscillation", "axis": [1.0, 0.0, 0.0],
                                  "amplitude": 0.0055555555555555558, "frequency": 0.57295779513082334,
                                  "phase": -1.5707963267948966}},
                "solver": {"cg_check_interval": 1, "cg_max_iterations": 1000},
                "output": {"residual_state": "step_end" if step_end else "last_inner"},
            }
            runtime = C.build_runtime(C.validate_config(config))
            driver = runtime.driver
            self.assertEqual(driver.residual_step_end, step_end)
            s, s_old, vc = C._initial_state(runtime)
            for _ in range(2):
                s, vc, s_old = driver.step(s, s_old, runtime.dt, dt_old=runtime.dt, inner=2)
            edge = runtime.core.rot(runtime.core.integr_c2f(driver.last_momentum_residual))
            edge[driver.dir_mask] = 0.0
            return float(np.linalg.norm(edge))
        last_inner, step_end = circulation(False), circulation(True)
        self.assertLess(step_end, 0.2 * last_inner)

    def test_residual_state_defaults(self):
        explicit = C.build_runtime(C.validate_config(small_case()))
        self.assertFalse(explicit.driver.residual_step_end)             # as before
        config = small_case(); config["output"]["residual_state"] = "step_end"
        self.assertTrue(C.build_runtime(C.validate_config(config)).driver.residual_step_end)
        with self.assertRaisesRegex(C.CaseConfigError, "residual_state"):
            bad = small_case(); bad["output"]["residual_state"] = "final"
            C.validate_config(bad)


@unittest.skipIf(GPU or FP32, "CPU float64 unit tests")
class MixedPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = C.build_runtime(C.validate_config(small_case(cg_precision="mixed", cg_check_interval=1)))
        cls.driver, cls.core = cls.runtime.driver, cls.runtime.core

    def test_option_and_its_restrictions(self):
        self.assertEqual(C.validate_config({})["solver"]["cg_precision"], "float64")
        self.assertEqual(C.validate_config(small_case(cg_precision="mixed"))["solver"]["cg_precision"], "mixed")
        with self.assertRaisesRegex(C.CaseConfigError, "cg_precision"):
            C.validate_config(small_case(cg_precision="float32"))
        with self.assertRaisesRegex(C.CaseConfigError, "openmp"):
            C.validate_config(small_case(cg_precision="mixed", cpu_sparse_backend="openmp", cpu_sparse_threads=2))
        with self.assertRaisesRegex(C.CaseConfigError, "k_matrix"):
            config = small_case(cg_precision="mixed")
            config["ib"]["force_mode"] = "accumulated_explicit"
            config["ib"]["k_matrix"] = {"enabled": True}
            C.validate_config(config)
        with self.assertRaisesRegex(C.CaseConfigError, "float64"):
            config = small_case(cg_precision="mixed")
            config["runtime"] = {"device": "cpu", "precision": "float32"}
            C.validate_config(config)
        with self.assertRaises(ValueError):
            self.driver.enable_sparse(self.runtime.dt, operator="factored", cg_precision="single")
        self.driver.enable_sparse(self.runtime.dt, operator="factored", cg_precision="mixed")

    def test_single_precision_operator_shares_the_index_arrays(self):
        double, single = self.driver.Asp, self.driver.Asp_single
        self.assertEqual(self.driver.cg_precision, "mixed")
        for a, b in zip(double.factors(), single.factors()):
            self.assertEqual(b.dtype, np.float32)
            self.assertEqual(a.dtype, np.float64)
            self.assertTrue(np.shares_memory(a.indices, b.indices))
            self.assertTrue(np.shares_memory(a.indptr, b.indptr))
            np.testing.assert_array_equal(b.data, a.data.astype(np.float32))

    def _problem(self, seed):
        driver = self.driver
        truth = np.random.default_rng(seed).standard_normal(self.core.nedge)
        truth[driver.dir_mask] = 0.0
        rhs = driver.helm_matvec(truth, self.runtime.dt)
        return rhs, np.zeros(self.core.nedge)

    def test_mixed_solve_meets_the_double_precision_stopping_test(self):
        driver = self.driver
        rhs, start = self._problem(7)
        x, iterations = driver.helm_solve(rhs, start, self.runtime.dt)
        self.assertTrue(driver.last_helm_converged)
        self.assertLessEqual(driver.last_helm_tolerance_ratio, 1.0)
        self.assertGreater(driver.last_helm_cycles, 1)                 # nine decades need more than one float32 cycle
        self.assertEqual(iterations, driver.last_helm_m)
        residual = rhs - driver.helm_matvec(x, self.runtime.dt)
        self.assertLess(float(np.linalg.norm(residual) / np.linalg.norm(rhs)), 1e-7)
        driver.cg_precision = "float64"
        try:
            reference, _ = driver.helm_solve(rhs, start, self.runtime.dt)
        finally:
            driver.cg_precision = "mixed"
        image = driver.helm_matvec(x - reference, self.runtime.dt)     # compare through the operator: gauge-free
        self.assertLess(float(np.linalg.norm(image) / np.linalg.norm(rhs)), 1e-7)

    def test_cycles_that_stop_converging_in_single_precision_continue_in_double(self):
        driver = self.driver
        rhs, start = self._problem(8)

        class Scaled:                                                   # a wrong single-precision operator: 3 A
            def __init__(self, operator):
                self.operator = operator

            def __matmul__(self, vector):
                return np.float32(3.0) * (self.operator @ vector)

        original = driver.Asp_single
        driver.Asp_single = Scaled(original)
        driver.__dict__.pop("mixed_double_cycles", None)
        try:
            x, _ = driver.helm_solve(rhs, start, self.runtime.dt)
        finally:
            driver.Asp_single = original
        self.assertTrue(driver.last_helm_converged)
        self.assertGreaterEqual(driver.mixed_double_cycles, 1)
        residual = rhs - driver.helm_matvec(x, self.runtime.dt)
        self.assertLess(float(np.linalg.norm(residual) / np.linalg.norm(rhs)), 1e-7)

    def test_mixed_run_follows_the_float64_run(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temporary:
            double = C.run_case(small_case(), Path(temporary) / "a", quiet=True)
            mixed = C.run_case(small_case(cg_precision="mixed"), Path(temporary) / "b", quiet=True)
        for a, b in zip(double.history, mixed.history):
            self.assertLess(abs(a["body_force_x"] - b["body_force_x"]), 1e-6 * abs(a["body_force_x"]))
            self.assertLessEqual(b["helmholtz_tolerance_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
