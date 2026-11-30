"""NumPy/CuPy driver for boundary conditions, CG solves and IB time integration.

The stream-function formulation, time discretization and force lifecycle are
covered by operator, manufactured-solution and trajectory regression checks.
"""
import numpy as np
import os

from backend import xp, GPU, FP32, asreal, real, asnumpy   # numpy/cupy; FP32; real = working dtype
from ib_core_np import IBCore

# cupy's default memory pool retains freed blocks AND fragments during the cold
# first-step CG (1000s of iterations) -> peak balloons to ~8GB for a working set of
# ~3GB.  Periodically releasing free blocks keeps the peak ~= the live set, which is
# what lets a finer mesh fit on a small GPU.  No-op on CPU.
if GPU:
    import cupy as _cp
    _mempool = _cp.get_default_memory_pool()
    def free_gpu_pool():
        _mempool.free_all_blocks()
else:
    def free_gpu_pool():
        pass


_CG_KERNELS = None


def _cg_kernels():
    """CUDA kernels for the two vector updates of one CG iteration.

    The NumPy/CuPy expression form of these updates launches about ten small
    kernels and allocates four edge vectors per iteration; fused and in place
    it is two launches and no allocation.  Multiply-add contraction is switched
    off so that every element sees the same multiply and add as before.
    """
    global _CG_KERNELS
    if _CG_KERNELS is None:
        update = _cp.ElementwiseKernel(
            "T pp, T w, T prec, T eta, T den, T inf", "T x, T r, T z",
            "T a = eta / ((den != 0) ? den : inf); x = x + a * pp; r = r - a * w; z = r * prec;",
            "pyib_cg_update", options=("--fmad=false",))
        direction = _cp.ElementwiseKernel(
            "T z, T eta_new, T eta, T inf", "T pp",
            "T b = eta_new / ((eta != 0) ? eta : inf); pp = z + b * pp;",
            "pyib_cg_direction", options=("--fmad=false",))
        _CG_KERNELS = (update, direction)
    return _CG_KERNELS


# ---------------------------------------------------------------------------
# [1] CG elliptic solver  (Helm_s/CG_m with flow_mat as the matrix-free matvec)
# ---------------------------------------------------------------------------
def apply_A(core, pp, dir_mask, **kw):
    """Elliptic operator A = flow_mat + DirBC_s (zero residual at Dirichlet edges)."""
    w = core.flow_mat(pp, **kw)
    w[dir_mask] = 0.0
    return w


def cg_solve(core, b, dir_mask, tol=1e-10, maxiter=3000, prec=None, **kw):
    """Preconditioned CG for A x = b on the non-Dirichlet edge subspace.
    Returns (x, iters, rel_residual).  prec = diagonal preconditioner (None -> identity)."""
    if prec is None:
        prec = np.ones(core.nedge)
    x = np.zeros(core.nedge)
    b = b.copy(); b[dir_mask] = 0.0
    r = b - apply_A(core, x, dir_mask, **kw)        # x0 = 0
    r[dir_mask] = 0.0
    z = r * prec
    p = z.copy()
    eta = z.dot(r)
    eta0 = max(eta, 1e-300)
    last = 1.0
    m = 0
    for m in range(1, maxiter + 1):
        w = apply_A(core, p, dir_mask, **kw)
        denom = p.dot(w)
        if denom == 0.0:
            break
        alf = eta / denom
        x += alf * p
        r -= alf * w
        z = r * prec
        eta_new = z.dot(r)
        last = abs(r.dot(r)) / (b.dot(b) + 1e-300)
        if last < tol * tol:
            break
        p = z + (eta_new / eta) * p
        eta = eta_new
    return x, m, np.sqrt(last)


def boundary_edge_mask(core, lo=-1.0, hi=1.0, eps=1e-9):
    """Edges on the domain box faces (|coord| at lo/hi) -> Dirichlet for the test."""
    e = core.epos
    on = np.zeros(core.nedge, dtype=bool)
    for k in range(3):
        on |= (np.abs(e[:, k] - lo) < eps) | (np.abs(e[:, k] - hi) < eps)
    return on


def diag_preconditioner(core, dir_mask):
    """Diagonal preconditioner (Helm_s): qf=(rf.nf)/Af^2 ; prec=sumup_F2E(qf); invert.
    sumup_F2E[e] = sum over faces touching e of qf[f]  (|fe_sign|, unsigned face->edge sum)."""
    qf = (core.rf * core.nf).sum(axis=1) / (core.Af * core.Af)
    # SUMUP_F2E over the flat link_fe (unsigned face->edge sum)
    prec = xp.bincount(core.lf_edge, xp.abs(core.fe_sign_link) * qf[core.lf_face], minlength=core.nedge)
    prec[dir_mask] = 0.0
    inv = xp.zeros(core.nedge, dtype=real)
    nz = prec != 0.0
    inv[nz] = 1.0 / prec[nz]
    return inv


# ---------------------------------------------------------------------------
# [2][3] full FlowSolve_exp_3 driver: ghost cells + stream-function BC + CN time loop
# ---------------------------------------------------------------------------
class Driver:
    """Crank-Nicolson stream-function/vorticity stepper with optional immersed
    forcing. Ghost cell per boundary face; BC families 1..6 = INLET/OUTLET/TOP/BOT/
    FRONT/BACK (matches make_euler _outer_box_boundary_faces + BC_IC.txt)."""

    # Class defaults also support small injected research/test drivers that do
    # not construct a mesh through __init__.
    cg_max_iterations = 1000
    fail_on_cg_nonconvergence = False
    cg_precision = "float64"            # "mixed": float32 CG inside float64 refinement (enable_sparse)
    Asp_single = None                   # float32 copy of the sparse operator of a mixed solve
    mixed_inner_reduction = 1e-4        # residual reduction asked of one float32 cycle
    mixed_max_cycles = 50

    def __init__(self, core, mesh, visc, rou=1.0, ac=0.5, ad=0.5, *,
                 cg_max_iterations=1000, fail_on_cg_nonconvergence=False):
        self.core = core
        # Momentum is dimensional: rou is density and visc is dynamic
        # viscosity (mu = rho * nu), not kinematic viscosity.
        self.visc = visc; self.rou = rou; self.ac = ac; self.ad = ad
        self.bc_edge = xp.asarray(mesh.bc_edge)
        self.bc_face = xp.asarray(mesh.bc_face)
        bf = xp.where(~core.m1)[0]                       # boundary faces
        self.bf = bf
        self.nghost = int(bf.shape[0])
        self.face_ghost = xp.full(core.nface, -1, dtype=xp.int64)
        self.face_ghost[bf] = core.ncell + xp.arange(self.nghost)
        self.F2C_ext = core.F2C.copy()
        self.F2C_ext[bf, 1] = self.face_ghost[bf]
        self.bf_fam = self.bc_face[bf]                  # 1..6 per boundary face
        self.inlet_edges = self.bc_edge == 1            # LINEAR stream BC
        self.dir_mask = xp.isin(self.bc_edge, xp.asarray([3, 4, 5, 6]))   # FIXED -> DirBC_s residual zero
        self.prec = diag_preconditioner(core, self.dir_mask)
        self.Asp = None                                 # optional sparse matrix for fast CG matvec
        self.sparse_operator = None                     # 'assembled' or 'factored' once enable_sparse ran
        self.ib = None                                  # optional immersed body (set_ib)
        self.ib_kmatrix = None                          # optional constrained force update (set_k_matrix)
        self.residual_step_end = False                  # True: keep the residual of the finished step
        self.cg_xnorm_min = 0.0                         # lower bound of |psi|^2 in the absolute part of the CG stopping test
        self.ib_alpha = 1.0                             # IB force amplification (compensate Helm^-1 attenuation)
        self.ib_implicit = False                        # True -> solve M f = rhs (coef matrix) instead of explicit f=rhs
        self._step_count = 0                            # for cold-start handling
        self.cold_cg = 0                                # >0: cap CG iters for the first 3 steps (limits cold-CG pool
        #                                                 fragmentation so fine meshes fit a small GPU; transient only)
        self.free_each_step = False                     # >0 GPU mesh: release cupy pool each step (cap cross-step growth)
        self.cavity = False                             # lid-driven cavity BC (no-slip walls + moving lid) instead of inlet/outlet
        self.motion = None                              # optional prescribed kinematics (ib_kinematics), updates markers each step
        self.time = 0.0                                 # physical time, advanced by each step()
        self.last_helm_m = 0                            # iterations in the most recent Helmholtz solve
        self.helmholtz_iterations_last_step = 0         # maximum over all inner solves in one physical step
        self.cg_max_iterations = self._positive_cg_limit(cg_max_iterations)
        if not isinstance(fail_on_cg_nonconvergence, (bool, np.bool_)):
            raise ValueError("fail_on_cg_nonconvergence must be a boolean")
        self.fail_on_cg_nonconvergence = bool(fail_on_cg_nonconvergence)
        self.last_helm_rel_residual = 0.0
        self.last_helm_tolerance_ratio = 0.0
        self.last_helm_converged = True
        self.helmholtz_relative_residual_last_step = 0.0
        self.helmholtz_tolerance_ratio_last_step = 0.0
        self.helmholtz_converged_last_step = True
        self.last_face_flux = None                     # final accepted velocity flux, no extra reconstruction
        self.last_momentum_residual = None             # final inner residual before the curl-curl correction
        self.last_step_dt = None                       # residual / dt has pressure-gradient units
        self.cg_check_interval = int(
            os.environ.get("IB_CG_CHECK_INTERVAL", "20" if GPU else "1")
        )
        if self.cg_check_interval <= 0:
            raise ValueError("IB_CG_CHECK_INTERVAL must be a positive integer")

    def set_cavity(self, U_lid=1.0, spanwise_zerograd=True):
        """Lid-driven cavity: psi=0 (Dirichlet) on ALL boundary edges (walls are
        streamlines); the y=max wall is the moving lid (u=U_lid), the z-faces (thin
        spanwise slab) are ZEROGRAD by default for quasi-2D; pass
        spanwise_zerograd=False for six no-slip walls. Boundary
        faces are classified BY POSITION (robust to the family numbering).  Ghia 1982."""
        self.cavity = True
        self.U_lid = float(U_lid)
        self._lid_vec = xp.asarray([U_lid, 0.0, 0.0], dtype=real)
        self.inlet_edges = xp.zeros(self.core.nedge, dtype=bool)   # no inlet
        self.dir_mask = self.bc_edge > 0                           # psi=0 on every wall edge
        self.prec = diag_preconditioner(self.core, self.dir_mask)
        # classify boundary faces by position: lid=y-max, z-faces=spanwise slab, rest=no-slip
        import numpy as _np
        fp = _np.asarray(asnumpy(self.core.fpos)); bf = asnumpy(self.bf)
        fy = fp[bf, 1]; fz = fp[bf, 2]
        tol = 1e-6 + 1e-3 * (fy.max() - fy.min())
        self._lid_m = xp.asarray(fy > fy.max() - tol)
        z_faces = (fz < fz.min() + tol) | (fz > fz.max() - tol)
        if not spanwise_zerograd:
            z_faces = _np.zeros_like(z_faces, dtype=bool)
        self._zf_m = xp.asarray(z_faces)
        return self

    def set_ib(self, ib, markers, ds, vel_desired, force_mode='replacement'):
        """Attach an immersed body (ib_immersed.ImmersedBoundary).  markers (M,3),
        ds (M,) cube root of marker integration volume, vel_desired (M,3)
        prescribed marker velocity. Surface spacing and ds need not coincide.
        For a moving body, update markers/vel_desired before each step()."""
        # ``fortran_accumulated`` is retained only as a compatibility alias for
        # archived runs.  New Python-facing code uses the method-based name.
        if force_mode not in {
            'replacement', 'accumulated_explicit', 'fortran_accumulated'
        }:
            raise ValueError(f'unsupported IB force_mode: {force_mode!r}')
        self.ib = ib
        self.ib_markers = asreal(markers)
        self.ib_ds = asreal(ds)
        self.ib_vel = asreal(vel_desired)
        self.ib_force_mode = force_mode
        self.ib_force_E = xp.zeros((self.core.ncell, 3), dtype=self.core.cpos.dtype)
        self.ib_force_L = xp.zeros_like(self.ib_vel)
        self.ib_force_increment_E = xp.zeros_like(self.ib_force_E)
        self.ib_force_increment_L = xp.zeros_like(self.ib_force_L)
        self.ib_force_update_count = 0
        self.ib_force_updates_last_step = 0
        return self

    def ib_state_dict(self):
        '''Return persistent IB state as detached CPU data for np.savez.'''
        if self.ib is None:
            return None
        return {
            'force_mode': self.ib_force_mode,
            'force_E': asnumpy(self.ib_force_E).copy(),
            'force_L': asnumpy(self.ib_force_L).copy(),
            'force_update_count': int(self.ib_force_update_count),
        }

    def load_ib_state_dict(self, state):
        '''Restore persistent IB state after set_ib has been called.'''
        if self.ib is None:
            raise RuntimeError('set_ib must be called before loading IB state')
        mode = str(state['force_mode'])
        if mode != self.ib_force_mode:
            raise ValueError(
                f'IB force-mode mismatch: checkpoint={mode!r}, run={self.ib_force_mode!r}'
            )
        force_E = xp.asarray(state['force_E'], dtype=self.ib_force_E.dtype)
        force_L = xp.asarray(state['force_L'], dtype=self.ib_force_L.dtype)
        if force_E.shape != self.ib_force_E.shape:
            raise ValueError(
                f'Eulerian IB-force shape mismatch: {force_E.shape} != {self.ib_force_E.shape}'
            )
        if force_L.shape != self.ib_force_L.shape:
            raise ValueError(
                f'Lagrangian IB-force shape mismatch: {force_L.shape} != {self.ib_force_L.shape}'
            )
        self.ib_force_E = force_E.copy()
        self.ib_force_L = force_L.copy()
        self.ib_force_increment_E = xp.zeros_like(self.ib_force_E)
        self.ib_force_increment_L = xp.zeros_like(self.ib_force_L)
        self.ib_force_update_count = int(state.get('force_update_count', 0))
        self.ib_force_updates_last_step = 0
        return self

    def set_motion(self, motion, t0=0.0):
        """Attach prescribed kinematics (ib_kinematics object: motion(t) ->
        (markers, vel)).  Each step() advances the clock to t+dt and sets
        ib_markers/ib_vel at the NEW time level (Fortran updates the mesh before
        the force calc).  The implicit coef matrix M = interp.spread depends on
        the marker positions, so it is invalidated (rebuilt) every step."""
        self.motion = motion
        self.time = float(t0)
        return self

    def enable_sparse(self, dt, *, cpu_backend="scipy", cpu_threads=1, operator="assembled",
                      cg_precision="float64"):
        """Assemble flow_mat as a constant sparse operator; CG then uses A@p (fast matvec)
        instead of the python operator chain.  CG (not direct LU) because the stream-
        function operator has a gauge null space that LU can't factor but CG handles.

        ``operator='assembled'`` is the single product matrix (about 120 non-zeros per
        edge); ``'factored'`` keeps the three factors of ib_sparse.build_factored (about
        23 per edge in total): the same operator up to round-off."""
        from ib_sparse import build_A, build_factored
        from ib_cpu_sparse import validate_options, OpenMPCSR, ThreadedCSR
        validate_options(cpu_backend, cpu_threads, device="cuda" if GPU else "cpu",
                         precision="float32" if FP32 else "float64")
        if operator not in {"assembled", "factored"}:
            raise ValueError("operator must be 'assembled' or 'factored'")
        if cg_precision not in {"float64", "mixed"}:
            raise ValueError("cg_precision must be 'float64' or 'mixed'")
        if cg_precision == "mixed" and (FP32 or cpu_backend == "openmp"):
            raise ValueError("cg_precision='mixed' needs float64 working precision and the scipy or threads CPU backend")

        def single(matrix):
            # float32 values on the index arrays of the float64 matrix (no second copy of the indices)
            if GPU:
                import cupyx.scipy.sparse as csp
                return csp.csr_matrix((matrix.data.astype(xp.float32), matrix.indices, matrix.indptr), shape=matrix.shape)
            import scipy.sparse as sp
            return sp.csr_matrix((matrix.data.astype(np.float32), matrix.indices, matrix.indptr),
                                 shape=matrix.shape, copy=False)

        def wrap(matrix):
            if cpu_backend == "openmp":
                return OpenMPCSR(matrix, cpu_threads)
            if cpu_backend == "threads":
                return ThreadedCSR(matrix, cpu_threads)
            return matrix

        kw = dict(alpd=self.ad, visc=self.visc, rou=self.rou, dt=dt)
        self.cg_precision = cg_precision
        self.Asp_single = None
        if operator == "factored":
            factored = build_factored(self.core, **kw)
            if cg_precision == "mixed":
                from ib_sparse import FactoredOperator
                self.Asp_single = FactoredOperator(*(
                    None if matrix is None else wrap(single(matrix))
                    for matrix in (factored.rot_integr, factored.viscous, factored.interp_curl)))
            factored.rot_integr = wrap(factored.rot_integr)
            factored.interp_curl = wrap(factored.interp_curl)
            if factored.viscous is not None:
                factored.viscous = wrap(factored.viscous)
            self.Asp = factored
        else:
            assembled = build_A(self.core, **kw)
            if cg_precision == "mixed":
                self.Asp_single = wrap(single(assembled))
            self.Asp = wrap(assembled)
        self.sparse_operator = operator
        return self

    def set_k_matrix(self, correction):
        """Attach the optional constrained force update (ib_constraint.KMatrixCorrection).
        With None (default) the explicit update of the selected force mode is used."""
        if correction is not None and self.ib is None:
            raise RuntimeError("set_ib must be called before set_k_matrix")
        self.ib_kmatrix = correction
        return self

    def _mask_index(self, name):
        """Positions selected by the boolean attribute ``name``, built once per mask object.

        ``vector[mask] = value`` makes the backend turn the mask into a position list
        every time (on CUDA with a scan and a size read-back); inside the CG that cost
        as much as one factor product on a small mesh.  The masks of a driver are
        replaced as a whole when the boundary conditions change, never edited in
        place, so the list is cached against the identity of the mask.
        """
        mask = getattr(self, name)
        cache = self.__dict__.setdefault("_mask_index_cache", {})
        hit = cache.get(name)
        if hit is None or hit[0] is not mask:
            hit = (mask, xp.nonzero(mask)[0])
            cache[name] = hit
        return hit[1]

    def helm_matvec(self, vector, dt):
        """Helmholtz operator with zero rows at the Dirichlet edges (the CG operator)."""
        if self.Asp is not None:
            out = self.Asp @ vector
        else:
            out = self.core.flow_mat(vector, alpd=self.ad, visc=self.visc, rou=self.rou, dt=dt)
        out[self._mask_index("dir_mask")] = 0.0
        return out

    def momentum_residual(self, res_c0, U, vc, dt):
        """Cell momentum residual of the state (U, vc) with the held IB force.  After the
        last inner solve it is dt times the pressure gradient left by the curl-curl solve."""
        core = self.core
        conv, diff = self.conv_diff(U, vc)
        res_c = res_c0 - self.rou * vc[:core.ncell] - self.ac * dt * self.rou * conv + self.ad * dt * diff
        if self.ib is not None:
            res_c = res_c + dt * self.ib_force_E
        return res_c

    # cell-vec operators on ghost-extended fields ------------------------------
    def cgrad_ext(self, cell_ext_col):   # scalar component (ncell+nghost,)
        return cell_ext_col[self.F2C_ext[:, 1]] - cell_ext_col[self.F2C_ext[:, 0]]

    def wavg_ext(self, cell_ext_col, wf1, wf2):
        return cell_ext_col[self.F2C_ext[:, 0]] * wf1 + cell_ext_col[self.F2C_ext[:, 1]] * wf2

    # BC + velocity ------------------------------------------------------------
    def calc_vel(self, s):
        """BC_s (INLET=LINEAR) -> U=curl(s) -> vc=interp_f2c(U) -> BC_vc ghosts."""
        core = self.core
        s = s.copy()
        inlet = self._mask_index("inlet_edges")
        s[inlet] = core.epos[inlet, 1] * core.te[inlet, 2]
        U = core.curl(s)
        vc = xp.zeros((core.ncell + self.nghost, 3), dtype=real)
        vc[:core.ncell] = core.interp_f2c(U)
        bf = self.bf; c1 = core.F2C[bf, 0]; g = self.face_ghost[bf]
        if self.cavity:
            # lid-driven cavity ghosts: face velocity = 0 (no-slip wall), = (U_lid,0,0)
            # (moving lid), ZEROGRAD on the spanwise z-faces.  ghost = 2*face_target - interior.
            v1 = vc[c1]
            gv = -v1                                     # default no-slip walls: face vel 0
            gv[self._lid_m] = 2.0 * self._lid_vec - v1[self._lid_m]   # moving lid: face vel = U_lid
            gv[self._zf_m] = v1[self._zf_m]              # z-faces: ZEROGRAD (quasi-2D slab)
            vc[g] = gv
            return s, U, vc
        # Geometry and index lists of the two boundary families are constant; they are
        # gathered once (same elements, same order as the boolean selections they replace).
        bc = self.__dict__.get("_boundary_velocity_cache")
        if bc is None or bc["bf"] is not bf or bc["bf_fam"] is not self.bf_fam:
            nf = core.nf[bf]; Af2 = (core.Af[bf] ** 2)[:, None]
            zero = xp.nonzero(self.bf_fam == 1)[0]       # INLET: ZERO tangential velocity
            zg = xp.nonzero(~(self.bf_fam == 1))[0]      # others: ZEROGRAD
            bc = {"bf": bf, "bf_fam": self.bf_fam, "zero": zero, "zg": zg,
                  "g_zero": g[zero], "nf_zero": nf[zero], "Af2_zero": Af2[zero],
                  "g_zg": g[zg], "c1_zg": c1[zg], "nf_zg": nf[zg], "Af2_zg": Af2[zg]}
            self._boundary_velocity_cache = bc
        Uf = U[bf][:, None]
        vc[bc["g_zero"]] = Uf[bc["zero"]] * bc["nf_zero"] / bc["Af2_zero"]
        v1 = vc[bc["c1_zg"]]
        nf_zg = bc["nf_zg"]
        vc[bc["g_zg"]] = v1 + (Uf[bc["zg"]] - (v1 * nf_zg).sum(axis=1, keepdims=True)) * nf_zg / bc["Af2_zg"]
        return s, U, vc

    def conv_diff(self, U, vc):
        """convection_cell + diffusion_cell (conv_id=1: CENTRAL, no cross-diffusion)."""
        core = self.core; ncell = core.ncell
        conv = xp.zeros((ncell, 3), dtype=real); diff = xp.zeros((ncell, 3), dtype=real)
        wf = 0.5 * U                                     # set_conv CENTRAL: wf1=wf2=0.5*U
        for j in range(3):
            rd = self.cgrad_ext(vc[:, j])                # CGRAD(vc_j) with ghost
            diff[:, j] = core.vol_ci * core.cdiv(core.AoL * self.visc * rd)
            vf = self.wavg_ext(vc[:, j], wf, wf)         # WAVG_C2F(vc_j, wf)
            conv[:, j] = core.vol_ci * core.cdiv(vf)
        return conv, diff

    @staticmethod
    def _positive_cg_limit(value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError("cg_max_iterations must be a positive integer")
        return int(value)

    def helm_solve(self, res_e, s, dt, tol1=1e-10, tol2=1e-9, cg_max=None):
        """CG correction from warm start ``s`` and supplied residual ``b-A s``.

        The accepted iterate uses the historical mixed preconditioned stopping
        criterion and check cadence. A final, independently recomputed residual
        records whether it really meets that criterion. ``last_helm_rel_residual``
        is the Euclidean final/initial residual ratio; it is not itself the mixed
        stopping criterion. ``last_helm_tolerance_ratio <= 1`` means that the true
        residual meets the existing mixed tolerance. Strict mode raises on a
        failed true residual, not merely on reaching the iteration limit.
        """
        cg_max = self._positive_cg_limit(
            self.cg_max_iterations if cg_max is None else cg_max
        )
        if not isinstance(self.fail_on_cg_nonconvergence, (bool, np.bool_)):
            raise ValueError("fail_on_cg_nonconvergence must be a boolean")
        if self.cg_precision == "mixed" and self.Asp_single is not None:
            return self._helm_solve_mixed(res_e, s, tol1, tol2, cg_max)
        if FP32:                                          # float32 CG floor ~1e-6; 1e-9 unreachable
            tol1 = max(tol1, 3e-5); tol2 = max(tol2, 3e-5)
        core = self.core
        kw = dict(alpd=self.ad, visc=self.visc, rou=self.rou, dt=dt)
        dirichlet = self._mask_index("dir_mask")
        r = res_e.copy(); r[dirichlet] = 0.0
        initial_l2_squared = r.dot(r)
        x = s.copy()
        pp = r * self.prec
        eta = pp.dot(r); rho0 = eta
        xnorm = x.dot(x) + 1e-16
        if self.cg_xnorm_min > 0.0:
            # Frame-independent floor: without it a body moving through fluid at rest is
            # solved orders of magnitude tighter than the same flow seen from the body.
            xnorm = xp.maximum(xnorm, self.cg_xnorm_min)
        err_tot = xnorm * (tol1 ** 2) + (tol2 ** 2) * rho0
        def finish(iterations, true_residual):
            # One batched device-to-host transfer; no per-edge host copy.
            true_eta = (true_residual * self.prec).dot(true_residual)
            values = np.asarray(asnumpy(xp.stack([
                true_eta, true_residual.dot(true_residual), initial_l2_squared,
                err_tot,
            ])), dtype=float)
            eta_final, l2_final, l2_initial, threshold = values
            finite = bool(np.all(np.isfinite(values)) and np.all(values >= 0.0))
            self.last_helm_m = int(iterations)
            self.last_helm_rel_residual = (
                float(np.sqrt(l2_final / l2_initial)) if finite and l2_initial > 0.0
                else (0.0 if finite and l2_final == 0.0 else float("inf"))
            )
            self.last_helm_tolerance_ratio = (
                float(np.sqrt(eta_final / threshold)) if finite and threshold > 0.0
                else (0.0 if finite and eta_final == 0.0 else float("inf"))
            )
            self.last_helm_converged = bool(finite and eta_final <= threshold)
            if self.fail_on_cg_nonconvergence and not self.last_helm_converged:
                # Preserve useful diagnostics even if step() cannot complete.
                self.helmholtz_iterations_last_step = max(
                    getattr(self, "helmholtz_iterations_last_step", 0), int(iterations)
                )
                self.helmholtz_relative_residual_last_step = max(
                    getattr(self, "helmholtz_relative_residual_last_step", 0.0),
                    self.last_helm_rel_residual,
                )
                self.helmholtz_tolerance_ratio_last_step = max(
                    getattr(self, "helmholtz_tolerance_ratio_last_step", 0.0),
                    self.last_helm_tolerance_ratio,
                )
                self.helmholtz_converged_last_step = False
                raise RuntimeError(
                    "Helmholtz CG did not converge: "
                    f"iterations={iterations}/{cg_max}, "
                    f"true_relative_residual={self.last_helm_rel_residual:.6e}, "
                    f"mixed_tolerance_ratio={self.last_helm_tolerance_ratio:.6e}"
                )
            return x, int(iterations)

        if float(eta) < err_tot:                         # already converged (Helm_s: goto 100)
            return finish(0, r)
        # Convergence cadence is a numerical contract, not merely a device
        # optimization: changing it changes the accepted iterate and therefore
        # the subsequent trajectory.  Publication CPU parity runs set it to 20.
        check = self.cg_check_interval
        infinity = xp.asarray(xp.inf, dtype=r.dtype)
        # The vector updates are done in place: same multiplies and adds per element as
        # x += alf*pp; r -= alf*w; z = r*prec; pp = z + beta*pp, without the temporaries.
        z = xp.empty_like(r)
        if GPU:
            update, direction = _cg_kernels()
        else:
            scratch = np.empty_like(r)
        for m in range(1, cg_max + 1):
            w = (self.Asp @ pp) if self.Asp is not None else core.flow_mat(pp, **kw)
            w[dirichlet] = 0.0
            denominator = pp.dot(w)
            # Exact convergence can precede the next scheduled device check.
            # Keep the converged iterate instead of producing 0/0 and NaNs.
            if GPU:
                update(pp, w, self.prec, eta, denominator, infinity, x, r, z)
            else:
                alf = eta / xp.where(denominator != 0.0, denominator, infinity)
                np.multiply(pp, alf, out=scratch); x += scratch
                np.multiply(w, alf, out=scratch); r -= scratch
                np.multiply(r, self.prec, out=z)
            eta_new = z.dot(r)
            if m % check == 0:
                checked_eta = float(eta_new)
                if not np.isfinite(checked_eta) or checked_eta < err_tot:
                    break
            if GPU:
                direction(z, eta_new, eta, infinity, pp)
            else:
                beta = eta_new / xp.where(eta != 0.0, eta, infinity)
                pp *= beta; pp += z
            eta = eta_new
        # res_e is b-A(s_initial), not b. This form avoids subtracting two
        # separately reconstructed large b/Ax vectors for a warm start.
        correction = x - s
        correction_image = (self.Asp @ correction) if self.Asp is not None else core.flow_mat(correction, **kw)
        true_residual = res_e - correction_image
        true_residual[dirichlet] = 0.0
        return finish(m, true_residual)

    def _cg_cycle(self, operator, prec, r, target, limit, dirichlet):
        """Preconditioned CG from a zero start for ``operator d = r``, in the precision of ``r``.

        Stops when the preconditioned residual ``r.z`` is below ``target`` at a scheduled
        check, or after ``limit`` iterations.  ``r`` is overwritten.  Returns ``(d, iterations)``.
        """
        d = xp.zeros_like(r); z = xp.empty_like(r)
        pp = r * prec
        eta = pp.dot(r)
        infinity = xp.asarray(xp.inf, dtype=r.dtype)
        check = self.cg_check_interval
        if GPU:
            update, direction = _cg_kernels()
        else:
            scratch = np.empty_like(r)
        m = 0
        for m in range(1, int(limit) + 1):
            w = operator @ pp
            w[dirichlet] = 0.0
            denominator = pp.dot(w)
            if GPU:
                update(pp, w, prec, eta, denominator, infinity, d, r, z)
            else:
                alf = eta / xp.where(denominator != 0.0, denominator, infinity)
                np.multiply(pp, alf, out=scratch); d += scratch
                np.multiply(w, alf, out=scratch); r -= scratch
                np.multiply(r, prec, out=z)
            eta_new = z.dot(r)
            if m % check == 0:
                checked_eta = float(eta_new)
                if not np.isfinite(checked_eta) or checked_eta < target:
                    break
            if GPU:
                direction(z, eta_new, eta, infinity, pp)
            else:
                beta = eta_new / xp.where(eta != 0.0, eta, infinity)
                pp *= beta; pp += z
            eta = eta_new
        return d, m

    def _helm_solve_mixed(self, res_e, s, tol1, tol2, cg_max):
        """The Helmholtz solve as float64 iterative refinement around float32 CG.

        The stopping test is the one of ``helm_solve`` and is evaluated on the float64
        residual ``res_e - A (x - s)`` after every cycle, so the accepted iterate meets
        it in double precision.  A cycle runs CG on float32 copies of the operator and
        of the residual and is asked for ``mixed_inner_reduction`` of the residual (or
        for the final threshold, whichever is looser).  If a float32 cycle no longer
        halves the residual the remaining cycles run in float64.  The accepted iterate
        differs from the one of the float64 solve within the stopping tolerance.
        """
        single = xp.float32
        dirichlet = self._mask_index("dir_mask")
        prec = self.prec
        cache = self.__dict__.get("_prec_single")
        if cache is None or cache[0] is not prec:
            cache = (prec, prec.astype(single))
            self._prec_single = cache
        prec_single = cache[1]
        r = res_e.copy(); r[dirichlet] = 0.0
        initial_l2_squared = float(r.dot(r))
        x = s.copy()
        eta = float((r * prec).dot(r))
        xnorm = float(x.dot(x)) + 1e-16
        if self.cg_xnorm_min > 0.0:
            xnorm = max(xnorm, float(self.cg_xnorm_min))
        err_tot = xnorm * (tol1 ** 2) + (tol2 ** 2) * eta
        iterations = 0; cycles = 0; in_single = True
        while eta >= err_tot and iterations < cg_max and cycles < self.mixed_max_cycles:
            cycles += 1
            if in_single:
                target = max(0.25 * err_tot, self.mixed_inner_reduction ** 2 * eta)
                d, m = self._cg_cycle(self.Asp_single, prec_single, r.astype(single), target,
                                      cg_max - iterations, dirichlet)
            else:
                d, m = self._cg_cycle(self.Asp, prec, r, err_tot, cg_max - iterations, dirichlet)
                self.mixed_double_cycles = self.__dict__.get("mixed_double_cycles", 0) + 1
            iterations += m
            x += d
            r = res_e - (self.Asp @ (x - s))
            r[dirichlet] = 0.0
            eta_new = float((r * prec).dot(r))
            if in_single and not eta_new < 0.25 * eta:
                in_single = False
            eta = eta_new
        l2_final = float(r.dot(r))
        finite = bool(np.isfinite(eta) and np.isfinite(l2_final) and eta >= 0.0 and l2_final >= 0.0)
        self.last_helm_m = int(iterations)
        self.last_helm_cycles = int(cycles)
        self.last_helm_rel_residual = (
            float(np.sqrt(l2_final / initial_l2_squared)) if finite and initial_l2_squared > 0.0
            else (0.0 if finite and l2_final == 0.0 else float("inf"))
        )
        self.last_helm_tolerance_ratio = (
            float(np.sqrt(eta / err_tot)) if finite and err_tot > 0.0
            else (0.0 if finite and eta == 0.0 else float("inf"))
        )
        self.last_helm_converged = bool(finite and eta <= err_tot)
        if self.fail_on_cg_nonconvergence and not self.last_helm_converged:
            self.helmholtz_iterations_last_step = max(
                getattr(self, "helmholtz_iterations_last_step", 0), int(iterations))
            self.helmholtz_relative_residual_last_step = max(
                getattr(self, "helmholtz_relative_residual_last_step", 0.0), self.last_helm_rel_residual)
            self.helmholtz_tolerance_ratio_last_step = max(
                getattr(self, "helmholtz_tolerance_ratio_last_step", 0.0), self.last_helm_tolerance_ratio)
            self.helmholtz_converged_last_step = False
            raise RuntimeError(
                "Helmholtz CG (mixed precision) did not converge: "
                f"iterations={iterations}/{cg_max}, cycles={cycles}, "
                f"true_relative_residual={self.last_helm_rel_residual:.6e}, "
                f"mixed_tolerance_ratio={self.last_helm_tolerance_ratio:.6e}"
            )
        return x, int(iterations)

    def step(self, s, s_old, dt, dt_old, inner=3):
        """One fluid step with optional immersed forcing and prescribed motion.

        Returns ``(s_new, vc_new, s_old_new)``. Helmholtz diagnostics aggregate
        all fluid inner solves, independently of history/field output cadence.
        """
        core = self.core; rou = self.rou; ac = self.ac; ad = self.ad
        accumulated = (
            self.ib is not None
            and self.ib_force_mode in {
                'accumulated_explicit', 'fortran_accumulated'
            }
        )
        constrained = self.ib is not None and self.ib_kmatrix is not None
        if constrained and not accumulated:
            raise ValueError('the K-matrix correction requires the accumulated_explicit force mode')
        if constrained and self.ib_implicit:
            raise ValueError('the K-matrix correction replaces the implicit marker solve; set ib_implicit False')
        if accumulated and inner < 2 and not constrained:
            raise ValueError('accumulated_explicit requires at least 2 fluid inner iterations')
        self._step_count += 1
        self.time += dt
        self.helmholtz_iterations_last_step = 0
        self.helmholtz_relative_residual_last_step = 0.0
        self.helmholtz_tolerance_ratio_last_step = 0.0
        self.helmholtz_converged_last_step = True
        self.last_helm_rel_residual = 0.0
        self.last_helm_tolerance_ratio = 0.0
        self.last_helm_converged = True
        self.last_face_flux = None
        self.last_momentum_residual = None
        self.last_step_dt = None
        if self.ib is not None:
            self.ib_force_updates_last_step = 0
        if self.ib is not None and self.motion is not None:
            mk, vel = self.motion(self.time)             # body state at the new time level
            self.ib_markers = asreal(mk)
            self.ib_vel = asreal(vel)
            if self.ib_implicit:
                self.ib.invalidate_implicit()            # M is position-dependent -> rebuild
            if accumulated:
                # The held Lagrangian force follows a moving body.
                self.ib_force_E = self.ib.spread(
                    self.ib_force_L, self.ib_markers, self.ib_ds
                )
        if constrained:
            # B and K = B G^-1 B^T for the marker positions of this step (built once for a
            # fixed body); the held force above is only the initial guess of the multiplier.
            self.ib_kmatrix.begin_step()
        cg = self._positive_cg_limit(self.cg_max_iterations)
        if self.cold_cg and self._step_count <= 3:
            cg = min(self._positive_cg_limit(self.cold_cg), cg)
        # state from current s
        _, U, vc = self.calc_vel(s)
        conv0, diff0 = self.conv_diff(U, vc)
        res_c0 = rou * vc[:core.ncell] - (1 - ac) * dt * rou * conv0 + (1 - ad) * dt * diff0
        # Guess_s
        qe = s.copy()
        s = s + (s - s_old) * dt / dt_old
        s, U, vc = self.calc_vel(s)
        s_old = qe
        for i in range(1, inner + 1):
            conv, diff = self.conv_diff(U, vc)
            res_c = res_c0 - rou * vc[:core.ncell] - ac * dt * rou * conv + ad * dt * diff
            if self.ib is not None:
                if accumulated:
                    # All solves use the currently held total force.
                    res_c = res_c + dt * self.ib_force_E
                else:
                    # Legacy Python path: replace force at every inner iteration.
                    if self.ib_implicit:
                        fE, fL = self.ib.implicit_force(
                            vc[:core.ncell], self.ib_markers, self.ib_vel, dt, self.ib_ds
                        )
                    else:
                        fE, fL = self.ib.direct_force(
                            vc[:core.ncell], self.ib_markers, self.ib_vel, dt, self.ib_ds
                        )
                    # IB interpolation/spreading returns acceleration; the
                    # momentum equation and reported loads require rho * a.
                    self.ib_force_E = (self.rou * self.ib_alpha) * fE
                    self.ib_force_L = (self.rou * self.ib_alpha) * fL
                    self.ib_force_increment_E = self.ib_force_E
                    self.ib_force_increment_L = self.ib_force_L
                    self.ib_force_update_count += 1
                    self.ib_force_updates_last_step += 1
                    res_c = res_c + dt * self.ib_force_E
            if i == inner:
                # Retain the exact final residual, including dt * IB force.
                # Pressure recovery uses residual / dt, as in the IBFast
                # momentum reconstruction. Assignment keeps only a reference.
                self.last_momentum_residual = res_c
            res_f = core.integr_c2f(res_c)
            res_e = core.rot(res_f)
            if constrained:
                # Momentum and no-slip solved together; updates the held force.
                s, helm_m, info = self.ib_kmatrix.inner_iteration(res_e, s, vc, dt)
                self.last_helm_m = int(helm_m)
                self.last_helm_rel_residual = float(info["relative_residual"])
                self.last_helm_tolerance_ratio = float(info["tolerance_ratio"])
                self.last_helm_converged = not info["iteration_cap"]
                if self.fail_on_cg_nonconvergence and info["iteration_cap"]:
                    self.helmholtz_converged_last_step = False
                    raise RuntimeError(
                        "constrained solve did not converge: "
                        f"iterations={helm_m}/{self.ib_kmatrix.max_iterations}, "
                        f"projected_relative_residual={info['relative_residual']:.6e}"
                    )
            else:
                s, helm_m = self.helm_solve(res_e, s, dt, cg_max=cg)
            self.helmholtz_iterations_last_step = max(
                self.helmholtz_iterations_last_step, int(helm_m)
            )
            self.helmholtz_relative_residual_last_step = max(
                self.helmholtz_relative_residual_last_step, self.last_helm_rel_residual
            )
            self.helmholtz_tolerance_ratio_last_step = max(
                self.helmholtz_tolerance_ratio_last_step, self.last_helm_tolerance_ratio
            )
            self.helmholtz_converged_last_step = (
                self.helmholtz_converged_last_step and self.last_helm_converged
            )
            s, U, vc = self.calc_vel(s)
            if accumulated and i == 1 and not constrained:
                # Evaluate one explicit increment from the post-predictor
                # velocity, then add it to the persistent force state.
                if self.ib_implicit:
                    delta_E, delta_L = self.ib.implicit_force(
                        vc[:core.ncell], self.ib_markers, self.ib_vel, dt, self.ib_ds
                    )
                else:
                    delta_E, delta_L = self.ib.direct_force(
                        vc[:core.ncell], self.ib_markers, self.ib_vel, dt, self.ib_ds
                    )
                self.ib_force_increment_E = (self.rou * self.ib_alpha) * delta_E
                self.ib_force_increment_L = (self.rou * self.ib_alpha) * delta_L
                self.ib_force_E = self.ib_force_E + self.ib_force_increment_E
                self.ib_force_L = self.ib_force_L + self.ib_force_increment_L
                self.ib_force_update_count += 1
                self.ib_force_updates_last_step += 1
        if self.residual_step_end:
            # Residual of the finished step: final velocity and final IB force (IBFast
            # resid_final).  One extra convection/diffusion evaluation per step.
            self.last_momentum_residual = self.momentum_residual(res_c0, U, vc, dt)
        self.last_face_flux = U
        self.last_step_dt = float(dt)
        if self.free_each_step:
            free_gpu_pool()                             # release pool between steps (fine-mesh memory cap)
        return s, vc, s_old


if __name__ == "__main__":
    import sys
    sys.path.insert(0, r"e:\ImmerseBoundaryProject\IBZhaoyue")
    sys.path.insert(0, r"e:\ImmerseBoundaryProject\IBZhaoyue\solver")
    sys.argv.append("--nometis")
    import make_euler_mesh as M
    mesh = M.make_nested_mesh(0.25, [M._build_box(("center+size", (0, 0, 0), (2, 2, 2)))],
                              refinement_ratio=2)
    core = IBCore(mesh)
    dmask = boundary_edge_mask(core)
    print(f"edges={core.nedge}  Dirichlet(boundary)={int(dmask.sum())}  interior={int((~dmask).sum())}")

    # ---- manufactured-solution test: pick x_true (0 on boundary), b = A x_true, solve, compare ----
    rng = np.random.default_rng(0)
    e = core.epos
    smooth = np.cos(e[:, 0]) * np.cos(e[:, 1]) * np.cos(e[:, 2])      # smooth interior field
    x_true = smooth.copy(); x_true[dmask] = 0.0
    b = apply_A(core, x_true, dmask)

    prec = diag_preconditioner(core, dmask)
    for label, P in [("no-prec", None), ("diag-prec", prec)]:
        x, iters, res = cg_solve(core, b, dmask, tol=1e-12, maxiter=5000, prec=P)
        rA = apply_A(core, x, dmask) - b
        res_rel = np.linalg.norm(rA) / (np.linalg.norm(b) + 1e-300)
        # solution error on interior (operator may have a null space -> report both)
        err = np.linalg.norm(x - x_true) / (np.linalg.norm(x_true) + 1e-300)
        print(f"  [{label:9s}] iters={iters:4d}  ‖Ax-b‖/‖b‖={res_rel:.2e}  ‖x-x_true‖/‖x_true‖={err:.2e}")
