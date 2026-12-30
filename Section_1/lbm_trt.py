#!/usr/bin/env python
"""Section_1 flow on the saved geometries with a scheme whose steady result does not depend on the relaxation time (for the clean S1 re-run).

Differences from the production loop (lbm_core.py, reproduced exactly by s1_lbm_gpu.py):
  * collision: two-relaxation-time (TRT) instead of BGK.  omega+ sets the viscosity nu = (1/omega+ - 1/2)/3, omega- follows from the
    'magic' parameter Lambda = (1/omega+ - 1/2)(1/omega- - 1/2) = 3/16, for which bounce-back puts a straight wall exactly half-way between a
    fluid and a solid node whatever nu is (Ginzburg & d'Humieres 2003; Ginzburg et al. 2008).  With BGK the wall position moves with tau,
    which is why the production velocities changed 2.5-3 fold between omega 0.5 and 1.0.
  * inlet x = 0: Zou-He velocity boundary with the parabolic profile u(y) = 4 uMax (y' Lw - y'^2) / Lw^2, y' = y - wall + 1/2, Lw = ly - 2 wall
    (zero exactly at the half-way wall positions); outlet x = lx-1: Zou-He pressure boundary, rho = 1, uy = 0.  (Production: the macroscopic
    fields of the boundary columns were overwritten before an omega-dependent relaxation, with a profile shifted by one node.)
  * unchanged: D2Q9, solid nodes return the pre-collision population of the opposite direction (bounce-back), periodic streaming, the saved
    obstacle masks, monitors and the three-part convergence test (checked every --check-interval steps; scale it with the square of the
    refinement factor so that it covers the same physical time).
Extras: --upsample K (same staircase geometry on a K-fold finer lattice), --crop x0,x1,y0,y1 (sub-domain, walls re-added top and bottom),
case 'poiseuille:LX:N' (empty channel of N fluid rows; the steady profile is compared with the analytic parabola).

    python lbm_trt.py --case Simulation_1_stratum_radiatum --omega-plus 0.5 --umax 0.0005 --dtype float64 --out res.json
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import cupy as cp

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
T = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])

SRC = r"""
typedef REAL real;
__constant__ int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__constant__ int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
__constant__ int OPP[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};

// Zou-He boundaries on the populations of one node (in place), then the macroscopic fields; solid nodes get u = 0
__device__ __forceinline__ void bc_macros(real* f, int lx, int ly, int wall, real uMax, real Lw, real rho_out, int x, int y, bool solid,
                                          real &rho, real &ux, real &uy)
{
    if (!solid && y >= wall && y < ly - wall) {
        if (x == 0) {
            real yb = (real)(y - wall) + (real)0.5;
            real u0 = (real)4 * uMax / (Lw * Lw) * (yb * Lw - yb * yb);
            real r0 = (f[0] + f[2] + f[4] + (real)2 * (f[3] + f[6] + f[7])) / ((real)1 - u0);
            f[1] = f[3] + (real)(2.0 / 3.0) * r0 * u0;
            f[5] = f[7] - (real)0.5 * (f[2] - f[4]) + (real)(1.0 / 6.0) * r0 * u0;
            f[8] = f[6] + (real)0.5 * (f[2] - f[4]) + (real)(1.0 / 6.0) * r0 * u0;
        } else if (x == lx - 1) {
            real r0 = rho_out;
            real u0 = -(real)1 + (f[0] + f[2] + f[4] + (real)2 * (f[1] + f[5] + f[8])) / r0;
            f[3] = f[1] - (real)(2.0 / 3.0) * r0 * u0;
            f[7] = f[5] + (real)0.5 * (f[2] - f[4]) - (real)(1.0 / 6.0) * r0 * u0;
            f[6] = f[8] - (real)0.5 * (f[2] - f[4]) - (real)(1.0 / 6.0) * r0 * u0;
        }
    }
    rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho;
    uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho;
    if (solid) { ux = (real)0; uy = (real)0; }
}

extern "C" __global__ void trt_step(const real* __restrict__ fin, real* __restrict__ fout, const unsigned char* __restrict__ obst,
                                    int lx, int ly, int wall, real omp, real omm, real uMax, real Lw, real rho_out)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y;
    if (y >= ly || x >= lx) return;
    long N = (long)lx * ly;
    long cell = (long)x * ly + y;
    real f[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) f[i] = fin[i * N + cell];
    bool solid = obst[cell] != 0;
    real fo[9];
    if (solid) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) fo[i] = f[OPP[i]];
    } else {
        real rho, ux, uy;
        bc_macros(f, lx, ly, wall, uMax, Lw, rho_out, x, y, false, rho, ux, uy);
        const real W[9] = {(real)(4.0 / 9.0), (real)(1.0 / 9.0), (real)(1.0 / 9.0), (real)(1.0 / 9.0), (real)(1.0 / 9.0),
                           (real)(1.0 / 36.0), (real)(1.0 / 36.0), (real)(1.0 / 36.0), (real)(1.0 / 36.0)};
        real usq = ux * ux + uy * uy;
        real feq[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            real cu = (real)3 * ((real)CX[i] * ux + (real)CY[i] * uy);
            feq[i] = rho * W[i] * ((real)1 + cu + (real)0.5 * cu * cu - (real)1.5 * usq);
        }
        fo[0] = f[0] - omp * (f[0] - feq[0]);
        const int PI[4] = {1, 2, 5, 6};
        const int PJ[4] = {3, 4, 7, 8};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = PI[k], j = PJ[k];
            real fp = (real)0.5 * (f[i] + f[j]), fm = (real)0.5 * (f[i] - f[j]);
            real ep = (real)0.5 * (feq[i] + feq[j]), em = (real)0.5 * (feq[i] - feq[j]);
            fo[i] = f[i] - omp * (fp - ep) - omm * (fm - em);
            fo[j] = f[j] - omp * (fp - ep) + omm * (fm - em);
        }
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int xt = x + CX[i]; if (xt < 0) xt += lx; else if (xt >= lx) xt -= lx;
        int yt = y + CY[i]; if (yt < 0) yt += ly; else if (yt >= ly) yt -= ly;
        fout[i * N + (long)xt * ly + yt] = fo[i];
    }
}

extern "C" __global__ void trt_macros(const real* __restrict__ fin, const unsigned char* __restrict__ obst, real* __restrict__ uxo,
                                      real* __restrict__ uyo, int lx, int ly, int wall, real uMax, real Lw, real rho_out)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y;
    if (y >= ly || x >= lx) return;
    long N = (long)lx * ly;
    long cell = (long)x * ly + y;
    real f[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) f[i] = fin[i * N + cell];
    real rho, ux, uy;
    bc_macros(f, lx, ly, wall, uMax, Lw, rho_out, x, y, obst[cell] != 0, rho, ux, uy);
    uxo[cell] = ux;
    uyo[cell] = uy;
}

// ---- pressure-driven variant: periodic in x and y (the wall rows and the cells are solid), uniform body force Fx on the fluid nodes,
// Guo forcing split into its even and odd parts for TRT: S = w_i [3 (c_i - u).F + 9 (c_i.u)(c_i.F)], u = (sum f c + F/2) / rho
extern "C" __global__ void trt_step_force(const real* __restrict__ fin, real* __restrict__ fout, const unsigned char* __restrict__ obst,
                                          int lx, int ly, real omp, real omm, real Fx)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y;
    if (y >= ly || x >= lx) return;
    long N = (long)lx * ly;
    long cell = (long)x * ly + y;
    real f[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) f[i] = fin[i * N + cell];
    real fo[9];
    if (obst[cell] != 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) fo[i] = f[OPP[i]];
    } else {
        const real W[9] = {(real)(4.0 / 9.0), (real)(1.0 / 9.0), (real)(1.0 / 9.0), (real)(1.0 / 9.0), (real)(1.0 / 9.0),
                           (real)(1.0 / 36.0), (real)(1.0 / 36.0), (real)(1.0 / 36.0), (real)(1.0 / 36.0)};
        real rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
        real ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8] + (real)0.5 * Fx) / rho;
        real uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho;
        real usq = ux * ux + uy * uy;
        real feq[9], S[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            real cu = (real)3 * ((real)CX[i] * ux + (real)CY[i] * uy);
            feq[i] = rho * W[i] * ((real)1 + cu + (real)0.5 * cu * cu - (real)1.5 * usq);
            real cdu = (real)CX[i] * ux + (real)CY[i] * uy;
            S[i] = W[i] * ((real)3 * ((real)CX[i] - ux) * Fx + (real)9 * cdu * (real)CX[i] * Fx);
        }
        fo[0] = f[0] - omp * (f[0] - feq[0]) + ((real)1 - (real)0.5 * omp) * S[0];
        const int PI[4] = {1, 2, 5, 6};
        const int PJ[4] = {3, 4, 7, 8};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = PI[k], j = PJ[k];
            real fp = (real)0.5 * (f[i] + f[j]), fm = (real)0.5 * (f[i] - f[j]);
            real ep = (real)0.5 * (feq[i] + feq[j]), em = (real)0.5 * (feq[i] - feq[j]);
            real sp = (real)0.5 * (S[i] + S[j]), sm = (real)0.5 * (S[i] - S[j]);
            fo[i] = f[i] - omp * (fp - ep) - omm * (fm - em) + ((real)1 - (real)0.5 * omp) * sp + ((real)1 - (real)0.5 * omm) * sm;
            fo[j] = f[j] - omp * (fp - ep) + omm * (fm - em) + ((real)1 - (real)0.5 * omp) * sp - ((real)1 - (real)0.5 * omm) * sm;
        }
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int xt = x + CX[i]; if (xt < 0) xt += lx; else if (xt >= lx) xt -= lx;
        int yt = y + CY[i]; if (yt < 0) yt += ly; else if (yt >= ly) yt -= ly;
        fout[i * N + (long)xt * ly + yt] = fo[i];
    }
}

extern "C" __global__ void trt_macros_force(const real* __restrict__ fin, const unsigned char* __restrict__ obst, real* __restrict__ uxo,
                                            real* __restrict__ uyo, int lx, int ly, real Fx)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y;
    if (y >= ly || x >= lx) return;
    long N = (long)lx * ly;
    long cell = (long)x * ly + y;
    if (obst[cell] != 0) { uxo[cell] = (real)0; uyo[cell] = (real)0; return; }
    real f[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) f[i] = fin[i * N + cell];
    real rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    uxo[cell] = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8] + (real)0.5 * Fx) / rho;
    uyo[cell] = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho;
}
"""


def foreign_gpu_processes(my_bus_suffix):
    """Compute processes of OTHER users on the GPU whose PCI bus id ends with my_bus_suffix, as 'pid'.
    Processes of my own user never count.
    The owner is the uid of /proc/<pid>; a pid that has already gone is skipped."""
    import pwd
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return []
    me, others = os.getuid(), []
    for line in out.strip().splitlines():
        try:
            pid, bus = [s.strip() for s in line.split(",")]
            uid = os.stat(f"/proc/{int(pid)}").st_uid
        except (ValueError, OSError):
            continue
        if bus.lower().endswith(my_bus_suffix) and uid != me:
            try:
                name = pwd.getpwuid(uid).pw_name
            except KeyError:
                name = str(uid)
            others.append(f"{pid} ({name})")
    return others


def courtesy_wait(my_bus_suffix, label=""):
    """Wait while another the compute process is running on the same GPU."""
    waited = 0
    while True:
        others = foreign_gpu_processes(my_bus_suffix)
        if not others:
            if waited:
                print(f"[courtesy] GPU free again after {waited} s; resuming", flush=True)
            return waited
        if waited == 0:
            print(f"[courtesy] other user's process {', '.join(others)} on this GPU; pausing {label}", flush=True)
        time.sleep(30)
        waited += 30


def load_case(name, base, upsample=1, crop=None):
    if name.startswith("poiseuille:"):
        _, LX, NF = name.split(":")
        lx, nf, wall = int(LX), int(NF), 1
        ly = nf + 2 * wall
        ob = np.zeros((lx, ly), bool)
        ob[:, :wall] = True
        ob[:, ly - wall:] = True
        ref = {"analytic": "parabola"}
        ecs = ~ob
        om = ob.copy()
        scale = 0.01
    else:
        z = np.load(os.path.join(base, name + ".npz"))
        ref = json.load(open(os.path.join(base, name + ".ref.json"), encoding="utf-8"))
        if name.startswith("dense") and ref.get("packing_version") != "periodic-x-v2":
            raise ValueError(f"Refusing an unverified packing: {name}")
        ob, om, ecs = z["obst_bare"].astype(bool), z["obst_myelin"].astype(bool), z["ecs_map"].astype(bool)
        lx, ly, wall, scale = int(z["lx"]), int(z["ly"]), int(z["wall"]), float(z["scale"])
        if crop:
            x0, x1, y0, y1 = crop
            ob, om, ecs = ob[x0:x1, y0:y1].copy(), om[x0:x1, y0:y1].copy(), ecs[x0:x1, y0:y1].copy()
            lx, ly = x1 - x0, y1 - y0
            for a, v in ((ob, True), (om, True), (ecs, False)):
                a[:, :wall] = v
                a[:, ly - wall:] = v
            ref = {}
    if upsample > 1:
        k = int(upsample)
        up = lambda a: np.repeat(np.repeat(a, k, axis=0), k, axis=1)
        ob, om, ecs = up(ob), up(om), up(ecs)
        lx, ly, wall, scale = lx * k, ly * k, wall * k, scale / k
        ref = {} if not name.startswith("poiseuille:") else ref
    return ob, om, ecs, lx, ly, wall, scale, ref


class Condition:
    def __init__(self, obst, lx, ly, wall, omega_plus, magic, uMax, dtype, drive="velocity", Fx=0.0):
        self.lx, self.ly, self.wall = lx, ly, wall
        self.dtype = dtype
        self.drive = drive
        self.Fx = dtype(Fx)
        lam_plus = 1.0 / omega_plus - 0.5
        omega_minus = 1.0 / (0.5 + magic / lam_plus)
        self.omp, self.omm = dtype(omega_plus), dtype(omega_minus)
        self.uMax = dtype(uMax)
        self.Lw = dtype(ly - 2 * wall)
        self.rho_out = dtype(1.0)
        self.obst = cp.asarray(obst.astype(np.uint8))
        if drive == "force":
            # start from rest (rho = 1, u = 0); the body force builds the flow
            self.fa = cp.asarray(np.broadcast_to(T[:, None, None], (9, lx, ly)).astype(dtype))
        else:
            yb = np.arange(ly)[None, :] - wall + 0.5
            Lw = float(ly - 2 * wall)
            prof = np.clip(4 * uMax / (Lw * Lw) * (yb * Lw - yb * yb), 0, None)
            ux0 = np.broadcast_to(prof, (lx, ly)) * (~obst)
            usq = ux0 ** 2
            f0 = np.empty((9, lx, ly), dtype=np.float64)
            for i in range(9):
                cu = 3 * (CX[i] * ux0)
                f0[i] = T[i] * (1 + cu + 0.5 * cu ** 2 - 1.5 * usq)
            self.fa = cp.asarray(f0.astype(dtype))
            del f0
        self.fb = cp.empty_like(self.fa)
        self.ux = cp.empty((lx, ly), dtype=dtype)
        self.uy = cp.empty((lx, ly), dtype=dtype)
        self.block = (128, 1, 1)
        self.grid = ((ly + 127) // 128, lx, 1)

    def step(self, k):
        if self.drive == "force":
            k["step_force"](self.grid, self.block, (self.fa, self.fb, self.obst, np.int32(self.lx), np.int32(self.ly), self.omp, self.omm, self.Fx))
        else:
            k["step"](self.grid, self.block, (self.fa, self.fb, self.obst, np.int32(self.lx), np.int32(self.ly), np.int32(self.wall),
                                              self.omp, self.omm, self.uMax, self.Lw, self.rho_out))
        self.fa, self.fb = self.fb, self.fa

    def macros(self, k):
        if self.drive == "force":
            k["macros_force"](self.grid, self.block, (self.fa, self.obst, self.ux, self.uy, np.int32(self.lx), np.int32(self.ly), self.Fx))
        else:
            k["macros"](self.grid, self.block, (self.fa, self.obst, self.ux, self.uy, np.int32(self.lx), np.int32(self.ly), np.int32(self.wall),
                                                self.uMax, self.Lw, self.rho_out))
        return self.ux, self.uy


def build_kernels(dtype):
    real = "float" if dtype == np.float32 else "double"
    mod = cp.RawModule(code=SRC.replace("REAL", real), options=("--std=c++14",))
    return {"step": mod.get_function("trt_step"), "macros": mod.get_function("trt_macros"),
            "step_force": mod.get_function("trt_step_force"), "macros_force": mod.get_function("trt_macros_force")}


def run(args):
    dtype = np.float32 if args.dtype == "float32" else np.float64
    crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else None
    ob, om, ecs, lx, ly, wall, scale, ref = load_case(args.case, args.base, args.upsample, crop)
    k = build_kernels(dtype)
    bus = cp.cuda.runtime.deviceGetPCIBusId(0)[-12:].lower()
    nu = (1.0 / args.omega_plus - 0.5) / 3.0
    H = ly - 2 * wall
    # force mode: body force chosen so that an EMPTY channel of the same width would have the centre-line speed u_ref (Poiseuille);
    # every speed is then normalised by u_ref, which makes runs at different resolutions comparable (Stokes flow is linear in the force)
    Fx = 8.0 * nu * args.uref / (H * H) if args.drive == "force" else 0.0
    uscale = args.uref if args.drive == "force" else args.umax
    bare = Condition(ob, lx, ly, wall, args.omega_plus, args.magic, args.umax, dtype, args.drive, Fx)
    myel = Condition(om, lx, ly, wall, args.omega_plus, args.magic, args.umax, dtype, args.drive, Fx)
    fluid_b, fluid_m, ecs_g = cp.asarray(~ob), cp.asarray(~om), cp.asarray(ecs)
    tol_conv, tol_resid, tol_trend, win = args.tol_conv, args.tol_resid, args.tol_trend, 3
    hist_ecs, vel_b, vel_m, res_b, res_m, tr_b, tr_m, steps_log = [], [], [], [], [], [], [], []
    prev, conv_counter, converged, waited, cycle = None, 0, False, 0, 0
    t0 = last_print = time.time()
    for cycle in range(1, args.max_steps + 1):
        bare.step(k)
        myel.step(k)
        if cycle % args.check_interval == 0:
            uxb, uyb = bare.macros(k)
            uxm, uym = myel.macros(k)
            sb = cp.sqrt(uxb.astype(cp.float64) ** 2 + uyb.astype(cp.float64) ** 2)
            sm = cp.sqrt(uxm.astype(cp.float64) ** 2 + uym.astype(cp.float64) ** 2)
            vel_b.append(float(sb[fluid_b].mean()))
            vel_m.append(float(sm[fluid_m].mean()))
            hist_ecs.append(float(sm[ecs_g].mean()) if bool(ecs_g.any()) else float("nan"))
            steps_log.append(cycle)
            if prev is not None:
                def resid(ux, uy, pux, puy, fl):
                    ux, uy = ux.astype(cp.float64), uy.astype(cp.float64)
                    num = cp.sqrt(cp.mean(((ux - pux) ** 2 + (uy - puy) ** 2)[fl]))
                    den = cp.sqrt(cp.mean((ux ** 2 + uy ** 2)[fl]))
                    return float(num) / max(float(den), 1e-30)
                res_b.append(resid(uxb, uyb, prev[0], prev[1], fluid_b))
                res_m.append(resid(uxm, uym, prev[2], prev[3], fluid_m))
            else:
                res_b.append(float("nan"))
                res_m.append(float("nan"))
            tr_b.append(abs(vel_b[-1] - vel_b[-2]) / max(vel_b[-1], 1e-30) if len(vel_b) >= 2 else float("nan"))
            tr_m.append(abs(vel_m[-1] - vel_m[-2]) / max(vel_m[-1], 1e-30) if len(vel_m) >= 2 else float("nan"))
            prev = (uxb.astype(cp.float64).copy(), uyb.astype(cp.float64).copy(), uxm.astype(cp.float64).copy(), uym.astype(cp.float64).copy())
            relchg = float("nan")
            if len(hist_ecs) > win:
                base = hist_ecs[-win]
                relchg = abs((hist_ecs[-1] - base) / max(base, 1e-30))
                relchg_b = abs((vel_b[-1] - vel_b[-win]) / max(vel_b[-win], 1e-30))
                avg_trend = float(np.mean(tr_m[-win:]))
                avg_trend_b = float(np.mean(tr_b[-win:]))
                if (relchg < tol_conv and relchg_b < tol_conv and res_m[-1] < tol_resid
                        and avg_trend < tol_trend and res_b[-1] < tol_resid and avg_trend_b < tol_trend):
                    conv_counter += 1
                    if conv_counter >= win:
                        converged = True
                        break
                else:
                    conv_counter = 0
            now = time.time()
            if now - last_print > 300:
                print(f"step {cycle}: ECS speed {hist_ecs[-1]:.6e}, resid MY+ {res_m[-1]:.2e} MY- {res_b[-1]:.2e}, relchg {relchg:.2e}, "
                      f"{cycle / max(now - t0 - waited, 1e-9):.0f} steps/s", flush=True)
                last_print = now
            if args.courtesy and cycle % (args.check_interval * 20) == 0:
                waited += courtesy_wait(bus, f"at step {cycle}")
    cp.cuda.Stream.null.synchronize()
    wall_s = time.time() - t0 - waited
    uxb, uyb = bare.macros(k)
    uxm, uym = myel.macros(k)
    sb = cp.asnumpy(cp.sqrt(uxb.astype(cp.float64) ** 2 + uyb.astype(cp.float64) ** 2))
    sm = cp.asnumpy(cp.sqrt(uxm.astype(cp.float64) ** 2 + uym.astype(cp.float64) ** 2))
    fb, fm = ~ob, ~om
    nu = (1.0 / args.omega_plus - 0.5) / 3.0
    res = dict(case=args.case + (f"_crop{args.crop.replace(',', '-')}" if args.crop else "") + (f"_x{args.upsample}" if args.upsample > 1 else "") + ("_force" if args.drive == "force" else ""),
               scheme="TRT", magic=args.magic, omega_plus=args.omega_plus, nu_lb=nu, upsample=args.upsample, crop=args.crop, dtype=args.dtype,
               uMax=args.umax, lx=lx, ly=ly, wall=wall, scale_um=scale, check_interval=args.check_interval, steps=int(cycle),
               converged=bool(converged), wall_time_s=wall_s, steps_per_s=cycle / max(wall_s, 1e-9),
               mean_vel_bare=float(sb[fb].mean()), mean_vel_myelin=float(sm[fm].mean()),
               mean_vel_ecs=float(sm[ecs].mean()) if ecs.any() else float("nan"),
               crit_myelin=dict(resid=res_m[-1] if res_m else None, relchg=relchg if converged else None,
                                 trend=avg_trend if converged else None),
               crit_bare=dict(resid=res_b[-1] if res_b else None, relchg=relchg_b if converged else None,
                              trend=avg_trend_b if converged else None),
               tolerances=dict(relchg=tol_conv, resid=tol_resid, trend=tol_trend, consecutive=win),
               courtesy_wait_s=waited, reference=ref)
    # density range over the fluid: the weak-compressibility error of an inlet-velocity / outlet-pressure set-up is of the order of this spread
    for name_c, cond, fl in (("bare", bare, fb), ("myelin", myel, fm)):
        rho = cp.asnumpy(cp.sum(cond.fa, axis=0)).astype(np.float64)[fl]
        res[f"rho_spread_{name_c}"] = float(rho.max() - rho.min())
    res["drive"] = args.drive
    if args.drive == "force":
        res["u_ref"] = args.uref
        res["body_force"] = Fx
        # superficial (Darcy) velocity = mean x-velocity over the whole domain, solids counted as zero; permeability in lattice units
        for name_c, ux_c in (("bare", uxb), ("myelin", uxm)):
            dq = float(cp.mean(ux_c.astype(cp.float64)))
            res[f"darcy_vel_{name_c}"] = dq
            res[f"permeability_lu_{name_c}"] = dq * nu / Fx
        res["darcy_ratio_bare_over_myelin"] = res["darcy_vel_bare"] / res["darcy_vel_myelin"] if res["darcy_vel_myelin"] else float("nan")
    res["ratio_bare_over_myelin"] = res["mean_vel_bare"] / res["mean_vel_myelin"]
    res["norm_vel_bare"] = res["mean_vel_bare"] / uscale
    res["norm_vel_myelin"] = res["mean_vel_myelin"] / uscale
    res["Re_ref"] = uscale * (0.2 / scale) / nu
    if args.case.startswith("poiseuille:"):
        ux = cp.asnumpy(uxb).astype(np.float64)
        prof = ux[lx // 2, wall:ly - wall]
        yb = np.arange(ly - 2 * wall) + 0.5
        Lw = ly - 2 * wall
        exact = 4 * uscale / Lw ** 2 * (yb * Lw - yb ** 2)
        res["poiseuille_rel_l2"] = float(np.sqrt(np.sum((prof - exact) ** 2) / np.sum(exact ** 2)))
        res["poiseuille_rel_max"] = float(np.max(np.abs(prof - exact)) / np.max(exact))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)
    if not converged:
        raise RuntimeError(f"No convergence at {cycle} steps: diagnostic only, not exporting fields")
    if args.save_fields:
        np.savez_compressed(args.save_fields, ux_bare=cp.asnumpy(uxb).astype(np.float32), uy_bare=cp.asnumpy(uyb).astype(np.float32),
                            ux_myelin=cp.asnumpy(uxm).astype(np.float32), uy_myelin=cp.asnumpy(uym).astype(np.float32),
                            monitor_steps=np.array(steps_log), monitor_vel_bare=np.array(vel_b), monitor_vel_myelin=np.array(vel_m),
                            monitor_vel_ecs=np.array(hist_ecs), monitor_res_myelin=np.array(res_m), monitor_res_bare=np.array(res_b))
    print(json.dumps({kk: v for kk, v in res.items() if kk != "reference"}, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--base", default=os.environ.get("FLOW_BASE", "results/flow"))
    ap.add_argument("--omega-plus", type=float, default=0.5)
    ap.add_argument("--magic", type=float, default=3.0 / 16.0)
    ap.add_argument("--umax", type=float, default=0.0005)
    ap.add_argument("--drive", default="force", choices=["velocity", "force"],
                    help="velocity: Zou-He inlet/outlet (given flux); force: periodic + uniform body force (given pressure gradient)")
    ap.add_argument("--uref", type=float, default=1e-3, help="force mode: Poiseuille centre-line speed of an empty channel of the same width")
    ap.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    ap.add_argument("--max-steps", type=int, default=50_000_000)
    ap.add_argument("--check-interval", type=int, default=2000)
    ap.add_argument("--tol-conv", type=float, default=1e-7)
    ap.add_argument("--tol-resid", type=float, default=1e-6)
    ap.add_argument("--tol-trend", type=float, default=1e-6)
    ap.add_argument("--upsample", type=int, default=1)
    ap.add_argument("--crop", default="")
    ap.add_argument("--out", default="result.json")
    ap.add_argument("--save-fields", default="")
    ap.add_argument("--no-courtesy", dest="courtesy", action="store_false")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
