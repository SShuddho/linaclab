# src/linaclab.py

"""
LINACLab: relativistic charged-particle tracking + beam moments + simple diagnostics.

Design choices:
- State is (r, p) with r [m], p [kg*m/s], t [s].
- Fields are callables: E(r, t) and B(r, t) returning shape (3,) arrays in SI.
- Pushers: Euler, RK4, and Boris.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

# ---------------------------
# Constants (SI)
# ---------------------------
c = 299_792_458.0                 # m/s
e_charge = 1.602_176_634e-19      # C
m_e = 9.109_383_7015e-31          # kg


# ---------------------------
# Particles
# ---------------------------
@dataclass(frozen=True)
class Particle:
    m: float   # kg
    q: float   # C


ELECTRON = Particle(m=m_e, q=-e_charge)


# ---------------------------
# Units helpers
# ---------------------------
def eV_to_J(E_eV: float) -> float:
    return E_eV * e_charge

def J_to_eV(E_J: float) -> float:
    return E_J / e_charge


# ---------------------------
# Relativistic kinematics
# ---------------------------
'''
# Only worked for (3,)
def gamma_from_p(p: np.ndarray, m: float) -> float:
    """
    p: shape (3,) momentum [kg*m/s]
    """
    p2 = float(np.dot(p, p))
    return np.sqrt(1.0 + p2 / (m * m * c * c))

def v_from_p(p: np.ndarray, m: float) -> np.ndarray:
    """
    v = p / (gamma m)
    """
    g = gamma_from_p(p, m)
    return p / (g * m)
''' 
    
def gamma_from_p(p: np.ndarray, m: float):
    """
    Relativistic gamma from momentum p [kg*m/s].

    Supports:
      - p shape (3,)   -> returns scalar
      - p shape (N,3)  -> returns array shape (N,)
      - generally p shape (...,3) -> returns shape (...)
    """
    p = np.asarray(p, dtype=float)
    p2 = np.sum(p * p, axis=-1)
    return np.sqrt(1.0 + p2 / (m * m * c * c))


def v_from_p(p: np.ndarray, m: float) -> np.ndarray:
    """
    v = p / (gamma m), works for p shape (3,) or (...,3).
    """
    p = np.asarray(p, dtype=float)
    g = gamma_from_p(p, m)
    return p / (g[..., None] * m)



# ---------------------------
# Field factories
# ---------------------------
def uniform_Ez(Ez: float):
    """
    Returns E(r,t) for uniform Ez [V/m]
    """
    def E(_r: np.ndarray, _t: float) -> np.ndarray:
        return np.array([0.0, 0.0, Ez], dtype=float)
    return E

def uniform_Bz(Bz: float):
    """
    Returns B(r,t) for uniform Bz [T]
    """
    def B(_r: np.ndarray, _t: float) -> np.ndarray:
        return np.array([0.0, 0.0, Bz], dtype=float)
    return B


# ---------------------------
# Lorentz RHS in (r,p)
# ---------------------------
def lorentz_rhs(r: np.ndarray,
                p: np.ndarray,
                t: float,
                particle: Particle,
                E_func,
                B_func) -> tuple[np.ndarray, np.ndarray]:
    """
    dr/dt = v(p)
    dp/dt = q ( E + v x B )
    """
    m, q = particle.m, particle.q
    v = v_from_p(p, m)
    E = E_func(r, t)
    B = B_func(r, t)
    dpdt = q * (E + np.cross(v, B))
    drdt = v
    return drdt, dpdt


# ---------------------------
# Pushers
# ---------------------------
def step_euler(r: np.ndarray,
               p: np.ndarray,
               t: float,
               dt: float,
               particle: Particle,
               E_func,
               B_func) -> tuple[np.ndarray, np.ndarray]:
    drdt, dpdt = lorentz_rhs(r, p, t, particle, E_func, B_func)
    r_new = r + dt * drdt
    p_new = p + dt * dpdt
    return r_new, p_new


def step_rk4(r: np.ndarray,
             p: np.ndarray,
             t: float,
             dt: float,
             particle: Particle,
             E_func,
             B_func) -> tuple[np.ndarray, np.ndarray]:
    # k1
    dr1, dp1 = lorentz_rhs(r, p, t, particle, E_func, B_func)

    # k2
    r2 = r + 0.5 * dt * dr1
    p2 = p + 0.5 * dt * dp1
    dr2, dp2 = lorentz_rhs(r2, p2, t + 0.5 * dt, particle, E_func, B_func)

    # k3
    r3 = r + 0.5 * dt * dr2
    p3 = p + 0.5 * dt * dp2
    dr3, dp3 = lorentz_rhs(r3, p3, t + 0.5 * dt, particle, E_func, B_func)

    # k4
    r4 = r + dt * dr3
    p4 = p + dt * dp3
    dr4, dp4 = lorentz_rhs(r4, p4, t + dt, particle, E_func, B_func)

    r_new = r + (dt / 6.0) * (dr1 + 2.0*dr2 + 2.0*dr3 + dr4)
    p_new = p + (dt / 6.0) * (dp1 + 2.0*dp2 + 2.0*dp3 + dp4)
    return r_new, p_new


def step_boris_relativistic(r: np.ndarray,
                            p: np.ndarray,
                            t: float,
                            dt: float,
                            particle: Particle,
                            E_func,
                            B_func) -> tuple[np.ndarray, np.ndarray]:
    """
    Relativistic Boris pusher in (r, p) with SI units.

    Algorithm (momentum form):
    1) p^- = p + (q E) dt/2
    2) rotate p^- in B using t = (q B dt) / (2 gamma m)
    3) p^+ = p^- rotated
    4) p^{n+1} = p^+ + (q E) dt/2
    5) r^{n+1} = r + v(p^{n+1}) dt

    Notes:
    - gamma is computed from p^- for the rotation step (standard practice).
    - Excellent long-term behavior in magnetic fields (near energy-conserving for E=0).
    """
    m, q = particle.m, particle.q

    # Fields evaluated at current position/time (time-centering could be added later)
    E = E_func(r, t)
    B = B_func(r, t)

    # Half electric kick
    p_minus = p + q * E * (0.5 * dt)

    # Relativistic rotation in magnetic field
    g_minus = gamma_from_p(p_minus, m)
    '''
	# Could only handle (3,)
    t_vec = (q * B) * (0.5 * dt) / (g_minus * m)        # dimensionless
    t2 = float(np.dot(t_vec, t_vec))
    s_vec = 2.0 * t_vec / (1.0 + t2)
    '''
    t_vec = (q * B) * (0.5 * dt) / (np.asarray(g_minus, dtype=float)[..., None] * m)  # dimensionless
    t2 = np.sum(t_vec * t_vec, axis=-1)
    s_vec = 2.0 * t_vec / ((1.0 + t2)[..., None])

    # p' = p^- + p^- x t
    p_prime = p_minus + np.cross(p_minus, t_vec)

    # p^+ = p^- + p' x s
    p_plus = p_minus + np.cross(p_prime, s_vec)

    # Half electric kick
    p_new = p_plus + q * E * (0.5 * dt)

    # Position update using new momentum
    v_new = v_from_p(p_new, m)
    r_new = r + v_new * dt

    return r_new, p_new



# ---------------------------
# Tracking wrappers
# ---------------------------
def track_particle(r0: np.ndarray,
                   p0: np.ndarray,
                   t0: float,
                   dt: float,
                   n_steps: int,
                   particle: Particle,
                   E_func,
                   B_func,
                   stepper=step_rk4) -> dict:
    """
    Returns dict with arrays:
    - t: (n_steps+1,)
    - r: (n_steps+1, 3)
    - p: (n_steps+1, 3)
    - gamma: (n_steps+1,)
    """
    r = np.array(r0, dtype=float).copy()
    p = np.array(p0, dtype=float).copy()

    ts = np.empty(n_steps + 1, dtype=float)
    rs = np.empty((n_steps + 1, 3), dtype=float)
    ps = np.empty((n_steps + 1, 3), dtype=float)
    gs = np.empty(n_steps + 1, dtype=float)

    t = float(t0)
    for i in range(n_steps + 1):
        ts[i] = t
        rs[i] = r
        ps[i] = p
        gs[i] = gamma_from_p(p, particle.m)

        if i == n_steps:
            break
        r, p = stepper(r, p, t, dt, particle, E_func, B_func)
        t += dt

    return {"t": ts, "r": rs, "p": ps, "gamma": gs}


def track_beam(R0: np.ndarray,
               P0: np.ndarray,
               t0: float,
               dt: float,
               n_steps: int,
               particle: Particle,
               E_func,
               B_func,
               stepper=step_rk4) -> dict:
    """
    Vectorized beam tracking (macro-particles).
    R0, P0: shape (N, 3)
    Returns:
    - t: (n_steps+1,)
    - R: (n_steps+1, N, 3)
    - P: (n_steps+1, N, 3)
    """
    R = np.array(R0, dtype=float).copy()
    P = np.array(P0, dtype=float).copy()
    N = R.shape[0]

    ts = np.empty(n_steps + 1, dtype=float)
    Rs = np.empty((n_steps + 1, N, 3), dtype=float)
    Ps = np.empty((n_steps + 1, N, 3), dtype=float)

    t = float(t0)
    for i in range(n_steps + 1):
        ts[i] = t
        Rs[i] = R
        Ps[i] = P

        if i == n_steps:
            break

        # loop over particles (kept explicit for clarity; can vectorize later if needed)
        for j in range(N):
            rj, pj = stepper(R[j], P[j], t, dt, particle, E_func, B_func)
            R[j], P[j] = rj, pj

        t += dt

    return {"t": ts, "R": Rs, "P": Ps}


# ---------------------------
# Minimal self-test utilities
# ---------------------------
def kinetic_energy_J_from_p(p: np.ndarray, m: float) -> float:
    g = gamma_from_p(p, m)
    return (g - 1.0) * m * c * c



# ---------------------------
# Beam phase-space helpers (transverse 4D)
# ---------------------------

def beta_from_gamma(gamma: float) -> float:
    """
    Relativistic beta = v/c from gamma.
    """
    gamma = float(gamma)
    if gamma < 1.0:
        raise ValueError("gamma must be >= 1")
    return np.sqrt(1.0 - 1.0/(gamma*gamma))


def p_mag_from_kinetic_energy_J(K_J: float, m: float) -> float:
    """
    Momentum magnitude |p| from kinetic energy K [J]:
      gamma = 1 + K/(m c^2)
      |p| = m c sqrt(gamma^2 - 1)
    """
    K_J = float(K_J)
    gamma = 1.0 + K_J/(m*c*c)
    if gamma < 1.0:
        raise ValueError("Kinetic energy produced gamma < 1. Check inputs.")
    return m*c*np.sqrt(gamma*gamma - 1.0)


def twiss_gamma(alpha: float, beta: float) -> float:
    """
    Courant-Snyder gamma = (1 + alpha^2)/beta
    """
    beta = float(beta)
    alpha = float(alpha)
    if beta <= 0.0:
        raise ValueError("Twiss beta must be > 0")
    return (1.0 + alpha*alpha)/beta


def sigma2_from_twiss(eps: float, alpha: float, beta: float) -> np.ndarray:
    """
    2x2 covariance matrix for (x, x') given RMS emittance eps and Twiss (alpha, beta):
      Sigma = eps [[beta, -alpha],
                   [-alpha, gamma]]
    """
    eps = float(eps)
    alpha = float(alpha)
    beta = float(beta)
    if eps <= 0.0:
        raise ValueError("Emittance must be > 0")
    g = twiss_gamma(alpha, beta)
    return eps*np.array([[beta, -alpha],
                         [-alpha, g]], dtype=float)


def twiss_from_sigma2(S: np.ndarray) -> dict:
    """
    Recover RMS emittance and Twiss from a 2x2 covariance S for (x, x').

    Returns dict with:
      eps, alpha, beta, gamma
    """
    S = np.asarray(S, dtype=float)
    if S.shape != (2, 2):
        raise ValueError("S must be 2x2")

    detS = float(np.linalg.det(S))
    if detS <= 0.0:
        raise ValueError("Covariance determinant must be > 0 to define emittance.")

    eps = np.sqrt(detS)
    beta = S[0, 0]/eps
    alpha = -S[0, 1]/eps
    gamma = S[1, 1]/eps
    return {"eps": eps, "alpha": alpha, "beta": beta, "gamma": gamma}


def cov_population(U: np.ndarray) -> np.ndarray:
    """
    Population covariance (ddof=0) of samples U: shape (N, d).
    Returns (d, d).
    """
    U = np.asarray(U, dtype=float)
    mu = U.mean(axis=0)
    X = U - mu
    return (X.T @ X)/U.shape[0]


def sample_gaussian_2d(N: int, S: np.ndarray, rng=None) -> np.ndarray:
    """
    Sample N points from a zero-mean Gaussian in R^2 with covariance S (2x2).
    Output shape: (N, 2)
    """
    if rng is None:
        rng = np.random.default_rng()
    S = np.asarray(S, dtype=float)
    if S.shape != (2, 2):
        raise ValueError("S must be 2x2")

    L = np.linalg.cholesky(S)  # S = L L^T
    Z = rng.standard_normal(size=(N, 2))
    return Z @ L.T


def sample_waterbag_2d(N: int, eps_rms: float, alpha: float, beta: float, rng=None) -> np.ndarray:
    """
    Sample a 2D waterbag in (x, x') with target RMS emittance eps_rms and Twiss (alpha,beta).

    Construction:
    - Sample uniformly in a disk in normalized coordinates: X^2 + X'^2 <= eps_edge
    - Use eps_edge = 4*eps_rms so that the resulting covariance matches:
        Sigma = eps_rms [[beta, -alpha],[-alpha, gamma]]
    - Transform back to (x, x') via standard Twiss matrix A.
    """
    if rng is None:
        rng = np.random.default_rng()

    eps_rms = float(eps_rms)
    if eps_rms <= 0.0:
        raise ValueError("eps_rms must be > 0")

    alpha = float(alpha)
    beta = float(beta)
    if beta <= 0.0:
        raise ValueError("beta must be > 0")

    eps_edge = 4.0*eps_rms

    # Uniform disk: radius r = sqrt(u)*sqrt(eps_edge), theta uniform
    u = rng.random(N)
    r = np.sqrt(u)*np.sqrt(eps_edge)
    theta = 2.0*np.pi*rng.random(N)
    X = r*np.cos(theta)
    Xp = r*np.sin(theta)
    V = np.stack([X, Xp], axis=1)  # (N,2)

    # Twiss transform: [x, x']^T = A [X, X']^T
    sb = np.sqrt(beta)
    A = np.array([[sb, 0.0],
                  [-alpha/sb, 1.0/sb]], dtype=float)

    return V @ A.T


def generate_beam_4d(N: int,
                     eps_x: float, alpha_x: float, beta_x: float,
                     eps_y: float, alpha_y: float, beta_y: float,
                     dist: str = "gaussian",
                     rng=None) -> np.ndarray:
    """
    Generate a transverse-only 4D beam:
      U = [x, x', y, y'] with shape (N,4).

    dist:
      - "gaussian": each plane sampled as Gaussian with target covariance
      - "waterbag": each plane sampled as waterbag with target RMS emittance
    """
    if rng is None:
        rng = np.random.default_rng()

    dist = str(dist).lower().strip()

    if dist == "gaussian":
        Sx = sigma2_from_twiss(eps_x, alpha_x, beta_x)
        Sy = sigma2_from_twiss(eps_y, alpha_y, beta_y)
        X = sample_gaussian_2d(N, Sx, rng=rng)
        Y = sample_gaussian_2d(N, Sy, rng=rng)
    elif dist == "waterbag":
        X = sample_waterbag_2d(N, eps_x, alpha_x, beta_x, rng=rng)
        Y = sample_waterbag_2d(N, eps_y, alpha_y, beta_y, rng=rng)
    else:
        raise ValueError("dist must be 'gaussian' or 'waterbag'")

    U = np.zeros((N, 4), dtype=float)
    U[:, 0] = X[:, 0]
    U[:, 1] = X[:, 1]
    U[:, 2] = Y[:, 0]
    U[:, 3] = Y[:, 1]
    return U


def beam_stats_4d(U: np.ndarray) -> dict:
    """
    Compute mean, 4x4 covariance, per-plane RMS emittance and Twiss.

    Returns dict with:
      mean (4,), cov (4,4),
      x: {eps, alpha, beta, gamma}, y: {eps, alpha, beta, gamma}
    """
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or U.shape[1] != 4:
        raise ValueError("U must have shape (N,4) with columns [x, x', y, y']")

    mu = U.mean(axis=0)
    C = cov_population(U)

    Sx = C[0:2, 0:2]
    Sy = C[2:4, 2:4]

    tx = twiss_from_sigma2(Sx)
    ty = twiss_from_sigma2(Sy)

    return {"mean": mu, "cov": C, "x": tx, "y": ty}


def slopes_to_momenta(xp: np.ndarray, yp: np.ndarray, pz_ref: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert slopes (x', y') to momenta (px, py, pz) using the paraxial approximation:
      px = x' * pz_ref
      py = y' * pz_ref
      pz = pz_ref

    All outputs in SI momentum units [kg*m/s].
    """
    xp = np.asarray(xp, dtype=float)
    yp = np.asarray(yp, dtype=float)
    pz_ref = float(pz_ref)
    px = xp * pz_ref
    py = yp * pz_ref
    pz = np.full_like(px, pz_ref, dtype=float)
    return px, py, pz


def beam4d_to_RP(U: np.ndarray, pz_ref: float, z0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Map U=[x,x',y,y'] to tracking initial conditions:
      R0 = [x, y, z0]
      P0 = [px, py, pz] with px=x'pz_ref, py=y'pz_ref, pz=pz_ref

    Returns (R0, P0) each shape (N,3).
    """
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or U.shape[1] != 4:
        raise ValueError("U must have shape (N,4)")

    x = U[:, 0]
    xp = U[:, 1]
    y = U[:, 2]
    yp = U[:, 3]

    px, py, pz = slopes_to_momenta(xp, yp, pz_ref)

    R0 = np.zeros((U.shape[0], 3), dtype=float)
    P0 = np.zeros((U.shape[0], 3), dtype=float)
    R0[:, 0] = x
    R0[:, 1] = y
    R0[:, 2] = float(z0)
    P0[:, 0] = px
    P0[:, 1] = py
    P0[:, 2] = pz
    return R0, P0


# ---------------------------
# Linear optics (transfer matrices)
# ---------------------------

def drift_matrix_2x2(L: float) -> np.ndarray:
    """
    2x2 drift matrix for (u, u') with u' = du/dz.
    """
    L = float(L)
    return np.array([[1.0, L],
                     [0.0, 1.0]], dtype=float)


def quad_matrix_2x2(L: float, k: float) -> np.ndarray:
    """
    2x2 hard-edge quadrupole-like matrix for equation:
        u'' + k u = 0

    - k > 0 : oscillatory focusing (cos/sin)
    - k < 0 : hyperbolic defocusing (cosh/sinh)
    """
    L = float(L)
    k = float(k)

    if abs(k) < 1e-18:
        return drift_matrix_2x2(L)

    if k > 0.0:
        rk = np.sqrt(k)
        phi = rk * L
        c = np.cos(phi)
        s = np.sin(phi)
        return np.array([[c, s/rk],
                         [-rk*s, c]], dtype=float)
    else:
        rk = np.sqrt(-k)
        phi = rk * L
        ch = np.cosh(phi)
        sh = np.sinh(phi)
        return np.array([[ch, sh/rk],
                         [rk*sh, ch]], dtype=float)


def k1_from_gradient(G_T_per_m: float, p0: float, q: float) -> float:
    """
    Quadrupole strength k1 [1/m^2] from magnetic gradient G [T/m]:
        k1 = (q * G) / p0
    where p0 is reference momentum [kg*m/s] and q is charge [C].
    """
    G_T_per_m = float(G_T_per_m)
    p0 = float(p0)
    q = float(q)
    if p0 == 0.0:
        raise ValueError("p0 must be nonzero")
    return (q * G_T_per_m) / p0


def quad_matrices_xy(L: float, k1: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (Mx, My) for an ideal quadrupole with strength k1:
        x'' + k1 x = 0
        y'' - k1 y = 0
    """
    Mx = quad_matrix_2x2(L, k1)
    My = quad_matrix_2x2(L, -k1)
    return Mx, My


def blockdiag_4d(Mx: np.ndarray, My: np.ndarray) -> np.ndarray:
    """
    Build 4x4 block diagonal matrix for ordering [x, x', y, y'].
    """
    Mx = np.asarray(Mx, dtype=float)
    My = np.asarray(My, dtype=float)
    if Mx.shape != (2,2) or My.shape != (2,2):
        raise ValueError("Mx and My must be 2x2")
    M = np.zeros((4,4), dtype=float)
    M[0:2, 0:2] = Mx
    M[2:4, 2:4] = My
    return M


def propagate_cov(C: np.ndarray, M: np.ndarray) -> np.ndarray:
    """
    Covariance propagation: C_out = M C M^T
    """
    C = np.asarray(C, dtype=float)
    M = np.asarray(M, dtype=float)
    return M @ C @ M.T


def apply_linear_map(U: np.ndarray, M: np.ndarray) -> np.ndarray:
    """
    Apply column-vector map u_out = M u_in to a row-sampled array U (N,d):
      U_out = U @ M^T
    """
    U = np.asarray(U, dtype=float)
    M = np.asarray(M, dtype=float)
    return U @ M.T


# ---------------------------
# Hard-edge lattice fields + moment tracking
# ---------------------------

def zero_field(_r: np.ndarray, _t: float) -> np.ndarray:
    """
    Returns zeros with the same shape as r.
    Works for r shape (3,) or (N,3).
    """
    return np.zeros_like(_r, dtype=float)


def hard_edge_quadrupole_B(G_T_per_m: float, z_start: float, z_end: float):
    """
    Hard-edge ideal quadrupole magnetic field:

      Bx = G * y
      By = G * x
      Bz = 0

    applied only for z in [z_start, z_end]. Outside, B=0.

    This convention is consistent with the matrix equations:
      x'' + (qG/p0) x = 0
      y'' - (qG/p0) y = 0
    for forward motion along +z in the paraxial limit.
    """
    G = float(G_T_per_m)
    z0 = float(z_start)
    z1 = float(z_end)

    def B(r: np.ndarray, _t: float) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        x = r[..., 0]
        y = r[..., 1]
        z = r[..., 2]

        inside = (z >= z0) & (z <= z1)

        Bout = np.zeros_like(r, dtype=float)
        Bout[..., 0] = np.where(inside, G*y, 0.0)  # Bx
        Bout[..., 1] = np.where(inside, G*x, 0.0)  # By
        Bout[..., 2] = 0.0                         # Bz
        return Bout

    return B


def beam_u4_from_RP(R: np.ndarray, P: np.ndarray) -> np.ndarray:
    """
    Build U=[x,x',y,y'] from tracking state (R,P) using:
      x' = px/pz,  y' = py/pz
    """
    R = np.asarray(R, dtype=float)
    P = np.asarray(P, dtype=float)

    x = R[:, 0]
    y = R[:, 1]
    px = P[:, 0]
    py = P[:, 1]
    pz = P[:, 2]

    xp = px / pz
    yp = py / pz

    U = np.zeros((R.shape[0], 4), dtype=float)
    U[:, 0] = x
    U[:, 1] = xp
    U[:, 2] = y
    U[:, 3] = yp
    return U


def beam_moments_4d_from_RP(R: np.ndarray, P: np.ndarray) -> dict:
    """
    Compute per-plane RMS emittance and sigma values from tracking state (R,P).

    Returns dict with:
      sig_x, sig_y, sig_xp, sig_yp, eps_x, eps_y, mean_z
    """
    U = beam_u4_from_RP(R, P)

    mu = U.mean(axis=0)
    X = U - mu
    C = (X.T @ X)/U.shape[0]

    Sx = C[0:2, 0:2]
    Sy = C[2:4, 2:4]

    detx = float(np.linalg.det(Sx))
    dety = float(np.linalg.det(Sy))
    if detx <= 0.0 or dety <= 0.0:
        raise ValueError("Non-positive det(S) encountered; emittance undefined.")

    eps_x = np.sqrt(detx)
    eps_y = np.sqrt(dety)

    sig_x = np.sqrt(Sx[0, 0])
    sig_xp = np.sqrt(Sx[1, 1])
    sig_y = np.sqrt(Sy[0, 0])
    sig_yp = np.sqrt(Sy[1, 1])

    mean_z = float(np.mean(R[:, 2]))

    return {
        "sig_x": sig_x,
        "sig_xp": sig_xp,
        "sig_y": sig_y,
        "sig_yp": sig_yp,
        "eps_x": eps_x,
        "eps_y": eps_y,
        "mean_z": mean_z,
    }


def track_beam_moments(R0: np.ndarray,
                       P0: np.ndarray,
                       t0: float,
                       dt: float,
                       n_steps: int,
                       particle: Particle,
                       E_func,
                       B_func,
                       stepper=step_boris_relativistic,
                       sample_every: int = 10) -> dict:
    """
    Track a beam but store only moments (not full trajectories).

    Returns dict with arrays (each length n_samples):
      t, s, sig_x, sig_y, sig_xp, sig_yp, eps_x, eps_y

    Where:
      s is approximated as mean_z - mean_z0.
    """
    R = np.asarray(R0, dtype=float).copy()
    P = np.asarray(P0, dtype=float).copy()

    if R.ndim != 2 or R.shape[1] != 3:
        raise ValueError("R0 must have shape (N,3)")
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("P0 must have shape (N,3)")
    if sample_every < 1:
        raise ValueError("sample_every must be >= 1")

    mean_z0 = float(np.mean(R[:, 2]))

    ts = []
    ss = []
    sigx = []
    sigy = []
    sigxp = []
    sigyp = []
    epsx = []
    epsy = []

    t = float(t0)

    # sample at step 0
    m = beam_moments_4d_from_RP(R, P)
    ts.append(t)
    ss.append(m["mean_z"] - mean_z0)
    sigx.append(m["sig_x"])
    sigxp.append(m["sig_xp"])
    sigy.append(m["sig_y"])
    sigyp.append(m["sig_yp"])
    epsx.append(m["eps_x"])
    epsy.append(m["eps_y"])

    for j in range(1, n_steps + 1):
        R, P = stepper(R, P, t, dt, particle, E_func, B_func)
        t += dt

        if (j % sample_every) == 0:
            m = beam_moments_4d_from_RP(R, P)
            ts.append(t)
            ss.append(m["mean_z"] - mean_z0)
            sigx.append(m["sig_x"])
            sigxp.append(m["sig_xp"])
            sigy.append(m["sig_y"])
            sigyp.append(m["sig_yp"])
            epsx.append(m["eps_x"])
            epsy.append(m["eps_y"])

    return {
        "t": np.array(ts, dtype=float),
        "s": np.array(ss, dtype=float),
        "sig_x": np.array(sigx, dtype=float),
        "sig_xp": np.array(sigxp, dtype=float),
        "sig_y": np.array(sigy, dtype=float),
        "sig_yp": np.array(sigyp, dtype=float),
        "eps_x": np.array(epsx, dtype=float),
        "eps_y": np.array(epsy, dtype=float),
    }


# ---------------------------
# Lattice utilities (matrix optics)
# ---------------------------

def twiss_matched_from_M2x2(M: np.ndarray) -> dict:
    """
    Matched Twiss parameters for a stable 2x2 one-cell matrix M.

    For M = [[m11,m12],[m21,m22]]:
      cos(mu) = Tr(M)/2
      beta  = m12 / sin(mu)
      alpha = (m11 - m22)/(2 sin(mu))
      gamma = -m21 / sin(mu)

    Returns dict:
      stable (bool), mu (rad), alpha, beta, gamma, tr
    """
    M = np.asarray(M, dtype=float)
    if M.shape != (2,2):
        raise ValueError("M must be 2x2")

    tr = float(M[0,0] + M[1,1])
    c = 0.5 * tr

    stable = (abs(c) < 1.0)
    if not stable:
        return {"stable": False, "tr": tr, "mu": np.nan, "alpha": np.nan, "beta": np.nan, "gamma": np.nan}

    mu = float(np.arccos(c))
    s = float(np.sin(mu))
    if abs(s) < 1e-15:
        # Near integer/half-integer resonance; treat as unstable for numerical purposes
        return {"stable": False, "tr": tr, "mu": mu, "alpha": np.nan, "beta": np.nan, "gamma": np.nan}

    m11, m12 = float(M[0,0]), float(M[0,1])
    m21, m22 = float(M[1,0]), float(M[1,1])

    beta = m12 / s
    alpha = (m11 - m22) / (2.0 * s)
    gamma = -m21 / s

    return {"stable": True, "tr": tr, "mu": mu, "alpha": alpha, "beta": beta, "gamma": gamma}


def mismatch_Bmag(alpha: float, beta: float, alpha_m: float, beta_m: float) -> float:
    """
    Mismatch factor Bmag between (alpha,beta) and matched (alpha_m,beta_m).
    Bmag = 1 is matched; larger means more mismatch.
    """
    alpha = float(alpha); beta = float(beta)
    alpha_m = float(alpha_m); beta_m = float(beta_m)
    if beta <= 0.0 or beta_m <= 0.0:
        raise ValueError("beta and beta_m must be > 0")

    return 0.5 * (beta/beta_m + beta_m/beta + ((alpha - alpha_m)**2)/(beta*beta_m))


def element_matrices_xy(elem: dict, p0: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (Mx, My) for an element dict with keys:
      - drift: {"type":"drift", "L":...}
      - quad : {"type":"quad",  "L":..., "G":...}   (G in T/m)

    Uses the project convention:
      x'' + k1 x = 0
      y'' - k1 y = 0
      k1 = (q G)/p0
    """
    typ = elem.get("type", None)
    if typ is None:
        raise ValueError("Element dict must have a 'type' key")

    if typ == "drift":
        L = float(elem["L"])
        Md = drift_matrix_2x2(L)
        return Md, Md

    if typ == "quad":
        L = float(elem["L"])
        G = float(elem["G"])
        k1 = k1_from_gradient(G_T_per_m=G, p0=float(p0), q=float(q))
        return quad_matrices_xy(L, k1)

    raise ValueError(f"Unknown element type: {typ}")


def lattice_transfer_along_s(elements: list,
                             p0: float,
                             q: float,
                             slices_per_element: int = 10) -> dict:
    """
    Build cumulative transfer matrices along s by slicing each element uniformly.

    Returns dict with:
      s : shape (n_pts,)
      Mx: shape (n_pts,2,2) cumulative from start to s
      My: shape (n_pts,2,2)

    Ordering assumes transverse state [x,x'] and [y,y'].
    """
    if slices_per_element < 1:
        raise ValueError("slices_per_element must be >= 1")

    s_list = [0.0]
    Mx_list = [np.eye(2)]
    My_list = [np.eye(2)]

    s = 0.0
    Mx_tot = np.eye(2)
    My_tot = np.eye(2)

    for elem in elements:
        typ = elem["type"]
        L = float(elem["L"])
        ds = L / slices_per_element

        if typ == "drift":
            for _ in range(slices_per_element):
                Md = drift_matrix_2x2(ds)
                Mx_tot = Md @ Mx_tot
                My_tot = Md @ My_tot
                s += ds
                s_list.append(s)
                Mx_list.append(Mx_tot.copy())
                My_list.append(My_tot.copy())

        elif typ == "quad":
            G = float(elem["G"])
            k1 = k1_from_gradient(G_T_per_m=G, p0=float(p0), q=float(q))
            for _ in range(slices_per_element):
                Mx_step = quad_matrix_2x2(ds, k1)
                My_step = quad_matrix_2x2(ds, -k1)
                Mx_tot = Mx_step @ Mx_tot
                My_tot = My_step @ My_tot
                s += ds
                s_list.append(s)
                Mx_list.append(Mx_tot.copy())
                My_list.append(My_tot.copy())

        else:
            raise ValueError(f"Unknown element type: {typ}")

    return {
        "s": np.array(s_list, dtype=float),
        "Mx": np.array(Mx_list, dtype=float),
        "My": np.array(My_list, dtype=float),
    }


# ---------------------------
# Hard-edge quadrupole lattice field builder
# ---------------------------

def hard_edge_quads_B_from_elements(elements: list, z0: float = 0.0):
    """
    Build a hard-edge quadrupole magnetic field function B(r,t) from an element list.

    Element dicts:
      - {"type":"drift", "L":...}
      - {"type":"quad",  "L":..., "G":...}   (G in T/m)

    Field convention inside each quad:
      Bx = G*y,  By = G*x,  Bz = 0
    Outside all quads: B = 0

    Notes:
      - z is taken from r[...,2]
      - intervals are computed cumulatively starting at z0
      - if multiple quads overlap (should not happen), fields add linearly
    """
    z = float(z0)
    intervals = []  # list of (z_start, z_end, G)

    for elem in elements:
        typ = elem["type"]
        L = float(elem["L"])
        if typ == "quad":
            G = float(elem["G"])
            intervals.append((z, z + L, G))
        z += L

    def B(r: np.ndarray, _t: float) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        x = r[..., 0]
        y = r[..., 1]
        zz = r[..., 2]

        Bout = np.zeros_like(r, dtype=float)

        for (zs, ze, G) in intervals:
            inside = (zz >= zs) & (zz <= ze)
            # add contributions only where inside
            Bout[..., 0] = Bout[..., 0] + np.where(inside, G*y, 0.0)
            Bout[..., 1] = Bout[..., 1] + np.where(inside, G*x, 0.0)
            # Bout[..., 2] stays zero

        return Bout

    return B


# ---------------------------
# Minimal longitudinal (6D) + RF gap helpers
# ---------------------------

def kinetic_energy_J_from_p_mag(p_mag: float, m: float) -> float:
    """
    K = (gamma-1) m c^2, with gamma = sqrt(1 + (p/(mc))^2).
    """
    p_mag = float(p_mag)
    gamma = np.sqrt(1.0 + (p_mag/(m*c))**2)
    return (gamma - 1.0) * m * c * c


def p_mag_from_kinetic_energy_J(K: float, m: float) -> float:
    """
    Magnitude of momentum from kinetic energy:
      gamma = 1 + K/(mc^2)
      p = m c sqrt(gamma^2 - 1)
    """
    K = float(K)
    gamma = 1.0 + K/(m*c*c)
    return m * c * np.sqrt(gamma*gamma - 1.0)


def generate_beam_6d_minimal(N: int,
                            eps_x: float, alpha_x: float, beta_x: float,
                            eps_y: float, alpha_y: float, beta_y: float,
                            K0_J: float,
                            sigma_K_J: float,
                            phi0: float,
                            sigma_phi: float,
                            rng=None) -> np.ndarray:
    """
    Minimal 6D beam:
      [x, x', y, y', K, phi]
    where K is kinetic energy [J] and phi is RF phase [rad].

    Transverse part is Gaussian using existing 4D generator.
    Longitudinal part uses Gaussian K and phi around (K0_J, phi0).
    """
    if rng is None:
        rng = np.random.default_rng()

    U4 = generate_beam_4d(N, eps_x, alpha_x, beta_x, eps_y, alpha_y, beta_y, dist="gaussian", rng=rng)

    K = float(K0_J) + float(sigma_K_J) * rng.standard_normal(N)
    phi = float(phi0) + float(sigma_phi) * rng.standard_normal(N)

    U6 = np.zeros((N, 6), dtype=float)
    U6[:, 0:4] = U4
    U6[:, 4] = K
    U6[:, 5] = phi
    return U6


def rf_gap_kick(U6: np.ndarray, V0: float, particle: Particle) -> np.ndarray:
    """
    Thin RF gap:
      K <- K + q V0 cos(phi)

    Inputs:
      U6 columns: [x,x',y,y',K,phi]
      V0 in volts
    """
    U6 = np.asarray(U6, dtype=float).copy()
    q = float(particle.q)
    V0 = float(V0)

    phi = U6[:, 5]
    dK = q * V0 * np.cos(phi)
    U6[:, 4] = U6[:, 4] + dK
    return U6


def rf_phase_advance(U6: np.ndarray, f_rf: float, L: float) -> np.ndarray:
    """
    Minimal phase advance:
      phi <- phi + k_rf L, with k_rf = 2pi f / c

    This assumes near-synchronous motion; it is a minimal bookkeeping model.
    """
    U6 = np.asarray(U6, dtype=float).copy()
    f_rf = float(f_rf)
    L = float(L)

    k_rf = 2.0*np.pi*f_rf/c
    U6[:, 5] = U6[:, 5] + k_rf * L
    return U6


def beam_energy_stats(U6: np.ndarray) -> dict:
    """
    Return mean and RMS of kinetic energy (J) and phase (rad).
    """
    U6 = np.asarray(U6, dtype=float)
    K = U6[:, 4]
    phi = U6[:, 5]
    return {
        "K_mean": float(np.mean(K)),
        "K_rms": float(np.std(K)),
        "phi_mean": float(np.mean(phi)),
        "phi_rms": float(np.std(phi)),
    }

# ---------------------------
# Linear optics in (x, x') variables
# ---------------------------

def sigma_from_twiss_xxp(eps: float, alpha: float, beta: float) -> np.ndarray:
    """
    Build 2x2 covariance Sigma in (x, x') where x' = dx/dz ≈ p_x/p0 (dimensionless slope).

    Convention:
      Sigma = eps * [[beta, -alpha],
                     [-alpha, gamma]]
      gamma = (1 + alpha^2)/beta

    Units:
      x   [m]
      x'  [rad] ~ dimensionless
      eps [m·rad] (geometric emittance in this coordinate system)
    """
    eps = float(eps)
    alpha = float(alpha)
    beta = float(beta)
    gamma = (1.0 + alpha**2) / beta
    return eps * np.array([[beta, -alpha],
                           [-alpha, gamma]], dtype=float)


def twiss_from_sigma_xxp(Sigma: np.ndarray):
    """
    Extract (eps, alpha, beta, gamma) from a 2x2 covariance Sigma in (x, x').

    Returns:
      eps, alpha, beta, gamma
    """
    Sigma = np.asarray(Sigma, dtype=float)
    if Sigma.shape != (2, 2):
        raise ValueError("Sigma must be 2x2")
    detS = np.linalg.det(Sigma)
    if detS < 0.0:
        # Numerical noise can make det slightly negative; clamp if tiny.
        if detS > -1e-18:
            detS = 0.0
        else:
            raise ValueError("det(Sigma) < 0: Sigma is not a physical covariance matrix.")
    eps = np.sqrt(detS)
    if eps == 0.0:
        return 0.0, np.nan, np.inf, np.inf
    beta = Sigma[0, 0] / eps
    alpha = -Sigma[0, 1] / eps
    gamma = Sigma[1, 1] / eps
    return float(eps), float(alpha), float(beta), float(gamma)


def drift_map_xxp(L: float) -> np.ndarray:
    """
    Drift map in (x, x') over length L:
      x_L  = x_0 + L x'_0
      x'_L = x'_0
    """
    L = float(L)
    return np.array([[1.0, L],
                     [0.0, 1.0]], dtype=float)


def quad_map_xxp(L: float, k: float) -> np.ndarray:
    """
    Hard-edge quadrupole map in (x, x') over length L, with k = qG/p0 (units 1/m^2),
    consistent with the theory-cell equations:
      x'' - k x = 0   (x-plane)

    Cases:
      k > 0 : defocusing in x  -> hyperbolic map
      k < 0 : focusing in x    -> trigonometric map
      k = 0 : drift
    """
    L = float(L)
    k = float(k)

    if np.isclose(k, 0.0):
        return drift_map_xxp(L)

    kappa = np.sqrt(abs(k))  # 1/m

    if k > 0.0:
        c = np.cosh(kappa * L)
        s = np.sinh(kappa * L)
        return np.array([[c, (1.0 / kappa) * s],
                         [kappa * s, c]], dtype=float)
    else:
        c = np.cos(kappa * L)
        s = np.sin(kappa * L)
        return np.array([[c, (1.0 / kappa) * s],
                         [-kappa * s, c]], dtype=float)


def symplectic_defect_2x2(M: np.ndarray):
    """
    Return (max|M^T J M - J|, det(M)) for a 2x2 map in canonical-like (x, x') variables.
    """
    M = np.asarray(M, dtype=float)
    if M.shape != (2, 2):
        raise ValueError("M must be 2x2")
    J = np.array([[0.0, 1.0],
                  [-1.0, 0.0]], dtype=float)
    D = M.T @ J @ M - J
    return float(np.max(np.abs(D))), float(np.linalg.det(M))

