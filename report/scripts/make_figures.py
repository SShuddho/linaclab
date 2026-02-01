"""
Generate deterministic figures used in report/report.tex.

Design:
- Single entry point.
- Fixed RNG seeds.
- Saves into report/figures/.
- Avoids notebook dependencies; imports src/linaclab.py directly.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import math

# --- import linaclab from repo root ---
HERE = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
sys.path.insert(0, SRC_DIR)

import linaclab as ll


OUTDIR = os.path.join(REPO_ROOT, "report", "figures")
os.makedirs(OUTDIR, exist_ok=True)

# --- plot parameters ---
dpi = 300
figsize = (10,6)

def savefig(name: str) -> None:
    path = os.path.join(OUTDIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print("wrote", path)


def fig_helix_boris() -> None:
    """
    Qualitative check: uniform Bz, E=0 => helix.
    """
    E = ll.uniform_Ez(0.0)
    B = ll.uniform_Bz(1.0)  # Tesla

    # initial conditions: some transverse + longitudinal momentum
    r0 = np.array([0.0, 0.0, 0.0])
    p0 = np.array([2e-22, 1e-22, 3e-21])  # kg*m/s (order consistent with MeV electrons)

    dt = 2e-12
    n_steps = 3000

    out = ll.track_particle(
        r0, p0, t0=0.0, dt=dt, n_steps=n_steps,
        particle=ll.ELECTRON, E_func=E, B_func=B,
        stepper=ll.step_boris_relativistic,
    )
    r = out["r"]
    t = out["t"]

    # x-y projection (circle)
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(r[:, 0]*1e3, r[:, 1]*1e3)
    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")
    #plt.ylim(bottom=min(r[:, 1]*1e3)-0.5, top=max(r[:, 1]*1e3)+0.5)
    #plt.xlim(left=min(r[:, 0]*1e3)-0.5, right=max(r[:, 0]*1e3)+0.5)
    plt.title("Uniform Bz, E=0: transverse helix projection (Boris)")
    plt.grid(True)
    plt.axis('equal')
    savefig("fig_helix_xy_boris.png")

    # z(t) (linear drift)
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(t*1e9, r[:, 2])
    plt.xlabel("t [ns]")
    plt.ylabel("z [m]")
    plt.title("Uniform Bz, E=0: longitudinal drift z(t) (Boris)")
    plt.axis('equal')
    plt.grid(True)
    savefig("fig_helix_zt_boris.png")


def fig_energy_drift_boris_vs_rk4() -> None:
    """
    Qualitative comparison: in B-only field, kinetic energy should be constant.
    Plot relative KE drift for RK4 vs Boris.
    """
    E = ll.uniform_Ez(0.0)
    B = ll.uniform_Bz(1.0)

    r0 = np.array([0.0, 0.0, 0.0])
    p0 = np.array([2e-22, 1e-22, 3e-21])

    dt = 2e-12
    n_steps = 12000

    out_rk4 = ll.track_particle(
        r0, p0, t0=0.0, dt=dt, n_steps=n_steps,
        particle=ll.ELECTRON, E_func=E, B_func=B,
        stepper=ll.step_rk4,
    )
    out_boris = ll.track_particle(
        r0, p0, t0=0.0, dt=dt, n_steps=n_steps,
        particle=ll.ELECTRON, E_func=E, B_func=B,
        stepper=ll.step_boris_relativistic,
    )

    def KE(arr_p):
        # per-step kinetic energy from momentum
        return (ll.gamma_from_p(arr_p, ll.m_e) - 1.0) * ll.m_e * ll.c * ll.c

    t = out_rk4["t"]
    ke_rk4 = KE(out_rk4["p"])
    ke_boris = KE(out_boris["p"])

    ke0 = float(ke_rk4[0])
    rel_rk4 = (ke_rk4 - ke0) / ke0
    rel_boris = (ke_boris - ke0) / ke0

    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(t*1e9, rel_rk4, label="RK4")
    plt.plot(t*1e9, rel_boris, label="Boris")
    plt.xlabel("t [ns]")
    plt.ylabel("relative kinetic energy change")
    plt.title("Uniform Bz, E=0: qualitative KE drift (RK4 vs Boris)")
    plt.grid(True)
    plt.legend()
    savefig("fig_ke_drift_rk4_vs_boris.png")


def fig_phase_space_and_twiss() -> None:
    """
    Generate a 4D transverse beam and show x-x' phase space qualitatively.
    """
    rng = np.random.default_rng(12345)

    # reference energy (kept consistent with Notebook 2 style)
    K0_MeV = 5.0
    K0_J = ll.eV_to_J(K0_MeV * 1e6)
    gamma0 = 1.0 + K0_J/(ll.m_e * ll.c * ll.c)
    beta0 = ll.beta_from_gamma(gamma0)

    # target emittance and Twiss
    N = 40000
    eps_x = 2.0e-6
    eps_y = 2.0e-6
    alpha_x, beta_x = 0.0, 2.0
    alpha_y, beta_y = 0.0, 2.0

    U = ll.generate_beam_4d(
        N, eps_x, alpha_x, beta_x, eps_y, alpha_y, beta_y,
        dist="gaussian", rng=rng
    )
    stats = ll.beam_stats_4d(U)

    # Subsample for plotting
    M = 8000
    idx = rng.choice(N, size=M, replace=False)

    x_mm = U[idx, 0]*1e3
    xp_mrad = U[idx, 1]*1e3

    plt.figure(figsize=figsize, dpi=dpi)
    plt.scatter(x_mm, xp_mrad, s=2, alpha=0.50)
    plt.xlabel("x [mm]")
    plt.ylabel("x' [mrad]")
    plt.title("Sample transverse phase space (Gaussian), with covariance-consistent Twiss")
    plt.grid(True)
    savefig("fig_phase_space_x_xp.png")

    # Also write a tiny text file with the extracted numbers for the report
    epsn_x = beta0 * gamma0 * stats["x"]["eps"]
    txt = (
        f"K0_MeV = {K0_MeV}\n"
        f"gamma0 = {gamma0}\n"
        f"beta0  = {beta0}\n"
        f"eps_x_rms = {stats['x']['eps']} [m rad]\n"
        f"alpha_x = {stats['x']['alpha']}\n"
        f"beta_x  = {stats['x']['beta']} [m]\n"
        f"epsn_x  = {epsn_x} [m rad]\n"
    )
    with open(os.path.join(OUTDIR, "beam_numbers.txt"), "w", encoding="utf-8") as f:
        f.write(txt)



def fig_integrator_convergence_uniform_Ez() -> None:
    r"""
    Quantitative check (simple analytic benchmark):
    Uniform Ez, B=0, pz0=0.

    For 1D motion with p(t)=qEt, gamma(t)=sqrt(1+(p/mc)^2),
    the position has closed form:
        z(t) = (m c^2 / (q E)) [gamma(t) - 1]
    (choosing E so that qE > 0 gives acceleration along +z).
    """
    # Choose E so qE > 0 for the electron (q < 0).
    Ez = -1.0e6  # V/m
    E = ll.uniform_Ez(Ez)
    B = ll.uniform_Bz(0.0)

    r0 = np.array([0.0, 0.0, 0.0])
    p0 = np.array([0.0, 0.0, 0.0])

    T = 2.0e-9  # s
    dt_list = np.array([4e-11, 2e-11, 1e-11, 5e-12, 2.5e-12, 1.25e-12, 6.25e-13, 3.125e-13], dtype=float)

    q = float(ll.ELECTRON.q)
    m = float(ll.ELECTRON.m)

    def z_analytic(t: float) -> float:
        a = q * Ez  # N = kg*m/s^2
        pz = a * t
        gamma = math.sqrt(1.0 + (pz / (m * ll.c))**2)
        return (m * ll.c * ll.c / (a)) * (gamma - 1.0)

    z_ref = z_analytic(T)

    err_rk4 = []
    err_boris = []

    for dt in dt_list:
        n_steps = int(round(T / dt))
        dt_eff = T / n_steps

        out_rk4 = ll.track_particle(
            r0, p0, t0=0.0, dt=dt_eff, n_steps=n_steps,
            particle=ll.ELECTRON, E_func=E, B_func=B,
            stepper=ll.step_rk4,
        )
        out_boris = ll.track_particle(
            r0, p0, t0=0.0, dt=dt_eff, n_steps=n_steps,
            particle=ll.ELECTRON, E_func=E, B_func=B,
            stepper=ll.step_boris_relativistic,
        )

        z_rk4 = float(out_rk4["r"][-1, 2])
        z_boris = float(out_boris["r"][-1, 2])

        err_rk4.append(abs(z_rk4 - z_ref))
        err_boris.append(abs(z_boris - z_ref))

    err_rk4 = np.array(err_rk4, dtype=float)
    err_boris = np.array(err_boris, dtype=float)

    # Fit an observed convergence slope for RK4 over mid-range dt values.
    # (Exclude points that are too small and may saturate at floating error.)
    mask = err_rk4 > 0.0
    x = np.log10(dt_list[mask])
    y = np.log10(err_rk4[mask])
    # Fit slope using the last 5 points (smallest dt) if available; otherwise all.
    nfit = 5 if x.size >= 5 else x.size
    slope, intercept = np.polyfit(x[-nfit:], y[-nfit:], 1)

    # Figure
    plt.figure(figsize=figsize, dpi=dpi)
    plt.loglog(dt_list, err_rk4, marker="o", label="RK4 (position error)")
    plt.loglog(dt_list, err_boris, marker="o", label="Boris (position error)")
    # Reference slope guide: ~dt^4 through the middle of RK4 data.
    if err_rk4.size >= 2:
        dt0 = dt_list[len(dt_list)//2]
        e0 = err_rk4[len(dt_list)//2]
        dtg = np.array([dt0/2.0, dt0*2.0])
        eg = e0 * (dtg/dt0)**4
        plt.loglog(dtg, eg, linestyle="--", label=r"$\propto \Delta t^4$ guide")
    plt.xlabel(r"$\Delta t$ [s]")
    plt.ylabel(r"$|z_{\mathrm{num}}(T) - z_{\mathrm{analytic}}(T)|$ [m]")
    plt.title("Uniform $E_z$, $B=0$: integrator convergence vs analytic reference")
    plt.grid(True, which="both")
    plt.legend()
    savefig("fig_integrator_convergence_uniform_Ez.png")

    # Write numbers used in the report
    lines = ["# dt[s]  err_rk4[m]  err_boris[m]",
             f"# fitted_rk4_slope(last {nfit} points) = {slope}"]
    for dt, e1, e2 in zip(dt_list, err_rk4, err_boris):
        lines.append(f"{dt:.6e}  {e1:.6e}  {e2:.6e}")
    with open(os.path.join(OUTDIR, "uniform_Ez_errors.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _reference_momentum_from_K_MeV(K0_MeV: float) -> float:
    K0_J = ll.eV_to_J(K0_MeV * 1.0e6)
    gamma0 = 1.0 + K0_J/(ll.m_e * ll.c * ll.c)
    beta0 = ll.beta_from_gamma(gamma0)
    p0 = gamma0 * ll.m_e * beta0 * ll.c
    return float(p0)


def fig_fodo_matched_envelope() -> None:
    """
    Matrix optics case study:
    Matched periodic FODO envelope using one-cell Twiss matching
    and multi-cell Sigma propagation (same method as notebook 2).
    """

    import numpy as np
    import math
    import matplotlib.pyplot as plt

    # ---------------------------
    # Reference momentum
    # ---------------------------
    K0_MeV = 5.0
    p0 = _reference_momentum_from_K_MeV(K0_MeV)
    q = float(ll.ELECTRON.q)

    # ---------------------------
    # Define one FODO cell (hard-edge)
    # Layout:
    #   drift(Ld/2) - quad(F) - drift(Ld) - quad(D) - drift(Ld/2)
    # ---------------------------
    Ld = 0.30   # m
    Lq = 0.10   # m
    G0 = 0.20   # T/m

    cell = [
        {"type": "drift", "L": 0.5 * Ld},
        {"type": "quad",  "L": Lq, "G": +G0},
        {"type": "drift", "L": Ld},
        {"type": "quad",  "L": Lq, "G": -G0},
        {"type": "drift", "L": 0.5 * Ld},
    ]

    # ---------------------------
    # Build one-cell transfer matrices
    # ---------------------------
    Mx_cell = np.eye(2)
    My_cell = np.eye(2)

    for elem in cell:
        Mx_e, My_e = ll.element_matrices_xy(elem, p0=p0, q=q)
        Mx_cell = Mx_e @ Mx_cell
        My_cell = My_e @ My_cell

    # ---------------------------
    # Matched Twiss from one-cell matrix
    # ---------------------------
    twx = ll.twiss_matched_from_M2x2(Mx_cell)
    twy = ll.twiss_matched_from_M2x2(My_cell)

    if not (twx["stable"] and twy["stable"]):
        raise RuntimeError("FODO cell unstable in at least one plane")

    # ---------------------------
    # Matched Sigma matrices
    # ---------------------------
    eps = 2.0e-6  # geometric RMS emittance [m rad]

    Sigx0 = ll.sigma2_from_twiss(
        eps=eps, alpha=twx["alpha"], beta=twx["beta"]
    )
    Sigy0 = ll.sigma2_from_twiss(
        eps=eps, alpha=twy["alpha"], beta=twy["beta"]
    )

    # ---------------------------
    # Build multi-cell lattice
    # ---------------------------
    n_cells = 30
    elements = cell * n_cells

    trj = ll.lattice_transfer_along_s(
        elements, p0=p0, q=q, slices_per_element=8
    )

    s = trj["s"]
    Mx_s = trj["Mx"]
    My_s = trj["My"]

    # ---------------------------
    # Propagate Sigma along s
    # ---------------------------
    sig_x = np.zeros_like(s)
    sig_y = np.zeros_like(s)

    for i in range(len(s)):
        Sx = Mx_s[i] @ Sigx0 @ Mx_s[i].T
        Sy = My_s[i] @ Sigy0 @ My_s[i].T
        sig_x[i] = math.sqrt(max(Sx[0, 0], 0.0))
        sig_y[i] = math.sqrt(max(Sy[0, 0], 0.0))

    # ---------------------------
    # Plot
    # ---------------------------
    L_cell = Ld + 2 * Lq

    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(s, sig_x * 1e3, label=r"$\sigma_x$ (matched)")
    plt.plot(s, sig_y * 1e3, label=r"$\sigma_y$ (matched)")

    for k in range(1, n_cells):
        plt.axvline(k * L_cell, color="k", linestyle=":", linewidth=0.7)

    plt.xlabel(r"$s$ [m]")
    plt.ylabel(r"RMS envelope [mm]")
    plt.title("Matched periodic FODO envelopes (matrix optics)")
    plt.grid(True)
    plt.legend()
    savefig("fig_fodo_matched_envelope.png")


def fig_shortfodo_mismatch_tracking_vs_matrix() -> None:
    """
    Short FODO mismatch study:
    envelope beating from mismatched initial Twiss
    (tracking vs matrix optics), using the actual linaclab API.
    """

    import numpy as np
    import math
    import matplotlib.pyplot as plt

    # ---------------------------
    # Reference momentum (fixed)
    # ---------------------------
    K0_MeV = 5.0
    pz_ref = _reference_momentum_from_K_MeV(K0_MeV)
    particle = ll.ELECTRON
    q = particle.q

    # ---------------------------
    # FODO cell (same as matched case)
    # ---------------------------
    Ld = 0.30
    Lq = 0.10
    G0 = 0.20

    cell = [
        {"type": "drift", "L": 0.5 * Ld},
        {"type": "quad",  "L": Lq, "G": +G0},
        {"type": "drift", "L": Ld},
        {"type": "quad",  "L": Lq, "G": -G0},
        {"type": "drift", "L": 0.5 * Ld},
    ]

    # ---------------------------
    # One-cell matrices + matched Twiss
    # ---------------------------
    Mx_cell = np.eye(2)
    My_cell = np.eye(2)
    for elem in cell:
        Mx_e, My_e = ll.element_matrices_xy(elem, p0=pz_ref, q=q)
        Mx_cell = Mx_e @ Mx_cell
        My_cell = My_e @ My_cell

    twx_m = ll.twiss_matched_from_M2x2(Mx_cell)
    twy_m = ll.twiss_matched_from_M2x2(My_cell)

    if not (twx_m["stable"] and twy_m["stable"]):
        raise RuntimeError("FODO cell unstable; cannot perform mismatch study.")

    # ---------------------------
    # Introduce controlled mismatch
    # ---------------------------
    eps = 2.0e-6

    alpha_x0 = twx_m["alpha"]
    beta_x0  = 1.5 * twx_m["beta"]   # 50% mismatch

    alpha_y0 = twy_m["alpha"]
    beta_y0  = 0.7 * twy_m["beta"]   # asymmetric mismatch

    # ---------------------------
    # Matrix propagation (short lattice)
    # ---------------------------
    n_cells = 6
    elements = cell * n_cells

    lat = ll.lattice_transfer_along_s(
        elements, p0=pz_ref, q=q, slices_per_element=8
    )
    s = lat["s"]
    Mx_s = lat["Mx"]
    My_s = lat["My"]

    Sigx0 = ll.sigma2_from_twiss(eps, alpha_x0, beta_x0)
    Sigy0 = ll.sigma2_from_twiss(eps, alpha_y0, beta_y0)

    sigx_mat = np.zeros_like(s)
    sigy_mat = np.zeros_like(s)

    for i in range(len(s)):
        Sx = Mx_s[i] @ Sigx0 @ Mx_s[i].T
        Sy = My_s[i] @ Sigy0 @ My_s[i].T
        sigx_mat[i] = math.sqrt(Sx[0, 0])
        sigy_mat[i] = math.sqrt(Sy[0, 0])

    # ---------------------------
    # Tracking-based envelope
    # ---------------------------
    Np = 5000
    U4 = ll.generate_beam_4d(
        Np,
        eps, alpha_x0, beta_x0,
        eps, alpha_y0, beta_y0,
        dist="gaussian"
    )

    R0, P0 = ll.beam4d_to_RP(U4, pz_ref=pz_ref, z0=0.0)

        # ---------------------------
    # Tracking-based envelope (moments)
    # ---------------------------
    B_func = ll.hard_edge_quads_B_from_elements(elements)
    E_func = ll.zero_field

    total_L = sum(e["L"] for e in elements)

    # Choose dt from a target longitudinal step ds and the correct relativistic vz.
    m = particle.m
    c = ll.c
    gamma0 = math.sqrt(1.0 + (pz_ref / (m * c))**2)
    vz0 = pz_ref / (gamma0 * m)

    # Spatial step target (m). 0.5–1.0 mm is typically safe for these hard-edge demos.
    ds = 5e-4
    n_steps = int(math.ceil(total_L / ds))
    dt = ds / vz0

    # Track and sample often enough to resolve beating
    sample_every = max(1, n_steps // 800)  # ~800 samples across the lattice

    trk = ll.track_beam_moments(
        R0, P0,
        t0=0.0,
        dt=dt,
        n_steps=n_steps,
        particle=particle,
        E_func=E_func,
        B_func=B_func,
        stepper=ll.step_boris_relativistic,
        sample_every=sample_every
    )

    s_trk = trk["s"]
    sigx_trk = trk["sig_x"]
    sigy_trk = trk["sig_y"]

    # Hard sanity check: tracking s should end near the lattice length.
    if not (0.5 * total_L <= s_trk[-1] <= 2.0 * total_L):
        raise RuntimeError(
            f"Tracking longitudinal coordinate is inconsistent: "
            f"s_end={s_trk[-1]:.3e} m, expected ~{total_L:.3e} m. "
            f"Check dt/ds/vz0."
        )


    # ---------------------------
    # Plot
    # ---------------------------
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(s,     sigx_mat * 1e3, label=r"matrix $\sigma_x$")
    plt.plot(s,     sigy_mat * 1e3, label=r"matrix $\sigma_y$")
    plt.plot(s_trk, sigx_trk * 1e3, "--", label=r"tracking $\sigma_x$")
    plt.plot(s_trk, sigy_trk * 1e3, "--", label=r"tracking $\sigma_y$")

    plt.xlabel(r"$s$ [m]")
    plt.ylabel(r"RMS envelope [mm]")
    plt.title("Short FODO: envelope beating from mismatched Twiss")
    plt.grid(True)
    plt.legend()

    savefig("fig_shortfodo_mismatch_tracking_vs_matrix.png")


def fig_minimal_rf_energy_gain() -> None:
    """
    Minimal longitudinal bookkeeping model: repeated thin-gap RF energy kicks and phase advance.
    """
    particle = ll.ELECTRON

    # Create a small ensemble so mean and spread are visible (still deterministic).
    rng = np.random.default_rng(202502)
    N = 2000

    # U6 columns: [x,x',y,y',K,phi]
    U6 = np.zeros((N, 6), dtype=float)

    # Initial kinetic energy (J)
    K0_MeV = 5.0
    K0_J = ll.eV_to_J(K0_MeV * 1.0e6)
    U6[:, 4] = K0_J

    # Start near crest for an electron: choose phi ~ pi so q cos(phi) is positive.
    U6[:, 5] = math.pi + 0.05 * rng.standard_normal(N)

    # RF parameters
    V0 = 120e3       # volts (gap voltage)
    f_rf = 1.3e9     # Hz
    L_between = 0.20 # m
    n_gaps = 20

    s_list = [0.0]
    Kmean = [float(np.mean(U6[:, 4]))]

    s = 0.0
    for _ in range(n_gaps):
        U6 = ll.rf_gap_kick(U6, V0=V0, particle=particle)
        s += L_between
        U6 = ll.rf_phase_advance(U6, f_rf=f_rf, L=L_between)

        s_list.append(s)
        Kmean.append(float(np.mean(U6[:, 4])))

    s_arr = np.array(s_list, dtype=float)
    Kmean = np.array(Kmean, dtype=float)

    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(s_arr, Kmean / ll.eV_to_J(1.0e6), marker="o")
    plt.xlabel(r"$s$ [m]")
    plt.ylabel(r"mean kinetic energy [MeV]")
    plt.title("Minimal RF model: mean energy gain from repeated thin-gap kicks")
    plt.grid(True)
    savefig("fig_minimal_rf_energy_gain.png")


def main() -> None:
    fig_helix_boris()
    fig_energy_drift_boris_vs_rk4()
    fig_integrator_convergence_uniform_Ez()
    fig_phase_space_and_twiss()
    fig_fodo_matched_envelope()
    fig_shortfodo_mismatch_tracking_vs_matrix()
    fig_minimal_rf_energy_gain()

    print("All report figures generated.")



if __name__ == "__main__":
    main()
