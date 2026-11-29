from collections.abc import Callable
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import numpy as np


def kepler_accel(r: np.ndarray, mu: float = 1.0) -> np.ndarray:
    """Compute gravitational acceleration a = -mu * r / |r|^3."""
    dist = np.linalg.norm(r)
    return -mu * r / (dist**3)


def kepler_ics(a: float = 1.0, e: float = 0.6, mu: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return initial position and velocity at perihelion for an ellipse (a, e)."""
    r0 = np.array([a * (1.0 - e), 0.0], dtype=float)
    v0 = np.array([0.0, np.sqrt((mu / a) * (1.0 + e) / (1.0 - e))], dtype=float)
    return r0, v0


def exact_kepler_orbit(a: float = 1.0, e: float = 0.6, num_points: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) coordinates of the exact analytical Keplerian ellipse."""
    theta = np.linspace(0.0, 2.0 * np.pi, num_points)
    r = a * (1.0 - e**2) / (1.0 + e * np.cos(theta))
    return r * np.cos(theta), r * np.sin(theta)


def compute_invariants(
    r: np.ndarray,
    v: np.ndarray,
    mu: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Energy, Angular Momentum L_z, and perihelion angle from LRL vector."""
    dist = np.linalg.norm(r, axis=1)
    speed_sq = np.sum(v**2, axis=1)

    energy = 0.5 * speed_sq - mu / dist
    lz = r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]

    # Laplace-Runge-Lenz vector A = v x L - mu * r / |r|
    ax = v[:, 1] * lz - mu * (r[:, 0] / dist)
    ay = -v[:, 0] * lz - mu * (r[:, 1] / dist)
    perihelion_angle = np.unwrap(np.arctan2(ay, ax))

    return energy, lz, perihelion_angle

def exact_kepler_position(
    t: np.ndarray,
    a: float = 1.0,
    e: float = 0.6,
    mu: float = 1.0,
    t_start: float = 0.0,
    tol: float = 1e-14,
    max_iter: int = 50,
) -> np.ndarray:
    """Compute exact (x, y) positions at times t by solving Kepler's equation."""
    n = np.sqrt(mu / (a**3))          # Mean motion
    M = n * (t - t_start)             # Mean anomaly (M = 0 at perihelion)

    # Solve E - e*sin(E) = M via vectorized Newton-Raphson
    E = M.copy()
    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        df = 1.0 - e * np.cos(E)
        delta = f / df
        E -= delta
        if np.max(np.abs(delta)) < tol:
            break

    x = a * (np.cos(E) - e)
    y = a * np.sqrt(1.0 - e**2) * np.sin(E)
    return np.column_stack((x, y))


# 1. Explicit Euler (non-symplectic, 1st order)
def solve_euler(
    r0: np.ndarray,
    v0: np.ndarray,
    mu: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    r = np.empty((num_steps, 2), dtype=float)
    v = np.empty((num_steps, 2), dtype=float)

    r[0], v[0] = r0, v0
    for i in range(1, num_steps):
        a = kepler_accel(r[i - 1], mu)
        r[i] = r[i - 1] + h * v[i - 1]
        v[i] = v[i - 1] + h * a

    return t, r, v


# 2. Classical RK4 (non-symplectic, 4th order)
def solve_rk4(
    r0: np.ndarray,
    v0: np.ndarray,
    mu: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    r = np.empty((num_steps, 2), dtype=float)
    v = np.empty((num_steps, 2), dtype=float)

    r[0], v[0] = r0, v0
    for i in range(1, num_steps):
        ri, vi = r[i - 1], v[i - 1]

        k1_r = h * vi
        k1_v = h * kepler_accel(ri, mu)

        k2_r = h * (vi + 0.5 * k1_v)
        k2_v = h * kepler_accel(ri + 0.5 * k1_r, mu)

        k3_r = h * (vi + 0.5 * k2_v)
        k3_v = h * kepler_accel(ri + 0.5 * k2_r, mu)

        k4_r = h * (vi + k3_v)
        k4_v = h * kepler_accel(ri + k3_r, mu)

        r[i] = ri + (k1_r + 2 * k2_r + 2 * k3_r + k4_r) / 6.0
        v[i] = vi + (k1_v + 2 * k2_v + 2 * k3_v + k4_v) / 6.0

    return t, r, v


# 3. Symplectic Euler (symplectic, 1st order)
def solve_euler_symplectic(
    r0: np.ndarray,
    v0: np.ndarray,
    mu: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    r = np.empty((num_steps, 2), dtype=float)
    v = np.empty((num_steps, 2), dtype=float)

    r[0], v[0] = r0, v0
    for i in range(1, num_steps):
        a = kepler_accel(r[i - 1], mu)
        v[i] = v[i - 1] + h * a
        r[i] = r[i - 1] + h * v[i]

    return t, r, v


# 4. Velocity Verlet (symplectic, 2nd order)
def solve_verlet(
    r0: np.ndarray,
    v0: np.ndarray,
    mu: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    r = np.empty((num_steps, 2), dtype=float)
    v = np.empty((num_steps, 2), dtype=float)

    r[0], v[0] = r0, v0
    a_curr = kepler_accel(r[0], mu)
    for i in range(1, num_steps):
        r[i] = r[i - 1] + h * v[i - 1] + 0.5 * (h**2) * a_curr
        a_next = kepler_accel(r[i], mu)
        v[i] = v[i - 1] + 0.5 * h * (a_curr + a_next)
        a_curr = a_next

    return t, r, v


def plot_kepler_diagnostics(
    methods: list[Callable],
    a: float,
    e: float,
    mu: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
    save_path: str = "output/kepler_diagnostics.png",
) -> None:
    """Plot 2D orbits, relative energy error, angular momentum error, and perihelion precession."""
    r0, v0 = kepler_ics(a, e, mu)
    x_exact, y_exact = exact_kepler_orbit(a, e)
    e0 = -mu / (2.0 * a)
    lz0 = r0[0] * v0[1] - r0[1] * v0[0]
    period = 2.0 * np.pi * np.sqrt(a**3 / mu)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax_orb, ax_en = axes[0]
    ax_lz, ax_pre = axes[1]

    # Exact orbit & central star
    ax_orb.plot(0, 0, "y*", markersize=14, markeredgecolor="k", label="Central Mass", zorder=11)
    ax_orb.plot(x_exact, y_exact, "k--", linewidth=1.5, label="Exact Ellipse", zorder=10)

    for method in methods:
        t, r, v = method(r0, v0, mu, t_start, t_stop, num_steps)
        energy, lz, peri_angle = compute_invariants(r, v, mu)
        orbits = t / period
        label = method.__name__

        ax_orb.plot(r[:, 0], r[:, 1], label=label, alpha=0.85)
        ax_en.plot(orbits, (energy - e0) / abs(e0), label=label)
        ax_lz.plot(orbits, lz - lz0, label=label)
        ax_pre.plot(orbits, np.degrees(peri_angle), label=label)

    ax_orb.set_title("Planar Kepler Orbits")
    ax_orb.set_xlabel("$x$")
    ax_orb.set_ylabel("$y$")
    ax_orb.set_aspect("equal", adjustable="datalim")
    ax_orb.grid(True, alpha=0.3)
    ax_orb.legend(fontsize="small")

    ax_en.set_title("Relative Energy Error $(E - E_0) / |E_0|$")
    ax_en.set_xlabel("Orbits ($t / T$)")
    ax_en.set_ylabel("Relative Error")
    ax_en.grid(True, alpha=0.3)
    ax_en.legend(fontsize="small")

    ax_lz.set_title("Angular Momentum Error $L_z - L_{z,0}$")
    ax_lz.set_xlabel("Orbits ($t / T$)")
    ax_lz.set_ylabel("$\\Delta L_z$")
    ax_lz.grid(True, alpha=0.3)
    ax_lz.legend(fontsize="small")

    ax_pre.set_title("Artificial Perihelion Precession (LRL Angle)")
    ax_pre.set_xlabel("Orbits ($t / T$)")
    ax_pre.set_ylabel("Perihelion Angle (deg)")
    ax_pre.grid(True, alpha=0.3)
    ax_pre.legend(fontsize="small")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def animate_kepler(
    methods: list[Callable],
    a: float,
    e: float,
    mu: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
    frame_stride: int = 5,
    interval_ms: int = 30,
    save_path: str | None = "output/kepler_orbits.gif",
    show: bool = False,
) -> FuncAnimation:
    """Animate 2D orbital trajectories alongside relative energy error."""
    r0, v0 = kepler_ics(a, e, mu)
    x_exact, y_exact = exact_kepler_orbit(a, e)
    e0 = -mu / (2.0 * a)
    period = 2.0 * np.pi * np.sqrt(a**3 / mu)

    results = []
    for method in methods:
        t, r, v = method(r0, v0, mu, t_start, t_stop, num_steps)
        energy, _, _ = compute_invariants(r, v, mu)
        rel_err = (energy - e0) / abs(e0)
        results.append((method.__name__, t / period, r, rel_err))

    fig, (ax_orb, ax_en) = plt.subplots(1, 2, figsize=(13, 5.5))

    ax_orb.plot(0, 0, "y*", markersize=14, markeredgecolor="k", zorder=11)
    ax_orb.plot(x_exact, y_exact, "k--", alpha=0.5, label="Exact")
    lim = a * (1.0 + e) * 1.4
    ax_orb.set_xlim(-lim, lim)
    ax_orb.set_ylim(-lim, lim)
    ax_orb.set_aspect("equal")
    ax_orb.set_title("Orbital Motion")
    ax_orb.set_xlabel("$x$")
    ax_orb.set_ylabel("$y$")
    ax_orb.grid(True, alpha=0.3)

    max_err = max(np.max(np.abs(res[3])) for res in results) * 1.15
    ax_en.axhline(0.0, color="k", linestyle="--", alpha=0.4)
    ax_en.set_xlim(0, (t_stop - t_start) / period)
    ax_en.set_ylim(-max_err, max_err)
    ax_en.set_title("Relative Energy Error")
    ax_en.set_xlabel("Orbits ($t / T$)")
    ax_en.set_ylabel("$(E - E_0) / |E_0|$")
    ax_en.grid(True, alpha=0.3)

    orb_lines, orb_dots, en_lines = [], [], []
    for idx, (name, _, _, _) in enumerate(results):
        color = f"C{idx}"
        (o_line,) = ax_orb.plot([], [], color=color, alpha=0.7, label=name)
        (o_dot,) = ax_orb.plot([], [], "o", color=color, markersize=7)
        (e_line,) = ax_en.plot([], [], color=color, label=name)
        orb_lines.append(o_line)
        orb_dots.append(o_dot)
        en_lines.append(e_line)

    ax_orb.legend(loc="upper right", fontsize="small")
    title = fig.suptitle("Orbit 0.00")
    frames = range(0, num_steps, frame_stride)

    def update(frame: int):
        title.set_text(f"Orbit {results[0][1][frame]:.2f}")
        for idx, (_, orbits, r, rel_err) in enumerate(results):
            orb_lines[idx].set_data(r[: frame + 1, 0], r[: frame + 1, 1])
            orb_dots[idx].set_data([r[frame, 0]], [r[frame, 1]])
            en_lines[idx].set_data(orbits[: frame + 1], rel_err[: frame + 1])
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=interval_ms, repeat=True)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fps = max(1, round(1000 / interval_ms))
        ext = Path(save_path).suffix.lower()
        writer = PillowWriter(fps=fps) if ext == ".gif" else FFMpegWriter(fps=fps, bitrate=1800)
        anim.save(save_path, writer=writer, dpi=120)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return anim

def plot_kepler_convergence(
    methods: list[Callable],
    a: float,
    e: float,
    mu: float,
    t_start: float,
    t_stop: float,
    step_counts: list[int] | np.ndarray,
    save_path: str = "output/kepler_convergence.png",
) -> None:
    """Plot max Euclidean position error vs. step size on a log-log scale."""
    r0, v0 = kepler_ics(a, e, mu)
    step_counts = np.asarray(step_counts, dtype=int)
    h_values = (t_stop - t_start) / step_counts

    fig, ax = plt.subplots(figsize=(8, 6))

    for method in methods:
        errors = []
        for n in step_counts:
            t, r, _ = method(r0, v0, mu, t_start, t_stop, int(n))
            r_exact = exact_kepler_position(t, a, e, mu, t_start)
            max_error = np.max(np.linalg.norm(r - r_exact, axis=1))
            errors.append(max_error)

        errors = np.asarray(errors)
        slope = np.polyfit(np.log(h_values), np.log(errors), 1)[0]
        ax.loglog(h_values, errors, "o-", label=f"{method.__name__} (slope ≈ {slope:.2f})")

    # Reference slope lines for O(h), O(h^2), and O(h^4)
    h_ref = np.array([h_values.min(), h_values.max()])
    for order, anchor in [(1, 1e-1), (2, 1e-4), (4, 1e-10)]:
        ref_line = anchor * (h_ref / h_ref[0]) ** order
        ax.loglog(h_ref, ref_line, "k--", alpha=0.35, linewidth=1)
        ax.text(h_ref[-1] * 1.05, ref_line[-1], f"$O(h^{order})$", va="center", fontsize=9, color="gray")

    ax.set_title("Kepler Global Error Convergence (Log-Log)")
    ax.set_xlabel("Step Size $h$")
    ax.set_ylabel("Max Position Error $\\max \\|\\mathbf{r} - \\mathbf{r}_{\\mathrm{exact}}\\|_2$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def main() -> None:
    a = 1.0
    e = 0.6       # Moderately eccentric orbit highlights perihelion behavior
    mu = 1.0
    period = 2.0 * np.pi * np.sqrt(a**3 / mu)

    t_start = 0.0
    n_orbits = 10
    t_stop = n_orbits * period
    num_steps = 2000  # 200 steps per orbit

    # 1. All four methods over 10 orbits
    all_methods = [solve_euler, solve_rk4, solve_euler_symplectic, solve_verlet]
    plot_kepler_diagnostics(all_methods, a, e, mu, t_start, t_stop, num_steps, "output/kepler_all_10orbits.png")

    # 2. Long-term benchmark (excluding Explicit Euler, which escapes quickly)
    long_methods = [solve_rk4, solve_euler_symplectic, solve_verlet]
    plot_kepler_diagnostics(
        long_methods, a, e, mu, t_start, 200 * period, 200 * 100, "output/kepler_long_200orbits.png"
    )

    # 3. Animation over 5 orbits
    animate_kepler(
        all_methods, a, e, mu, t_start, 5 * period, 1000,
        frame_stride=5, interval_ms=30, save_path="output/kepler_orbits.gif", show=False,
    )

    step_counts = [500, 1000, 2000, 4000, 8000]
    plot_kepler_convergence(
        all_methods, a, e, mu, t_start, 2.0 * period, step_counts,
        save_path="output/kepler_convergence.png",
    )

if __name__ == "__main__":
    main()