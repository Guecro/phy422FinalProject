from collections.abc import Callable
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import numpy as np
from scipy.special import ellipj, ellipk


def pendulum_accel(q: float, omega0: float = 1.0) -> float:
    """Compute angular acceleration dv/dt = -omega0^2 * sin(q)."""
    return -(omega0**2) * np.sin(q)


def pendulum_energy(q: np.ndarray, p: np.ndarray, omega0: float = 1.0) -> np.ndarray:
    """Compute total mechanical energy H(q, p) = 0.5*p^2 - omega0^2*cos(q)."""
    return 0.5 * p**2 - (omega0**2) * np.cos(q)


def exact_pendulum(
    t: np.ndarray,
    q0: float,
    omega0: float = 1.0,
    t_start: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (q, p, E) for a nonlinear pendulum released from rest at q0 in (0, pi)."""
    k = np.sin(0.5 * q0)
    m = k**2
    u = omega0 * (t - t_start)

    sn, cn, dn, _ = ellipj(u, m)
    q_exact = 2.0 * np.arcsin(np.clip(k * cn / dn, -1.0, 1.0))
    p_exact = -2.0 * omega0 * k * np.sqrt(1.0 - m) * (sn / dn)
    e_exact = np.full_like(t, -(omega0**2) * np.cos(q0), dtype=float)
    return q_exact, p_exact, e_exact


# 1. Explicit Euler (non-symplectic, 1st order)
def solve_euler(
    q0: float,
    p0: float,
    omega0: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    q = np.empty(num_steps, dtype=float)
    p = np.empty(num_steps, dtype=float)

    q[0], p[0] = q0, p0
    for i in range(1, num_steps):
        a = pendulum_accel(q[i - 1], omega0)
        q[i] = q[i - 1] + h * p[i - 1]
        p[i] = p[i - 1] + h * a

    return t, q, p


# 2. Classical RK4 (non-symplectic, 4th order)
def solve_rk4(
    q0: float,
    p0: float,
    omega0: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    q = np.empty(num_steps, dtype=float)
    p = np.empty(num_steps, dtype=float)

    q[0], p[0] = q0, p0
    for i in range(1, num_steps):
        qi, pi = q[i - 1], p[i - 1]

        k1_q = h * pi
        k1_p = h * pendulum_accel(qi, omega0)

        k2_q = h * (pi + 0.5 * k1_p)
        k2_p = h * pendulum_accel(qi + 0.5 * k1_q, omega0)

        k3_q = h * (pi + 0.5 * k2_p)
        k3_p = h * pendulum_accel(qi + 0.5 * k2_q, omega0)

        k4_q = h * (pi + k3_p)
        k4_p = h * pendulum_accel(qi + k3_q, omega0)

        q[i] = qi + (k1_q + 2 * k2_q + 2 * k3_q + k4_q) / 6.0
        p[i] = pi + (k1_p + 2 * k2_p + 2 * k3_p + k4_p) / 6.0

    return t, q, p


# 3. Symplectic Euler (symplectic, 1st order)
def solve_euler_symplectic(
    q0: float,
    p0: float,
    omega0: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    q = np.empty(num_steps, dtype=float)
    p = np.empty(num_steps, dtype=float)

    q[0], p[0] = q0, p0
    for i in range(1, num_steps):
        a = pendulum_accel(q[i - 1], omega0)
        p[i] = p[i - 1] + h * a
        q[i] = q[i - 1] + h * p[i]

    return t, q, p


# 4. Velocity Verlet (symplectic, 2nd order)
def solve_verlet(
    q0: float,
    p0: float,
    omega0: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = (t_stop - t_start) / num_steps
    t = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    q = np.empty(num_steps, dtype=float)
    p = np.empty(num_steps, dtype=float)

    q[0], p[0] = q0, p0
    a_curr = pendulum_accel(q[0], omega0)
    for i in range(1, num_steps):
        q[i] = q[i - 1] + h * p[i - 1] + 0.5 * (h**2) * a_curr
        a_next = pendulum_accel(q[i], omega0)
        p[i] = p[i - 1] + 0.5 * h * (a_curr + a_next)
        a_curr = a_next

    return t, q, p


def plot_pendulum_diagnostics(
    methods: list[Callable],
    q0: float,
    p0: float,
    omega0: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
    save_path: str = "output/pendulum_diagnostics.png",
) -> None:
    """Plot angle vs. time, phase space with separatrix, and total energy."""
    t_exact = np.linspace(t_start, t_stop, max(1000, num_steps * 2))
    q_exact, p_exact, e_exact = exact_pendulum(t_exact, q0, omega0, t_start)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax_q, ax_phase, ax_e = axes

    # Draw exact trajectory (when p0 == 0)
    if p0 == 0.0:
        ax_q.plot(t_exact, q_exact, "k--", linewidth=1.4, label="Exact", zorder=10)
        ax_phase.plot(q_exact, p_exact, "k--", linewidth=1.4, label="Exact", zorder=10)
        ax_e.plot(t_exact, e_exact, "k--", linewidth=1.4, label="Exact", zorder=10)

    # Draw phase-space separatrix: p = +/- 2*omega0*cos(q/2)
    q_sep = np.linspace(-np.pi, np.pi, 400)
    p_sep = 2.0 * omega0 * np.cos(0.5 * q_sep)
    ax_phase.plot(q_sep, p_sep, "r:", linewidth=1.2, alpha=0.7, label="Separatrix")
    ax_phase.plot(q_sep, -p_sep, "r:", linewidth=1.2, alpha=0.7)
    ax_e.axhline(omega0**2, color="r", linestyle=":", linewidth=1.2, alpha=0.7, label="Separatrix Energy")

    for method in methods:
        t, q, p = method(q0, p0, omega0, t_start, t_stop, num_steps)
        energy = pendulum_energy(q, p, omega0)
        label = method.__name__

        ax_q.plot(t, q, label=label, alpha=0.85)
        ax_phase.plot(q, p, label=label, alpha=0.85)
        ax_e.plot(t, energy, label=label, alpha=0.85)

    ax_q.set_title("Angle vs. Time")
    ax_q.set_xlabel("Time $t$")
    ax_q.set_ylabel("Angle $q(t)$ [rad]")
    ax_q.grid(True, alpha=0.3)
    ax_q.legend(fontsize="small")

    ax_phase.set_title("Phase Space & Separatrix")
    ax_phase.set_xlabel("Angle $q$ [rad]")
    ax_phase.set_ylabel("Momentum $p$")
    ax_phase.grid(True, alpha=0.3)
    ax_phase.legend(fontsize="small")

    ax_e.set_title("Total Energy vs. Time")
    ax_e.set_xlabel("Time $t$")
    ax_e.set_ylabel("Energy $E(t)$")
    ax_e.grid(True, alpha=0.3)
    ax_e.legend(fontsize="small")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_pendulum_convergence(
    methods: list[Callable],
    q0: float,
    omega0: float,
    t_start: float,
    t_stop: float,
    step_counts: list[int] | np.ndarray,
    save_path: str = "output/pendulum_convergence.png",
) -> None:
    """Plot max angle error vs. step size on a log-log scale (released from rest)."""
    step_counts = np.asarray(step_counts, dtype=int)
    h_values = (t_stop - t_start) / step_counts

    fig, ax = plt.subplots(figsize=(8, 6))

    for method in methods:
        errors = []
        for n in step_counts:
            t, q, _ = method(q0, 0.0, omega0, t_start, t_stop, int(n))
            q_exact, _, _ = exact_pendulum(t, q0, omega0, t_start)
            errors.append(np.max(np.abs(q - q_exact)))

        errors = np.asarray(errors)
        slope = np.polyfit(np.log(h_values), np.log(errors), 1)[0]
        ax.loglog(h_values, errors, "o-", label=f"{method.__name__} (slope ≈ {slope:.2f})")

    h_ref = np.array([h_values.min(), h_values.max()])
    for order, anchor in [(1, 1e-1), (2, 1e-3), (4, 1e-8)]:
        ref_line = anchor * (h_ref / h_ref[0]) ** order
        ax.loglog(h_ref, ref_line, "k--", alpha=0.35, linewidth=1)
        ax.text(h_ref[-1] * 1.05, ref_line[-1], f"$O(h^{order})$", va="center", fontsize=9, color="gray")

    ax.set_title("Nonlinear Pendulum Global Error Convergence (Log-Log)")
    ax.set_xlabel("Step Size $h$")
    ax.set_ylabel("Max Angle Error $\\max|q - q_{\\mathrm{exact}}|$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def animate_pendulum(
    methods: list[Callable],
    q0: float,
    p0: float,
    omega0: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
    frame_stride: int = 2,
    interval_ms: int = 30,
    save_path: str | None = "output/pendulum_motion.gif",
    show: bool = False,
) -> FuncAnimation:
    """Animate 2D swinging pendulums alongside phase space and energy."""
    results = []
    for method in methods:
        t, q, p = method(q0, p0, omega0, t_start, t_stop, num_steps)
        e = pendulum_energy(q, p, omega0)
        results.append((method.__name__, t, q, p, e))

    t_grid = results[0][1]
    q_exact, p_exact, e_exact = exact_pendulum(t_grid, q0, omega0, t_start)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_bob, ax_q = axes[0]
    ax_phase, ax_e = axes[1]

    # 1. 2D Swinging Pendulum
    ax_bob.plot(0, 0, "ko", markersize=6, zorder=10)
    ax_bob.set_xlim(-1.25, 1.25)
    ax_bob.set_ylim(-1.25, 1.25)
    ax_bob.set_aspect("equal")
    ax_bob.set_title("Pendulum Motion")
    ax_bob.grid(True, alpha=0.3)

    # 2. Angle vs. Time
    ax_q.plot(t_grid, q_exact, "k--", alpha=0.5, label="Exact")
    q_lim = max(np.pi, *(np.max(np.abs(r[2])) for r in results)) * 1.1
    ax_q.set_xlim(t_start, t_stop)
    ax_q.set_ylim(-q_lim, q_lim)
    ax_q.set_title("Angle vs. Time")
    ax_q.set_xlabel("Time $t$")
    ax_q.set_ylabel("$q(t)$")
    ax_q.grid(True, alpha=0.3)

    # 3. Phase Space
    q_sep = np.linspace(-np.pi, np.pi, 300)
    p_sep = 2.0 * omega0 * np.cos(0.5 * q_sep)
    ax_phase.plot(q_sep, p_sep, "r:", alpha=0.6, label="Separatrix")
    ax_phase.plot(q_sep, -p_sep, "r:", alpha=0.6)
    ax_phase.plot(q_exact, p_exact, "k--", alpha=0.5, label="Exact")
    p_lim = max(2.2 * omega0, *(np.max(np.abs(r[3])) for r in results)) * 1.1
    ax_phase.set_xlim(-q_lim, q_lim)
    ax_phase.set_ylim(-p_lim, p_lim)
    ax_phase.set_title("Phase Space")
    ax_phase.set_xlabel("$q$")
    ax_phase.set_ylabel("$p$")
    ax_phase.grid(True, alpha=0.3)

    # 4. Energy vs. Time
    ax_e.axhline(omega0**2, color="r", linestyle=":", alpha=0.6, label="Separatrix")
    ax_e.plot(t_grid, e_exact, "k--", alpha=0.5, label="Exact")
    e_min = min(np.min(e_exact), *(np.min(r[4]) for r in results)) - 0.2
    e_max = max(omega0**2, *(np.max(r[4]) for r in results)) + 0.2
    ax_e.set_xlim(t_start, t_stop)
    ax_e.set_ylim(e_min, e_max)
    ax_e.set_title("Total Energy vs. Time")
    ax_e.set_xlabel("Time $t$")
    ax_e.set_ylabel("$E(t)$")
    ax_e.grid(True, alpha=0.3)

    all_series = [("Exact", t_grid, q_exact, p_exact, e_exact)] + results
    colors = ["black"] + [f"C{i}" for i in range(len(results))]

    rods, bobs, q_lines, ph_lines, ph_dots, e_lines = [], [], [], [], [], []
    for idx, ((name, *_), color) in enumerate(zip(all_series, colors)):
        (rod,) = ax_bob.plot([], [], color=color, linewidth=1.8, alpha=0.75)
        (bob,) = ax_bob.plot([], [], "o", color=color, markersize=9, label=name)
        (ph_dot,) = ax_phase.plot([], [], "o", color=color, markersize=6)
        rods.append(rod)
        bobs.append(bob)
        ph_dots.append(ph_dot)

        if idx == 0:
            q_lines.append(None)
            ph_lines.append(None)
            e_lines.append(None)
        else:
            (ql,) = ax_q.plot([], [], color=color, label=name)
            (pl,) = ax_phase.plot([], [], color=color, label=name)
            (el,) = ax_e.plot([], [], color=color, label=name)
            q_lines.append(ql)
            ph_lines.append(pl)
            e_lines.append(el)

    ax_bob.legend(loc="upper right", fontsize="small")
    title = fig.suptitle(f"t = {t_start:.2f}")
    frames = range(0, num_steps, frame_stride)

    def update(frame: int):
        title.set_text(f"t = {t_grid[frame]:.2f}")
        for idx, (_, t_arr, q_arr, p_arr, e_arr) in enumerate(all_series):
            qn, pn = q_arr[frame], p_arr[frame]
            x_bob, y_bob = np.sin(qn), -np.cos(qn)
            rods[idx].set_data([0.0, x_bob], [0.0, y_bob])
            bobs[idx].set_data([x_bob], [y_bob])
            ph_dots[idx].set_data([qn], [pn])

            if q_lines[idx] is not None:
                q_lines[idx].set_data(t_arr[: frame + 1], q_arr[: frame + 1])
                ph_lines[idx].set_data(q_arr[: frame + 1], p_arr[: frame + 1])
                e_lines[idx].set_data(t_arr[: frame + 1], e_arr[: frame + 1])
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


def main() -> None:
    omega0 = 1.0
    q0 = 0.95 * np.pi   # Near-separatrix initial angle
    p0 = 0.0
    k = np.sin(0.5 * q0)
    period = (4.0 / omega0) * ellipk(k**2)

    methods = [solve_euler, solve_rk4, solve_euler_symplectic, solve_verlet]

    # 1. Near-separatrix diagnostics over 3 nonlinear periods
    plot_pendulum_diagnostics(
        methods, q0, p0, omega0, 0.0, 3.0 * period, 600,
        save_path="output/pendulum_separatrix.png",
    )

    # 2. Log-log convergence test (moderate nonlinear amplitude, e.g. 2.0 rad)
    step_counts = [200, 400, 800, 1600, 3200]
    plot_pendulum_convergence(
        methods, q0=2.0, omega0=omega0, t_start=0.0, t_stop=20.0,
        step_counts=step_counts, save_path="output/pendulum_convergence.png",
    )

    # 3. Animation over 2 nonlinear periods
    animate_pendulum(
        methods, q0, p0, omega0, 0.0, 2.0 * period, 400,
        frame_stride=2, interval_ms=30, save_path="output/pendulum_motion.gif", show=False,
    )


if __name__ == "__main__":
    main()