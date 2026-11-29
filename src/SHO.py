import numpy as np
from collections.abc import Callable
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

def SHO(x, v, omega):
    """Compute the time derivatives for a Simple Harmonic Oscillator (SHO).

    Parameters
    ----------
    x:
        Current position.
    v:
        Current velocity.
    omega:
        Angular frequency of the motion.

    Returns
    -------
    tuple[float, float]
        Derivatives ``(dx_dt, dv_dt)`` at the current state.
    """
    dx_dt = v
    dv_dt = -omega ** 2 * x
    return dx_dt, dv_dt

def exact_sho(
    t: np.ndarray,
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the exact analytical solution for the Simple Harmonic Oscillator.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays ``(x_exact, v_exact, energy_exact)`` evaluated at ``t``.
    """
    dt = t - t_start
    x_exact = x0 * np.cos(omega * dt) + (v0 / omega) * np.sin(omega * dt)
    v_exact = -x0 * omega * np.sin(omega * dt) + v0 * np.cos(omega * dt)
    energy_exact = np.full_like(t, 0.5 * v0**2 + 0.5 * (omega**2) * x0**2, dtype=float)
    return x_exact, v_exact, energy_exact

# Explicit Euler - non-symplectic
def solve_euler(
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the SHO with the forward Euler method.

    Parameters
    ----------
    x0:
        Initial position value x(t_start).
    v0:
        Initial velocity value v(t_start).
    omega:
        Angular frequency of the motion.
    t_start:
        Start of the integration interval.
    t_stop:
        End of the integration interval.
    num_steps:
        Number of uniform Euler steps.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays ``(t_points, x_points, v_points)`` containing the stored solution values.

    Notes
    -----
    This is the forward Euler method, which has local truncation error of order
    h^2 and cumulative global error of order h. It is non-symplectic, so total
    mechanical energy drifts upward over time.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if t_stop <= t_start:
        raise ValueError("t_stop must be greater than t_start")

    step_size = (t_stop - t_start) / num_steps
    t_points = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    x_points = np.empty(num_steps, dtype=float)
    v_points = np.empty(num_steps, dtype=float)

    x_value = float(x0)
    v_value = float(v0)
    
    x_points[0] = x_value
    v_points[0] = v_value
    
    for i in range(1, num_steps):
        dx_dt, dv_dt = SHO(x_value, v_value, omega)
        
        x_value += step_size * dx_dt
        v_value += step_size * dv_dt
        
        x_points[i] = x_value
        v_points[i] = v_value
        
    return t_points, x_points, v_points

# RK4 - non-symplectic
def solve_rk4(
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the SHO with the classical fourth-order Runge-Kutta (RK4) method.

    Parameters
    ----------
    x0:
        Initial position value x(t_start).
    v0:
        Initial velocity value v(t_start).
    omega:
        Angular frequency of the motion.
    t_start:
        Start of the integration interval.
    t_stop:
        End of the integration interval.
    num_steps:
        Number of uniform RK4 steps.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays ``(t_points, x_points, v_points)`` containing the stored solution values.

    Notes
    -----
    This is the classical 4th-order Runge-Kutta method, which has local
    truncation error of order h^5 and cumulative global error of order h^4.
    It is non-symplectic, so energy will slowly drift over long integrations.
    """
    if num_steps <= 0:
            raise ValueError("num_steps must be positive")
    if t_stop <= t_start:
        raise ValueError("t_stop must be greater than t_start")
        
    step_size = (t_stop - t_start) / num_steps
    t_points = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    x_points = np.empty(num_steps, dtype=float)
    v_points = np.empty(num_steps, dtype=float)

    x_value = float(x0)
    v_value = float(v0)
    
    x_points[0] = x_value
    v_points[0] = v_value
    
    for i in range(1, num_steps):
        dx_dt, dv_dt = SHO(x_value, v_value, omega)
        
        k1_x = step_size * dx_dt
        k1_v = step_size * dv_dt
        
        dx_dt, dv_dt = SHO(x_value + 0.5 * k1_x, v_value + 0.5 * k1_v, omega)
        k2_x = step_size *  dx_dt
        k2_v = step_size * dv_dt
        
        dx_dt, dv_dt = SHO(x_value + 0.5 * k2_x, v_value + 0.5 * k2_v, omega)
        k3_x = step_size *  dx_dt
        k3_v = step_size * dv_dt
        
        dx_dt, dv_dt = SHO(x_value + k3_x, v_value + k3_v, omega)
        k4_x = step_size * dx_dt
        k4_v = step_size * dv_dt
        
        x_value += (k1_x + 2 * k2_x + 2 * k3_x + k4_x) / 6
        v_value += (k1_v + 2 * k2_v + 2 * k3_v + k4_v) / 6
        
        x_points[i] = x_value
        v_points[i] = v_value
        
    return t_points, x_points, v_points

# Symplectic Euler
def solve_euler_symplectic(
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the SHO with the semi-implicit (symplectic) Euler method.

    Parameters
    ----------
    x0:
        Initial position value x(t_start).
    v0:
        Initial velocity value v(t_start).
    omega:
        Angular frequency of the motion.
    t_start:
        Start of the integration interval.
    t_stop:
        End of the integration interval.
    num_steps:
        Number of uniform symplectic Euler steps.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays ``(t_points, x_points, v_points)`` containing the stored solution values.

    Notes
    -----
    This is the first-order symplectic (semi-implicit) Euler method, which has
    local truncation error of order h^2 and cumulative global error of order h.
    Because it is symplectic, phase-space area is preserved and energy error
    remains bounded over long integrations.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if t_stop <= t_start:
        raise ValueError("t_stop must be greater than t_start")

    step_size = (t_stop - t_start) / num_steps
    t_points = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    x_points = np.empty(num_steps, dtype=float)
    v_points = np.empty(num_steps, dtype=float)

    x_value = float(x0)
    v_value = float(v0)

    x_points[0] = x_value
    v_points[0] = v_value

    for i in range(1, num_steps):
        # 1. Get current acceleration dv_dt from current position
        _, dv_dt = SHO(x_value, v_value, omega)

        # 2. Update velocity first
        v_value += step_size * dv_dt

        # 3. Update position using the NEW velocity
        x_value += step_size * v_value

        x_points[i] = x_value
        v_points[i] = v_value

    return t_points, x_points, v_points

# Velocity Verlet / Leapfrog
def solve_verlet(
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the SHO with the Velocity Verlet method.

    Parameters
    ----------
    x0:
        Initial position value x(t_start).
    v0:
        Initial velocity value v(t_start).
    omega:
        Angular frequency of the motion.
    t_start:
        Start of the integration interval.
    t_stop:
        End of the integration interval.
    num_steps:
        Number of uniform Velocity Verlet steps.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays ``(t_points, x_points, v_points)`` containing the stored solution values.

    Notes
    -----
    This is the second-order Velocity Verlet method, which has local truncation
    error of order h^3 and cumulative global error of order h^2. It is both
    symplectic and time-reversible, keeping energy error bounded over long
    integrations.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if t_stop <= t_start:
        raise ValueError("t_stop must be greater than t_start")

    step_size = (t_stop - t_start) / num_steps
    t_points = np.linspace(t_start, t_stop, num_steps, endpoint=False)
    x_points = np.empty(num_steps, dtype=float)
    v_points = np.empty(num_steps, dtype=float)

    x_value = float(x0)
    v_value = float(v0)

    x_points[0] = x_value
    v_points[0] = v_value

    for i in range(1, num_steps):
        # 1. Acceleration at the current position
        _, a_curr = SHO(x_value, v_value, omega)

        # 2. Full step in position
        x_value += step_size * v_value + 0.5 * (step_size ** 2) * a_curr

        # 3. Acceleration at the NEW position
        _, a_next = SHO(x_value, v_value, omega)

        # 4. Update velocity using the average of old and new accelerations
        v_value += 0.5 * step_size * (a_curr + a_next)

        x_points[i] = x_value
        v_points[i] = v_value

    return t_points, x_points, v_points

def plot_integrators(
    methods: Callable | list[Callable],
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
) -> None:
    """Run and plot one or more SHO integrators alongside the exact solution."""
    if callable(methods):
        methods = [methods]

    # High-resolution time grid for a smooth analytical curve
    t_exact = np.linspace(t_start, t_stop, max(1000, num_steps * 5))
    x_exact, v_exact, e_exact = exact_sho(t_exact, x0, v0, omega, t_start)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax_pos, ax_phase, ax_energy = axes

    # Plot exact analytical reference first
    ax_pos.plot(t_exact, x_exact, "k--", linewidth=1.5, label="Exact", zorder=10)
    ax_phase.plot(x_exact, v_exact, "k--", linewidth=1.5, label="Exact", zorder=10)
    ax_energy.plot(t_exact, e_exact, "k--", linewidth=1.5, label="Exact", zorder=10)

    for method in methods:
        t, x, v = method(x0, v0, omega, t_start, t_stop, num_steps)
        energy = 0.5 * v**2 + 0.5 * (omega**2) * x**2
        label = method.__name__

        ax_pos.plot(t, x, label=label)
        ax_phase.plot(x, v, label=label)
        ax_energy.plot(t, energy, label=label)

    ax_pos.set_title("Position vs. Time")
    ax_pos.set_xlabel("Time $t$")
    ax_pos.set_ylabel("Position $x(t)$")
    ax_pos.grid(True, alpha=0.3)
    ax_pos.legend()

    ax_phase.set_title("Phase Space")
    ax_phase.set_xlabel("Position $x$")
    ax_phase.set_ylabel("Velocity $v$")
    ax_phase.set_aspect("equal", adjustable="datalim")
    ax_phase.grid(True, alpha=0.3)
    ax_phase.legend()

    ax_energy.set_title("Total Energy vs. Time")
    ax_energy.set_xlabel("Time $t$")
    ax_energy.set_ylabel("Energy $E(t)$")
    ax_energy.grid(True, alpha=0.3)
    ax_energy.legend()

    plt.tight_layout()
    plt.savefig("output/sho_integrators.png")
    
def animate_integrators(
    methods: Callable | list[Callable],
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
    t_stop: float,
    num_steps: int,
    interval_ms: int = 30,
    save_path: str | None = None,
    show: bool = True,
) -> FuncAnimation:
    if callable(methods):
        methods = [methods]

    # Pre-compute all numerical trajectories
    results = []
    for method in methods:
        t, x, v = method(x0, v0, omega, t_start, t_stop, num_steps)
        energy = 0.5 * v**2 + 0.5 * (omega**2) * x**2
        results.append((method.__name__, t, x, v, energy))

    t_grid = results[0][1]
    x_exact, v_exact, e_exact = exact_sho(t_grid, x0, v0, omega, t_start)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_part, ax_pos = axes[0]
    ax_phase, ax_energy = axes[1]

    # --- 1. Physical Particle Track ---
    labels = ["Exact"] + [name for name, *_ in results]
    y_lanes = np.arange(len(labels))
    x_max = max(np.max(np.abs(x_exact)), *(np.max(np.abs(r[2])) for r in results)) * 1.15

    ax_part.axvline(0.0, color="gray", linestyle=":", linewidth=1)
    ax_part.set_xlim(-x_max, x_max)
    ax_part.set_ylim(-0.7, len(labels) - 0.3)
    ax_part.set_yticks(y_lanes)
    ax_part.set_yticklabels(labels)
    ax_part.set_xlabel("Position $x$")
    ax_part.set_title("1D Oscillator Motion")
    ax_part.grid(True, axis="x", alpha=0.3)

    # --- 2. Position vs. Time ---
    ax_pos.plot(t_grid, x_exact, "k--", alpha=0.5, label="Exact")
    ax_pos.set_xlim(t_start, t_stop)
    ax_pos.set_ylim(-x_max, x_max)
    ax_pos.set_xlabel("Time $t$")
    ax_pos.set_ylabel("Position $x(t)$")
    ax_pos.set_title("Position vs. Time")
    ax_pos.grid(True, alpha=0.3)

    # --- 3. Phase Space ---
    v_max = max(np.max(np.abs(v_exact)), *(np.max(np.abs(r[3])) for r in results)) * 1.15
    ax_phase.plot(x_exact, v_exact, "k--", alpha=0.5, label="Exact")
    ax_phase.set_xlim(-x_max, x_max)
    ax_phase.set_ylim(-v_max, v_max)
    ax_phase.set_xlabel("Position $x$")
    ax_phase.set_ylabel("Velocity $v$")
    ax_phase.set_title("Phase Space")
    ax_phase.grid(True, alpha=0.3)

    # --- 4. Total Energy vs. Time ---
    e_max = max(np.max(e_exact), *(np.max(r[4]) for r in results)) * 1.15
    ax_energy.plot(t_grid, e_exact, "k--", alpha=0.5, label="Exact")
    ax_energy.set_xlim(t_start, t_stop)
    ax_energy.set_ylim(0, e_max)
    ax_energy.set_xlabel("Time $t$")
    ax_energy.set_ylabel("Energy $E(t)$")
    ax_energy.set_title("Total Energy vs. Time")
    ax_energy.grid(True, alpha=0.3)

    # Create animated artists for Exact + each numerical method
    colors = ["black"] + [f"C{i}" for i in range(len(results))]
    all_series = [("Exact", t_grid, x_exact, v_exact, e_exact)] + results

    springs, masses = [], []
    pos_lines, pos_dots = [], []
    phase_lines, phase_dots = [], []
    energy_lines = []

    for idx, ((name, _, _, _, _), color) in enumerate(zip(all_series, colors)):
        (spring,) = ax_part.plot([], [], color=color, linewidth=1.5, alpha=0.6)
        (mass,) = ax_part.plot([], [], "o", color=color, markersize=10)
        springs.append(spring)
        masses.append(mass)

        if idx == 0:
            # Exact already has a static dashed curve; just animate its moving dots
            (p_dot,) = ax_pos.plot([], [], "o", color=color, markersize=6)
            (ph_dot,) = ax_phase.plot([], [], "o", color=color, markersize=6)
            pos_lines.append(None)
            phase_lines.append(None)
            energy_lines.append(None)
            pos_dots.append(p_dot)
            phase_dots.append(ph_dot)
        else:
            (p_line,) = ax_pos.plot([], [], color=color, label=name)
            (p_dot,) = ax_pos.plot([], [], "o", color=color, markersize=6)
            (ph_line,) = ax_phase.plot([], [], color=color, label=name)
            (ph_dot,) = ax_phase.plot([], [], "o", color=color, markersize=6)
            (e_line,) = ax_energy.plot([], [], color=color, label=name)

            pos_lines.append(p_line)
            pos_dots.append(p_dot)
            phase_lines.append(ph_line)
            phase_dots.append(ph_dot)
            energy_lines.append(e_line)

    ax_pos.legend(loc="upper right", fontsize="small")
    time_text = fig.suptitle(f"t = {t_start:.2f}", fontsize=13)

    def update(frame: int):
        time_text.set_text(f"t = {t_grid[frame]:.2f}")
        for idx, (_, t_arr, x_arr, v_arr, e_arr) in enumerate(all_series):
            x_now, v_now = x_arr[frame], v_arr[frame]

            # Update 1D spring and mass
            springs[idx].set_data([0.0, x_now], [idx, idx])
            masses[idx].set_data([x_now], [idx])

            # Update moving dots
            pos_dots[idx].set_data([t_arr[frame]], [x_now])
            phase_dots[idx].set_data([x_now], [v_now])

            # Update growing traces for numerical methods
            if pos_lines[idx] is not None:
                pos_lines[idx].set_data(t_arr[: frame + 1], x_arr[: frame + 1])
                phase_lines[idx].set_data(x_arr[: frame + 1], v_arr[: frame + 1])
                energy_lines[idx].set_data(t_arr[: frame + 1], e_arr[: frame + 1])

        return []

    anim = FuncAnimation(
        fig,
        update,
        frames=num_steps,
        interval=interval_ms,
        repeat=True,
    )
    plt.tight_layout()

    if save_path is not None:
        fps = max(1, round(1000 / interval_ms))
        ext = Path(save_path).suffix.lower()

        if ext == ".gif":
            writer = PillowWriter(fps=fps)
        elif ext == ".mp4":
            writer = FFMpegWriter(fps=fps, bitrate=1800)
        else:
            raise ValueError(f"Unsupported extension '{ext}'. Use '.gif' or '.mp4'.")

        anim.save(save_path, writer=writer, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return anim

def plot_convergence(
    methods: Callable | list[Callable],
    x0: float,
    v0: float,
    omega: float,
    t_start: float,
    t_stop: float,
    step_counts: list[int] | np.ndarray,
) -> None:
    """Plot global position error vs. step size on a log-log scale.

    Parameters
    ----------
    methods:
        A single solver function or a list of solver functions.
    x0:
        Initial position value x(t_start).
    v0:
        Initial velocity value v(t_start).
    omega:
        Angular frequency of the motion.
    t_start:
        Start of the integration interval.
    t_stop:
        End of the integration interval.
    step_counts:
        Sequence of ``num_steps`` values to test (e.g., ``[100, 200, 400, 800, 1600]``).
    """
    if callable(methods):
        methods = [methods]

    step_counts = np.asarray(step_counts, dtype=int)
    h_values = (t_stop - t_start) / step_counts

    fig, ax = plt.subplots(figsize=(8, 6))

    for method in methods:
        errors = []
        for n in step_counts:
            t, x, _ = method(x0, v0, omega, t_start, t_stop, int(n))
            x_exact, _, _ = exact_sho(t, x0, v0, omega, t_start)
            max_error = np.max(np.abs(x - x_exact))
            errors.append(max_error)

        errors = np.asarray(errors)
        # Estimate empirical order of accuracy from the log-log slope
        slope = np.polyfit(np.log(h_values), np.log(errors), 1)[0]
        ax.loglog(h_values, errors, "o-", label=f"{method.__name__} (slope ≈ {slope:.2f})")

    # Add reference slope lines for O(h), O(h^2), and O(h^4)
    h_ref = np.array([h_values.min(), h_values.max()])
    for order, anchor in [(1, 1e0), (2, 1e-2), (4, 1e-6)]:
        ref_line = anchor * (h_ref / h_ref[0]) ** order
        ax.loglog(h_ref, ref_line, "k--", alpha=0.35, linewidth=1)
        ax.text(h_ref[-1] * 1.05, ref_line[-1], f"$O(h^{order})$", va="center", fontsize=9, color="gray")

    ax.set_title("Global Error Convergence (Log-Log)")
    ax.set_xlabel("Step Size $h$")
    ax.set_ylabel("Max Position Error $\\max|x - x_{\\mathrm{exact}}|$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("output/sho_errorComparison.png")


def main() -> None:
    x0 = 1.0
    v0 = 0.0
    omega = 1.0
    t_start = 0.0
    t_stop = 20.0
    num_steps = 200

    methods = [
        solve_euler,
        solve_rk4,
        solve_euler_symplectic,
        solve_verlet,
    ]
    
    step_counts = [100, 200, 400, 800, 1600]
    plot_convergence(methods, x0, v0, omega, t_start, t_stop, step_counts)

    plot_integrators(methods, x0, v0, omega, t_start, t_stop, num_steps)

    animate_integrators(
    methods, x0, v0, omega, t_start, t_stop, num_steps,
    interval_ms=30,
    save_path="output/sho_comparison.gif",
    show=False,
)


if __name__ == "__main__":
    main()