import numpy as np
from collections.abc import Callable
import matplotlib.pyplot as plt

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
    plt.show()