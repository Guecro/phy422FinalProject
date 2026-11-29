from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipk

import SHO
import kepler
import pendulum

Path("output").mkdir(exist_ok=True)


def make_sho_individual():
    methods = [
        ("Explicit Euler", SHO.solve_euler),
        ("Symplectic Euler", SHO.solve_euler_symplectic),
        ("Velocity Verlet", SHO.solve_verlet),
        ("Classical RK4", SHO.solve_rk4),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    e0 = 0.5
    for ax, (name, fn), color in zip(axes.flat, methods, ["C0", "C2", "C3", "C1"]):
        t, x, v = fn(1.0, 0.0, 1.0, 0.0, 20.0, 200)
        de = (0.5 * v**2 + 0.5 * x**2) - e0
        ax.plot(t, de, color=color, linewidth=1.6)
        ax.axhline(0.0, color="k", linestyle="--", alpha=0.4)
        ax.set_title(f"{name}: Energy Error $\\Delta E(t)$")
        ax.set_xlabel("Time $t$")
        ax.set_ylabel("$E(t) - E_0$")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/sho_individual_energy.png", dpi=150)
    plt.close(fig)


def make_kepler_individual():
    a, e, mu = 1.0, 0.6, 1.0
    T = 2.0 * np.pi * np.sqrt(a**3 / mu)
    r0, v0 = kepler.kepler_ics(a, e, mu)
    x_ex, y_ex = kepler.exact_kepler_orbit(a, e)

    configs = [
        ("Explicit Euler (5 orbits)", kepler.solve_euler, 5 * T, 1000, "C0"),
        ("Symplectic Euler (200 orbits)", kepler.solve_euler_symplectic, 200 * T, 20000, "C2"),
        ("Velocity Verlet (200 orbits)", kepler.solve_verlet, 200 * T, 20000, "C3"),
        ("Classical RK4 (200 orbits)", kepler.solve_rk4, 200 * T, 20000, "C1"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
    for ax, (title, fn, t_stop, steps, color) in zip(axes.flat, configs):
        _, r, _ = fn(r0, v0, mu, 0.0, t_stop, steps)
        ax.plot(0, 0, "y*", markersize=12, markeredgecolor="k", zorder=10)
        ax.plot(x_ex, y_ex, "k--", linewidth=1.2, alpha=0.7, label="Exact")
        ax.plot(r[:, 0], r[:, 1], color=color, linewidth=0.8, alpha=0.75)
        ax.set_title(title)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/kepler_individual_orbits.png", dpi=150)
    plt.close(fig)


def make_pendulum_individual():
    omega0, q0, p0 = 1.0, 0.95 * np.pi, 0.0
    T = (4.0 / omega0) * ellipk(np.sin(0.5 * q0) ** 2)
    q_sep = np.linspace(-np.pi, np.pi, 300)
    p_sep = 2.0 * omega0 * np.cos(0.5 * q_sep)

    methods = [
        ("Explicit Euler", pendulum.solve_euler, "C0"),
        ("Symplectic Euler", pendulum.solve_euler_symplectic, "C2"),
        ("Velocity Verlet", pendulum.solve_verlet, "C3"),
        ("Classical RK4", pendulum.solve_rk4, "C1"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (name, fn, color) in zip(axes.flat, methods):
        t, q, p = fn(q0, p0, omega0, 0.0, 3.0 * T, 600)
        q_ex, p_ex, _ = pendulum.exact_pendulum(t, q0, omega0, 0.0)
        ax.plot(q_sep, p_sep, "r:", alpha=0.6)
        ax.plot(q_sep, -p_sep, "r:", alpha=0.6)
        ax.plot(q_ex, p_ex, "k--", linewidth=1.1, alpha=0.7, label="Exact")
        ax.plot(q, p, color=color, linewidth=1.4, label=name)
        ax.set_title(f"{name} Phase Space")
        ax.set_xlabel("$q$ [rad]")
        ax.set_ylabel("$p$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize="small")
    plt.tight_layout()
    plt.savefig("output/pendulum_individual_phase.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    make_sho_individual()
    make_kepler_individual()
    make_pendulum_individual()