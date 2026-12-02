from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.special import ellipk

try:
    import SHO
except ImportError:
    import SHO_2 as SHO

try:
    import kepler
except ImportError:
    import kepler_2 as kepler

try:
    import pendulum
except ImportError:
    import pendulum_2 as pendulum


def _prepare_frame_dir(frame_dir: Path) -> None:
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("frame_*.png"):
        old.unlink()


def _two_stage_indices(
    num_steps: int,
    early_end_step: int,
    n_frames: int = 50,
    early_frames: int = 18,
) -> tuple[np.ndarray, int]:
    """Sample slowly through [0, early_end_step], then accelerate smoothly to the end."""
    early_end_step = min(early_end_step, num_steps - 2)
    stage1 = np.linspace(0, early_end_step, early_frames, dtype=int)
    u = np.linspace(0.0, 1.0, n_frames - early_frames + 1)[1:]
    stage2 = early_end_step + np.round((num_steps - 1 - early_end_step) * (u**1.8)).astype(int)
    indices = np.concatenate([stage1, stage2])
    indices[-1] = num_steps - 1
    return indices, early_frames


def _save_gif_from_frames(
    frame_paths: list[Path],
    gif_path: Path,
    duration_ms: int = 200,
    end_pause_ms: int = 1800,
) -> None:
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.open(p).convert("RGB") for p in frame_paths]
    durations = [duration_ms] * (len(imgs) - 1) + [end_pause_ms]
    imgs[0].save(
        gif_path,
        save_all=True,
        append_images=imgs[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    for img in imgs:
        img.close()


def _fmt_err(val: float) -> str:
    if abs(val) == 0.0:
        return "+0.00e+00"
    if abs(val) >= 1e3 or abs(val) < 1e-3:
        return f"{val:+.2e}"
    return f"{val:+.4f}"


def animate_sho_individual(n_frames: int = 50, dpi: int = 130) -> None:
    """2x2 SHO phase-space animation: slow early transient, then fast-forward to t = 750."""
    x0, v0, omega = 1.0, 0.0, 1.0
    t_start, t_stop, num_steps = 0.0, 750.0, 1500  # h = 0.5
    e0 = 0.5 * v0**2 + 0.5 * (omega**2) * x0**2

    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    x_ex, v_ex = np.cos(theta), -omega * np.sin(theta)

    methods = [
        ("Explicit Euler", SHO.solve_euler, "C0"),
        ("Symplectic Euler", SHO.solve_euler_symplectic, "C2"),
        ("Velocity Verlet", SHO.solve_verlet, "C3"),
        ("Classical RK4", SHO.solve_rk4, "C1"),
    ]

    results = []
    for name, fn, color in methods:
        t, x, v = fn(x0, v0, omega, t_start, t_stop, num_steps)
        rel_de = ((0.5 * v**2 + 0.5 * (omega**2) * x**2) - e0) / e0
        results.append((name, color, t, x, v, rel_de))

    frame_dir = Path("output/frames/sho")
    _prepare_frame_dir(frame_dir)
    # First 18 frames advance 1 step per frame (t = 0 to 8.5) so Euler's spiral is clear
    sample_idx, early_frames = _two_stage_indices(
        num_steps, early_end_step=17, n_frames=n_frames, early_frames=18
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    lines, dots, badges = [], [], []

    for ax, (name, color, *_) in zip(axes.flat, results):
        ax.plot(x_ex, v_ex, "k--", linewidth=1.2, alpha=0.65, label="Exact")
        (line,) = ax.plot([], [], color=color, linewidth=1.0, alpha=0.75, label=name)
        (dot,) = ax.plot([], [], "o", color=color, markersize=6, zorder=5)
        badge = ax.text(
            0.03, 0.96, "", transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="0.75"),
        )
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.set_aspect("equal")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$v$")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize="small")
        lines.append(line)
        dots.append(dot)
        badges.append(badge)

    suptitle = fig.suptitle("", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    saved = []
    for k, idx in enumerate(sample_idx):
        t_now = results[0][2][idx]
        phase = "Early transient" if k < early_frames else "Long-term drift (fast-forward)"
        suptitle.set_text(f"SHO Phase Space ($h = 0.5$)  |  $t = {t_now:6.1f}$  [{phase}]")
        for i, (_, _, _, x, v, rel_de) in enumerate(results):
            lines[i].set_data(x[: idx + 1], v[: idx + 1])
            dots[i].set_data([x[idx]], [v[idx]])
            badges[i].set_text(f"ΔE/E₀ = {_fmt_err(rel_de[idx])}")
        out_file = frame_dir / f"frame_{k:03d}.png"
        fig.savefig(out_file, dpi=dpi)
        saved.append(out_file)

    plt.close(fig)
    _save_gif_from_frames(saved, Path("output/sho_trajectories.gif"), duration_ms=200)
    print(f"SHO: saved {len(saved)} frames to {frame_dir} and output/sho_trajectories.gif")


def animate_kepler_individual(n_frames: int = 50, dpi: int = 130) -> None:
    """2x2 Kepler animation: first 2 orbits in slow-mo, then fast-forward to 200 orbits."""
    a, e, mu = 1.0, 0.6, 1.0
    period = 2.0 * np.pi * np.sqrt(a**3 / mu)
    n_orbits = 200
    steps_per_orbit = 100
    t_start, t_stop, num_steps = 0.0, n_orbits * period, n_orbits * steps_per_orbit

    r0, v0 = kepler.kepler_ics(a, e, mu)
    x_ex, y_ex = kepler.exact_kepler_orbit(a, e)
    e0 = -mu / (2.0 * a)
    lz0 = r0[0] * v0[1] - r0[1] * v0[0]

    methods = [
        ("Explicit Euler", kepler.solve_euler, "C0"),
        ("Symplectic Euler", kepler.solve_euler_symplectic, "C2"),
        ("Velocity Verlet", kepler.solve_verlet, "C3"),
        ("Classical RK4", kepler.solve_rk4, "C1"),
    ]

    results = []
    for name, fn, color in methods:
        t, r, v = fn(r0, v0, mu, t_start, t_stop, num_steps)
        energy, lz, _ = kepler.compute_invariants(r, v, mu)
        rel_de = (energy - e0) / abs(e0)
        dlz = lz - lz0
        results.append((name, color, t / period, r, rel_de, dlz))

    frame_dir = Path("output/frames/kepler")
    _prepare_frame_dir(frame_dir)
    # First 18 frames cover the first 2 orbits so Explicit Euler's escape is clearly visible
    sample_idx, early_frames = _two_stage_indices(
        num_steps, early_end_step=2 * steps_per_orbit, n_frames=n_frames, early_frames=18
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0))
    lines, dots, badges = [], [], []

    for ax, (name, color, *_) in zip(axes.flat, results):
        ax.plot(0, 0, "y*", markersize=12, markeredgecolor="k", zorder=10)
        ax.plot(x_ex, y_ex, "k--", linewidth=1.2, alpha=0.7, label="Exact")
        (line,) = ax.plot([], [], color=color, linewidth=0.75, alpha=0.7, label=name)
        (dot,) = ax.plot([], [], "o", color=color, markersize=6, zorder=8)
        badge = ax.text(
            0.03, 0.96, "", transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="0.75"),
        )
        ax.set_xlim(-2.1, 1.3)
        ax.set_ylim(-1.7, 1.7)
        ax.set_aspect("equal")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize="small")
        lines.append(line)
        dots.append(dot)
        badges.append(badge)

    suptitle = fig.suptitle("", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    saved = []
    for k, idx in enumerate(sample_idx):
        orb_now = results[0][2][idx]
        phase = "Early orbits" if k < early_frames else "Long-term drift (fast-forward)"
        suptitle.set_text(
            f"Planar Kepler Problem ($e = 0.6$)  |  Orbit {orb_now:5.1f} / {n_orbits}  [{phase}]"
        )
        for i, (_, _, _, r, rel_de, dlz) in enumerate(results):
            lines[i].set_data(r[: idx + 1, 0], r[: idx + 1, 1])
            dots[i].set_data([r[idx, 0]], [r[idx, 1]])
            badges[i].set_text(f"ΔE/|E₀| = {_fmt_err(rel_de[idx])}\nΔLz     = {_fmt_err(dlz[idx])}")
        out_file = frame_dir / f"frame_{k:03d}.png"
        fig.savefig(out_file, dpi=dpi)
        saved.append(out_file)

    plt.close(fig)
    _save_gif_from_frames(saved, Path("output/kepler_orbits.gif"), duration_ms=200)
    print(f"Kepler: saved {len(saved)} frames to {frame_dir} and output/kepler_orbits.gif")


def animate_pendulum_individual(n_frames: int = 50, dpi: int = 130) -> None:
    """2x2 near-separatrix pendulum: first 2 periods in slow-mo, then fast-forward to 40."""
    omega0, q0, p0 = 1.0, 0.95 * np.pi, 0.0
    period = (4.0 / omega0) * ellipk(np.sin(0.5 * q0) ** 2)
    n_periods = 40
    t_start, t_stop, num_steps = 0.0, n_periods * period, 2500  # h ≈ 0.25
    e0 = -(omega0**2) * np.cos(q0)

    t_ex = np.linspace(0.0, period, 600)
    q_ex, p_ex, _ = pendulum.exact_pendulum(t_ex, q0, omega0, 0.0)

    q_sep = np.linspace(-np.pi, np.pi, 300)
    p_sep = 2.0 * omega0 * np.cos(0.5 * q_sep)

    methods = [
        ("Explicit Euler", pendulum.solve_euler, "C0"),
        ("Symplectic Euler", pendulum.solve_euler_symplectic, "C2"),
        ("Velocity Verlet", pendulum.solve_verlet, "C3"),
        ("Classical RK4", pendulum.solve_rk4, "C1"),
    ]

    results = []
    for name, fn, color in methods:
        t, q, p = fn(q0, p0, omega0, t_start, t_stop, num_steps)
        de = pendulum.pendulum_energy(q, p, omega0) - e0
        results.append((name, color, t / period, q, p, de))

    frame_dir = Path("output/frames/pendulum")
    _prepare_frame_dir(frame_dir)
    # First 18 frames cover the first ~2 periods so Euler crossing the separatrix is clear
    sample_idx, early_frames = _two_stage_indices(
        num_steps, early_end_step=125, n_frames=n_frames, early_frames=18
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2))
    lines, dots, badges = [], [], []

    for ax, (name, color, *_) in zip(axes.flat, results):
        ax.plot(q_sep, p_sep, "r:", linewidth=1.1, alpha=0.65, label="Separatrix")
        ax.plot(q_sep, -p_sep, "r:", linewidth=1.1, alpha=0.65)
        ax.plot(q_ex, p_ex, "k--", linewidth=1.2, alpha=0.7, label="Exact")
        (line,) = ax.plot([], [], color=color, linewidth=1.0, alpha=0.75, label=name)
        (dot,) = ax.plot([], [], "o", color=color, markersize=6, zorder=6)
        badge = ax.text(
            0.03, 0.96, "", transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="0.75"),
        )
        ax.set_xlim(-1.45 * np.pi, 1.45 * np.pi)
        ax.set_ylim(-2.6, 2.6)
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("$q$ [rad]")
        ax.set_ylabel("$p$")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize="x-small")
        lines.append(line)
        dots.append(dot)
        badges.append(badge)

    suptitle = fig.suptitle("", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    saved = []
    for k, idx in enumerate(sample_idx):
        per_now = results[0][2][idx]
        phase = "Early periods" if k < early_frames else "Long-term drift (fast-forward)"
        suptitle.set_text(
            f"Nonlinear Pendulum ($q_0 = 0.95\\pi$, $h \\approx 0.25$)  |  Period {per_now:4.1f} / {n_periods}  [{phase}]"
        )
        for i, (_, _, _, q, p, de) in enumerate(results):
            lines[i].set_data(q[: idx + 1], p[: idx + 1])
            dots[i].set_data([q[idx]], [p[idx]])
            badges[i].set_text(f"ΔE = {_fmt_err(de[idx])}")
        out_file = frame_dir / f"frame_{k:03d}.png"
        fig.savefig(out_file, dpi=dpi)
        saved.append(out_file)

    plt.close(fig)
    _save_gif_from_frames(saved, Path("output/pendulum_motion.gif"), duration_ms=200)
    print(f"Pendulum: saved {len(saved)} frames to {frame_dir} and output/pendulum_motion.gif")


if __name__ == "__main__":
    animate_sho_individual(n_frames=200)
    animate_kepler_individual(n_frames=200)
    animate_pendulum_individual(n_frames=200)