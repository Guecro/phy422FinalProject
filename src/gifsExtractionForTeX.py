from pathlib import Path
from PIL import Image


def extract_gif_frames(gif_path: str, out_dir: str, max_frames: int = 50) -> int:
    """Unpack a GIF into zero-padded PNG frames for LaTeX's animate package."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with Image.open(gif_path) as im:
        total = im.n_frames
        stride = max(1, total // max_frames)
        indices = list(range(0, total, stride))

        for new_idx, frame_idx in enumerate(indices):
            im.seek(frame_idx)
            im.convert("RGB").save(out_path / f"frame_{new_idx:03d}.png", optimize=True)

    last_idx = len(indices) - 1
    print(f"{gif_path} -> {out_dir}/frame_000.png to frame_{last_idx:03d}.png ({len(indices)} frames)")
    return last_idx


if __name__ == "__main__":
    extract_gif_frames("output/sho_trajectories.gif", "output/frames/sho", max_frames=50)
    extract_gif_frames("output/kepler_orbits.gif", "output/frames/kepler", max_frames=50)
    extract_gif_frames("output/pendulum_motion.gif", "output/frames/pendulum", max_frames=50)