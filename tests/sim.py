"""Physical simulator used by the tests: eye + screen geometry -> gaze angles in several model conventions.

Camera frame: x right, y down, z toward the user. The camera sits at the top centre of the screen; a screen
point (X, Y) cm from the top-left corner is at camera coordinates (X - W/2, Y, 0). Angles follow the ptgaze
convention  vec = (-cos(p) sin(y), -sin(p), -cos(p) cos(y)).  Other conventions are derived from it.
"""
import numpy as np

W, H = 34.5, 19.4
GRID = [0.08, 0.5, 0.92]


def gaze_angles(target_cm, head_cm):
    """(pitch, yaw) in radians for eyes at head_cm looking at target_cm (arrays (N,2), (N,3))."""
    d = np.column_stack([target_cm[:, 0] - W / 2 - head_cm[:, 0], target_cm[:, 1] - head_cm[:, 1], -head_cm[:, 2]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return -np.arcsin(d[:, 1]), np.arctan2(-d[:, 0], -d[:, 2])


def convention(pitch, yaw, kind="ptgaze"):
    if kind == "ptgaze":
        return np.column_stack([pitch, yaw])
    if kind == "l2cs_like":                       # swapped names, other signs, degrees
        return np.degrees(np.column_stack([-yaw, -pitch]))
    raise ValueError(kind)


def make_head(n, rng, spread=0.0, base=(0.0, -4.0, 60.0)):
    """Head positions: base + gaussian movement of `spread` cm (z moves less)."""
    h = np.tile(np.array(base, float), (n, 1))
    return h + rng.normal(0, 1, (n, 3)) * np.array([spread, spread * 0.7, spread * 1.2])


def frames(target, head, rng, noise_deg=0.6, scale_err=0.85, kind="ptgaze", ctx_noise_cm=0.4, k_frames=8):
    """Per-frame features/ctx for a list of targets (each repeated k_frames times)."""
    t = np.repeat(target, k_frames, axis=0)
    h = np.repeat(head, k_frames, axis=0)
    pitch, yaw = gaze_angles(t, h)
    n = np.radians(noise_deg)
    pitch, yaw = pitch + rng.normal(0, n, len(t)), yaw + rng.normal(0, n, len(t))
    F = convention(pitch, yaw, kind)
    meas = h * scale_err + rng.normal(0, ctx_noise_cm, h.shape)          # head position as measured by the pipeline
    ctx = np.column_stack([np.zeros((len(t), 3)), meas, np.full(len(t), 0.6)])
    return F, ctx, t


def grid_targets(ids):
    return np.array([[GRID[g % 3] * W, GRID[g // 3] * H] for g in ids])


def random_targets(n, rng):
    return np.column_stack([rng.uniform(0.06, 0.94, n) * W, rng.uniform(0.08, 0.92, n) * H])
