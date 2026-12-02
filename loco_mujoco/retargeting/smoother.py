from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from loco_mujoco.retargeting.soma import _nearest_contact


def smoothing_kernel(fps: float, cutoff: float, order: int = 3) -> np.ndarray:
    """Weights of the smoother that trades the squared change of a signal against a squared derivative.

    This is the Whittaker smoother, argmin |y - x|^2 + stiffness * |D^order y|^2, away from the
    ends of a signal. It has no phase shift, passes slow motions unchanged, and for order 3 its
    result has the smallest jerk of all signals as close to the input.

    Args:
        fps: Frame rate of the signal.
        cutoff: Frequency in Hz at which the amplitude is halved, below half the frame rate.
        order: Derivative that is penalized.

    Returns:
        The symmetric weights, summing to 1, shape (2 K + 1,).

    Raises:
        ValueError: If the cutoff is not between zero and half the frame rate.

    """
    if not 0.0 < cutoff < 0.5 * fps:
        raise ValueError(f"Expected a cutoff between 0 and {0.5 * fps} Hz, got {cutoff}.")
    half = int(np.ceil(6.0 * fps / cutoff))  # by here the weights are below 1e-8 of the largest
    grid = 16 * half
    stiffness = (2.0 * np.sin(np.pi * cutoff / fps)) ** (-2 * order)
    gain = 1.0 / (1.0 + stiffness * (2.0 * np.sin(np.pi * np.arange(grid // 2 + 1) / grid)) ** (2 * order))
    weights = np.fft.irfft(gain, grid)
    kernel = np.concatenate([weights[half:0:-1], weights[:half + 1]])
    return kernel / kernel.sum()


def smooth(values: jax.Array, kernel: np.ndarray, length: Optional[jax.Array] = None) -> jax.Array:
    """Smooth a signal along time with the given weights.

    Beyond its ends the signal is continued by its point reflection about the end, which keeps
    both ends and any constant velocity as they are.

    Args:
        values: The signal, shape (T, D).
        kernel: Weights from smoothing_kernel.
        length: Number of frames of the signal, if it is padded to T frames.

    Returns:
        The smoothed signal, shape (T, D). Padded frames repeat the last frame.

    """
    frames = values.shape[0]
    half = (len(kernel) - 1) // 2
    last = frames - 1 if length is None else length - 1
    index = jnp.arange(-half, frames + half)
    end = jnp.clip(index, 0, last)
    mirrored = jnp.clip(2 * end - index, 0, last)
    extended = 2.0 * values[end] - values[mirrored]
    weights = jnp.asarray(kernel, values.dtype)
    smoothed = jax.vmap(lambda column: jnp.convolve(column, weights, mode="valid"), 1, 1)(extended)
    return smoothed[jnp.minimum(jnp.arange(frames), last)]


def _envelope(depth: jax.Array, width: int) -> jax.Array:
    """Smooth curve over time that is nowhere below the given depths, building up over width frames."""
    frames = depth.shape[0]
    # the deepest value within the window, averaged over the window: never less than the frame itself
    padded = jnp.pad(depth, 2 * width, mode="edge")
    deepest = jnp.stack([padded[i:i + frames + 2 * width] for i in range(2 * width + 1)]).max(axis=0)
    window = np.hanning(2 * width + 3)[1:-1]
    return jnp.convolve(deepest, jnp.asarray(window / window.sum(), depth.dtype), mode="valid")


def make_smoother(
    forward_kinematics: Callable,
    joint_lower: np.ndarray,
    joint_upper: np.ndarray,
    fps: float,
    cutoff: float = 5.0,
    contact_groups: Sequence[Sequence[int]] = (),
    blend: int = 8,
    lift_frames: int = 2,
    damping: float = 1e-3,
) -> Callable[..., jax.Array]:
    """Create a function smoothing a batch of clips from the solver.

    The solver follows its targets frame by frame, so it passes on their noise and adds its own
    where contacts switch. Smoothing its result removes both, at less tracking error than
    smoothing the targets. Smoothing joint angles moves the feet by a few millimeters, so
    afterwards each body in contact is put back onto the floor and to where the solver had it
    during the contact, with a correction that fades out around the contact like the one of
    hold_contacts, and every other body that is below the floor is lifted out of it. The joints
    and the root share this correction, and it is smoothed as well. The root is then lifted for
    whatever is left below the floor.

    Args:
        forward_kinematics: Function from compile_forward_kinematics, with the contact points.
            Points in no contact group are only kept above the floor.
        joint_lower: Lower limits of all joints below the root, shape (nv - 6,).
        joint_upper: Upper limits of all joints below the root, shape (nv - 6,).
        fps: Frame rate of the clips.
        cutoff: Frequency in Hz at which the smoother halves the amplitude of a motion.
        contact_groups: Indices of the contact points of each body that can touch the floor.
            Without any, the clips are only smoothed.
        blend: Frames before and after each contact over which its height correction fades.
        lift_frames: Frames before and after a frame with a point below the floor over which a
            lift builds up, so that it does not jolt the robot.
        damping: Damping of the update of root and joints that moves the bodies.

    Returns:
        A jitted function mapping configurations (B, T, nq) and, optionally, the contact state of
        each group (B, T, G), as detected or as given to the solver, and the number of frames of
        each clip (B,) to the smoothed configurations (B, T, nq), in which no contact point is
        below the floor.

    """
    kernel = smoothing_kernel(fps, cutoff)
    fine = smoothing_kernel(fps, min(2.0 * cutoff, 0.45 * fps))
    lower, upper = jnp.asarray(joint_lower), jnp.asarray(joint_upper)
    # how readily the root and each joint move a body: the root less than a joint, so that it
    # stays smooth, and a joint with a small range, such as a slide of a few millimeters, less still
    reach = jnp.concatenate([jnp.full(6, 0.1, lower.dtype), jnp.minimum(upper - lower, 1.0)])
    groups = [(g, np.asarray(group, int)) for g, group in enumerate(contact_groups) if len(group)]

    def filter_clip(qpos, length):
        # q and -q are the same rotation, keep the sign that changes least from frame to frame
        same = jnp.sum(qpos[1:, 3:7] * qpos[:-1, 3:7], axis=1) >= 0.0
        sign = jnp.concatenate([jnp.ones(1, qpos.dtype), jnp.cumprod(jnp.where(same, 1.0, -1.0))])
        qpos = smooth(qpos.at[:, 3:7].multiply(sign[:, None]), kernel, length)
        quat = qpos[:, 3:7] / jnp.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        # the smoother overshoots slightly where a joint leaves its limit
        return jnp.concatenate([qpos[:, :3], quat, jnp.clip(qpos[:, 7:], lower, upper)], axis=1)

    def body_moves(qpos, move):
        # all points of a body are asked to move by the same amount, which keeps its tilt
        points = forward_kinematics(qpos)[2]
        jac = jax.jacfwd(lambda joints: forward_kinematics(qpos.at[7:].set(joints))[2])(qpos[7:]) * reach[6:]
        # the root moves and turns as well: a straight leg cannot move its foot up or down
        turn = jax.vmap(lambda arm: jnp.cross(jnp.eye(3, dtype=qpos.dtype), arm).T)(points - qpos[:3])
        root = jnp.concatenate([jnp.broadcast_to(jnp.eye(3, dtype=qpos.dtype), turn.shape), turn], axis=2)
        jac = jnp.concatenate([root * reach[:6], jac], axis=2)
        wanted = jnp.zeros(jac.shape[:2], qpos.dtype)
        active = jnp.zeros(jac.shape[0], qpos.dtype)
        for g, group in groups:
            wanted = wanted.at[group].set(move[g])
            active = active.at[group].set(jnp.any(move[g] != 0.0).astype(qpos.dtype))
        jac = (jac * active[:, None, None]).reshape(-1, jac.shape[-1])
        hessian = jac.T @ jac + damping * jnp.eye(jac.shape[-1], dtype=qpos.dtype)
        return reach * jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(hessian), jac.T @ wanted.ravel())

    def settle_clip(qpos, contact, length, solved):
        now = jax.vmap(forward_kinematics)(qpos)[2]
        solved = jax.vmap(forward_kinematics)(solved)[2]
        frames = qpos.shape[0]
        move = jnp.zeros(contact.shape + (3,), qpos.dtype)
        for g, points in groups:
            lowest = now[:, points, 2].min(axis=1)
            touching = contact[:, g]
            nearest, fade = _nearest_contact(touching, blend)
            # a contact that the solver left well above the floor is out of reach and stays where it is
            near = jnp.clip(2.0 - lowest[nearest] / 0.03, 0.0, 1.0)
            onto_floor = -fade * near * lowest[nearest]
            # outside of contacts a body below the floor is only lifted out of it
            out_of_floor = _envelope(jax.nn.relu(-(lowest + onto_floor)), lift_frames)
            move = move.at[:, g, 2].set(onto_floor + out_of_floor)
            # and back to where the solver had it during the contact, on average, so that it does not slide
            starts = touching & ~jnp.concatenate([jnp.zeros(1, bool), touching[:-1]])
            segment = jnp.cumsum(starts)
            weight = touching.astype(qpos.dtype)[:, None]
            total = jax.ops.segment_sum(weight * solved[:, points, :2].mean(axis=1), segment, frames + 1)
            count = jax.ops.segment_sum(weight, segment, frames + 1)
            offset = weight * ((total / jnp.maximum(count, 1.0))[segment] - now[:, points, :2].mean(axis=1))
            move = move.at[:, g, :2].set((fade * near)[:, None] * offset[nearest])
        # a few frames at a time: the Jacobians of a whole clip at once take a lot of memory
        change = jax.lax.map(lambda frame: body_moves(*frame), (qpos, move), batch_size=32)
        # smoothed, so that the correction brings no jerk back: the root like the clip, the joints less
        change = jnp.concatenate([smooth(change[:, :6], kernel, length), smooth(change[:, 6:], fine, length)], axis=1)
        half, real, imag = 0.5 * change[:, 3:6], qpos[:, 3:4], qpos[:, 4:7]
        quat = jnp.concatenate([real - jnp.sum(half * imag, axis=1, keepdims=True),
                                imag + real * half + jnp.cross(half, imag)], axis=1)
        quat = quat / jnp.linalg.norm(quat, axis=1, keepdims=True)
        joints = jnp.clip(qpos[:, 7:] + change[:, 6:], lower, upper)
        return jnp.concatenate([qpos[:, :3] + change[:, :3], quat, joints], axis=1)

    def lift_clip(qpos):
        depth = jax.nn.relu(-jax.vmap(forward_kinematics)(qpos)[2][..., 2].min(axis=1))
        return qpos.at[:, 2].add(_envelope(depth, lift_frames))

    def clip(qpos, contact, length):
        solved = qpos
        qpos = filter_clip(qpos, length)
        return lift_clip(settle_clip(qpos, contact, length, solved)) if groups else qpos

    smooth_batch = jax.jit(jax.vmap(clip))

    def smooth_clips(qpos, contact=None, lengths=None):
        if contact is None:
            contact = jnp.zeros(qpos.shape[:2] + (len(contact_groups),), bool)
        if lengths is None:
            lengths = jnp.full(qpos.shape[0], qpos.shape[1])
        # the weights of soften_contacts are 1 exactly where detect_contacts found a contact
        return smooth_batch(qpos, jnp.asarray(contact) >= 1, jnp.asarray(lengths))

    return smooth_clips
