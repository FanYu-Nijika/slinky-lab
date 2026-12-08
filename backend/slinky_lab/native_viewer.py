"""OpenGL display for live previews and recorded MuJoCo trajectories."""

from bisect import bisect_right
from contextlib import contextmanager
from copy import copy
import math
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import glfw
import h5py
import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

from .physics import Simulation
from .schemas import RunConfig


DISPLAY_PERIOD = 1 / 30
STEP_BATCH_SIZE = 16


@contextmanager
def _open_window(model, data, on_key):
    if not glfw.init():
        raise RuntimeError("Could not start GLFW; launch the viewer from the desktop session")
    try:
        window = mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False)
        try:
            yield window
        finally:
            window.close()
            # With MuJoCo 3.15, is_running() becomes false on the close
            # request. Wait for the render thread to destroy its GL context.
            while window._sim() is not None:
                sleep(0.005)
    finally:
        glfw.terminate()


def _style_model(model, cable_ids, vertices):
    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    span = float(np.max(np.ptp(vertices, axis=0)))
    model.stat.center[:] = center
    model.stat.extent = max(0.3, span)
    palette = np.array([(0.12, 0.88, 0.86), (0.91, 0.87, 0.24), (1, 0.50, 0.20), (0.98, 0.22, 0.50)])
    palette_stops = np.linspace(0.0, 1.0, len(palette))
    material_order = np.linspace(0.0, 1.0, len(cable_ids))
    for channel in range(3):
        model.geom_rgba[cable_ids, channel] = np.interp(material_order, palette_stops, palette[:, channel])
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.75, 0.75, 0.75)
    return center, span


def _setup_camera(window, model, center, span, track=False):
    with window.lock():
        window.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        window.cam.lookat[:] = center
        window.cam.distance = max(0.32, (3.3 if track else 2.45) * span)
        window.cam.azimuth = 90
        window.cam.elevation = -25
        if track:
            window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            window.cam.trackbodyid = model.body("B_first").id


def _sync_frame(window, timestamp, status):
    window.set_texts((None, None, status, f"{timestamp:.3f} s"))
    window.sync()


def _show_pose(window, model, data, timestamp, qpos, status):
    with window.lock():
        data.time = timestamp
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_camlight(model, data)
    _sync_frame(window, timestamp, status)


def _replay(window, sample_times, show_frame, requested, autoplay=False):
    last_frame = len(sample_times) - 1
    show_frame(last_frame, "Finished | R: replay")
    if autoplay:
        requested.set()
    replay_wall = None
    while window.is_running():
        if requested.is_set():
            requested.clear()
            replay_wall = monotonic()
        if replay_wall is not None:
            timestamp = sample_times[0] + (monotonic() - replay_wall)
            frame = bisect_right(sample_times, timestamp) - 1
            finished = frame == len(sample_times) - 1
            if frame != last_frame:
                show_frame(frame, "Finished | R: replay" if finished else "Replay | R: restart")
                last_frame = frame
            if finished:
                replay_wall = None
        sleep(0.005)


def replay_run(run_dir: Path) -> None:
    """Play saved world-space geometry without re-integrating the model."""
    model = mujoco.MjModel.from_xml_path(str(run_dir / "model.xml"))
    with h5py.File(run_dir / "trajectory.h5", "r", libver="latest", swmr=True) as trajectory:
        names = ("time", "positions", "quaternions")
        available = min(len(trajectory[name]) for name in names)
        count = min(available, int(trajectory.attrs.get("committed_frames", available)))
        if count < 1:
            raise ValueError("The run has no recorded frames")
        times, positions, quaternions = (trajectory[name][:count] for name in names)
    if times.ndim != 1 or positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError("The trajectory must contain timestamps and XYZ positions")
    segment_count = positions.shape[1]
    if quaternions.shape != (count, segment_count, 4):
        raise ValueError("The trajectory must have one wxyz quaternion per segment and frame")
    cable_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"G{i}") for i in range(segment_count)])
    if segment_count == 0 or np.any(cable_ids < 0) or segment_count != np.count_nonzero(model.geom_bodyid):
        raise ValueError("The trajectory does not match the cable in model.xml")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("The trajectory must have finite, increasing timestamps")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(quaternions)):
        raise ValueError("The trajectory must have finite geometry")
    center, span = _style_model(model, cable_ids, positions.reshape(-1, 3))
    data = mujoco.MjData(model)
    requested = Event()

    def on_key(key: int) -> None:
        if key == glfw.KEY_R:
            requested.set()

    with _open_window(model, data, on_key) as window:
        _setup_camera(window, model, center, span)
        with window.lock():
            # Endpoint sites would still be at the model's initial pose.
            window.opt.sitegroup[:] = 0

        def show_frame(index, status):
            with window.lock():
                data.time = times[index]
                data.geom_xpos[cable_ids] = positions[index]
                rotation = Rotation.from_quat(quaternions[index], scalar_first=True)
                data.geom_xmat[cable_ids] = rotation.as_matrix().reshape(-1, 9)
            _sync_frame(window, times[index], status)

        print(f"Playing {count} recorded frames. Press R to replay.", flush=True)
        _replay(window, times, show_frame, requested, autoplay=True)


def view(config: RunConfig) -> None:
    started = monotonic()
    simulation = Simulation(config)
    deadline = started + config.numerics.max_wall_seconds
    # The GUI writes options and perturbations during sync. Give it its own
    # model and data so display work cannot alter the integration trajectory.
    model = copy(simulation.model)
    cable_ids = np.flatnonzero(model.geom_bodyid)
    center, span = _style_model(model, cable_ids, simulation.data.geom_xpos[cable_ids])
    data = mujoco.MjData(model)
    data.qpos[:] = simulation.data.qpos
    replay_requested = Event()

    def on_key(key: int) -> None:
        if key == glfw.KEY_R:
            replay_requested.set()

    with _open_window(model, data, on_key) as window:
        _setup_camera(window, model, center, span, track=True)

        _show_pose(window, model, data, 0.0, simulation.data.qpos, "Preparing")
        print(f"Preparing {config.name}; close the window to cancel.", flush=True)
        simulation.prepare(should_cancel=lambda: not window.is_running() or monotonic() >= deadline)
        if not window.is_running():
            return
        if monotonic() >= deadline:
            raise TimeoutError("Preview exceeded max_wall_seconds during preparation")

        release_wall = monotonic()
        print(f"Ready after {release_wall - started:.2f} s. Computing preview.", flush=True)
        sample_times = [0.0]
        poses = [simulation.data.qpos.copy()]
        _show_pose(window, model, data, 0.0, poses[0], "Simulating")
        next_sample = DISPLAY_PERIOD
        next_draw = release_wall + DISPLAY_PERIOD
        while window.is_running() and simulation.time < simulation.duration:
            now = monotonic()
            if now >= deadline:
                raise TimeoutError("Preview exceeded max_wall_seconds during integration")
            if now >= next_draw:
                _show_pose(window, model, data, simulation.time, simulation.data.qpos, "Simulating")
                next_draw = now + DISPLAY_PERIOD

            if simulation.time > now - release_wall:
                sleep(min(0.005, simulation.time - (now - release_wall)))
                continue

            steps_to_sample = math.ceil((next_sample - simulation.time) / simulation.dt)
            simulation.advance_preview(max(1, min(STEP_BATCH_SIZE, steps_to_sample)))
            if simulation.time >= next_sample or simulation.time >= simulation.duration:
                sample_times.append(simulation.time)
                poses.append(simulation.data.qpos.copy())
                next_sample += DISPLAY_PERIOD

        if not window.is_running():
            return
        elapsed = monotonic() - release_wall
        print(f"Simulated {simulation.time:.3f} s in {elapsed:.2f} s. Press R to replay or close the window.", flush=True)
        def show_frame(index, status):
            _show_pose(window, model, data, sample_times[index], poses[index], status)

        _replay(window, sample_times, show_frame, replay_requested)
