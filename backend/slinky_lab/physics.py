Warning: truncated output (original token count: 18956)
Total output lines: 1367

"""MuJoCo 3.15.0 cable model and small-step simulation adapter.

The model deliberately uses MuJoCo's first-party elasticity.cable plugin.  The
plugin receives a curved, box-section composite cable so that the rest shape,
anisotropic rectangular section, contacts, and inextensibility are all handled
by the same engine as the final application.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Callable

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover - the package is a project dependency
    mujoco = None  # type: ignore[assignment]

from . import MODEL_VERSION
from .energy import cable_elastic_energy
from .equilibrium import solve_static_equilibrium
from .gait import GaitRecorder
from .initial_conditions import hanging_guess
from .schemas import Contact, Frame, RunConfig


ProgressCallback = Callable[[float], None]
CancelCallback = Callable[[], bool]


def _xml_float(value: float) -> str:
    """Format a finite scalar compactly for MJCF."""

    if not math.isfinite(float(value)):
        raise ValueError("model parameters must be finite")
    return f"{float(value):.12g}"


def _vec3(values: tuple[float, float, float] | list[float] | np.ndarray) -> str:
    return " ".join(_xml_float(float(value)) for value in values)


def _rotation_y(angle_rad: float) -> np.ndarray:
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    return np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=float,
    )


def _rotation_y_quat(angle_rad: float) -> tuple[float, float, float, float]:
    half = angle_rad * 0.5
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to MuJoCo's wxyz quaternion."""

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [0.25 * scale, (matrix[2, 1] - matrix[1, 2]) / scale,
             (matrix[0, 2] - matrix[2, 0]) / scale,
             (matrix[1, 0] - matrix[0, 1]) / scale],
            dtype=float,
        )
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
            quaternion = np.array(
                [(matrix[2, 1] - matrix[1, 2]) / scale, 0.25 * scale,
                 (matrix[0, 1] + matrix[1, 0]) / scale,
                 (matrix[0, 2] + matrix[2, 0]) / scale],
                dtype=float,
            )
        elif index == 1:
            scale = math.sqrt(max(0.0, 1.0 - matrix[0, 0] + matrix[1, 1] - matrix[2, 2])) * 2.0
            quaternion = np.array(
                [(matrix[0, 2] - matrix[2, 0]) / scale,
                 (matrix[0, 1] + matrix[1, 0]) / scale, 0.25 * scale,
                 (matrix[1, 2] + matrix[2, 1]) / scale],
                dtype=float,
            )
        else:
            scale = math.sqrt(max(0.0, 1.0 - matrix[0, 0] - matrix[1, 1] + matrix[2, 2])) * 2.0
            quaternion = np.array(
                [(matrix[1, 0] - matrix[0, 1]) / scale,
                 (matrix[0, 2] + matrix[2, 0]) / scale,
                 (matrix[1, 2] + matrix[2, 1]) / scale, 0.25 * scale],
                dtype=float,
            )
    norm = float(np.linalg.norm(quaternion))
    if norm == 0.0 or not math.isfinite(norm):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return quaternion / norm


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1e-8:
        return np.array([
            0.5 * (matrix[2, 1] - matrix[1, 2]),
            0.5 * (matrix[0, 2] - matrix[2, 0]),
            0.5 * (matrix[1, 0] - matrix[0, 1]),
        ], dtype=float)
    sine = math.sin(angle)
    if abs(sine) < 1e-8:
        return np.zeros(3, dtype=float)
    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ], dtype=float) / (2.0 * sine)
    return axis * angle


class Simulation:
    """One prepared MuJoCo experiment with a fixed SI-unit configuration."""

    def __init__(self, config: RunConfig):
        if mujoco is None:
            raise RuntimeError("MuJoCo 3.15.0 is required to create a Simulation")
        self.config = config
        self._resolved = config.numerics.resolved()
        self.dt = float(self._resolved["timestep"])
        self.duration = float(config.numerics.duration)
        self._segments = config.material.turns * int(self._resolved["segments_per_turn"])
        self._height = config.material.pitch * config.material.turns
        # The legacy stairs pose is a rigidly tilted reference helix.  An
        # arched pose must keep the reference model vertical and put all
        # bending into runtime qpos, otherwise qpos0 would encode the hand
        # deformation as a stress-free shape.
        self._angle = (math.radians(config.scene.tilt_deg)
                       if config.scenario == "stairs" and config.scene.initial_pose == "tilted" else 0.0)
        self._offset = self._initial_offset()
        self._anchor = self._cable_endpoint()
        self._rest_vertices, self._rest_frames, self._rest_lengths = self._radial_geometry()
        self.model_xml = self._build_model_xml()
        self.model = mujoco.MjModel.from_xml_string(self.model_xml)
        self.model.opt.timestep = self.dt
        self.data = mujoco.MjData(self.model)
        self._body_ids, self._geom_ids = self._discover_cable_elements()
        self._endpoint_ids = [self.model.site("S_first").id, self.model.site("S_last").id]
        self._cable_geom_to_material = {geom_id: index for index, geom_id in enumerate(self._geom_ids)}
        self._stair_geom_ids = {
            geom_id for geom_id in range(int(self.model.ngeom))
            if self.model.geom(geom_id).name.startswith("stair_")
        }
        self._stair_geom_to_step = {
            geom_id: int(self.model.geom(geom_id).name.split("_")[-1])
            for geom_id in self._stair_geom_ids
        }
        self._half_sizes = np.asarray(self.model.geom_size[self._geom_ids], dtype=float).copy()
        self._model_mass = float(np.sum(np.asarray(self.model.body_mass[self._body_ids], dtype=float)))
        self._previous_quaternions: np.ndarray | None = None
        self._prepared = False
        self._released = config.scenario != "drop"
        self._status = "created"
        self._steps = 0
        self._cable_work = 0.0
        self._damping_work = 0.0
        self._contact_work = 0.0
        self._max_penetration = 0.0
        self._nonadjacent_self_contacts = 0
        self._stair_contact_events = 0
        self._max_nonadjacent_self_contacts = 0
        self._max_stair_contacts = 0
        self._last_stair_steps: set[int] = set()
        self._max_step = 0
        self._last_stair_contact_labels: dict[int, set[str]] = {}
        self._step_events: list[dict[str, Any]] = []
        self._gait = GaitRecorder(max(config.material.mass * config.scene.gravity, 1e-8))
        self._settle_speed = 0.0
        self._settle_damping = 0.0
        self._settle_steps = 0
        self._settle_residual_acceleration = float("nan")
        self._settle_force_residual = float("nan")
        self._settle_anchor_error = float("nan")
        self._initial_guess_used = False
        self._static_solve: dict[str, Any] = {"status": "not_run"}
        self._quiet_duration = 0.0
        self._settle_status = "not_run"
        self._release_com_z: float | None = None
        self._release_com_vz: float | None = None
        self._release_bottom_z: float | None = None
        self._initial_hanging_length: float | None = None
        self._static_equilibrium_length: float | None = None
        self._bottom_onset_time: float | None = None
        self._collapse_time: float | None = None
        self._bottom_onset_threshold: float | None = None
        self._collapse_threshold: float | None = None
        self._collapse_initially_elongated = False
        self._top_endpoint_index = 0
        self._bottom_endpoint_index = -1
        self._freefall_error = float("nan")
        self._freefall_samples = 0
        self._qpos0_reference = np.asarray(self.model.qpos0, dtype=float).copy()
        self._initial_pose_target_vertices: np.ndarray | None = None
        self._initial_pose_axis_targets: np.ndarray | None = None
        self._initial_pose_clearance_targets: tuple[float, float] | None = None
        self._initial_pose_end_segments = 0
        self._initial_pose_diagnostics: dict[str, Any] = {}
        self._initialise_state()

    @property
    def time(self) -> float:
        return float(self.data.time)

    def _initial_offset(self) -> tuple[float, float, float]:
        material = self.config.material
        scene = self.config.scene
        if self.config.scenario == "drop":
            z = max(0.28, scene.step_height * scene.step_count + 0.12)
            return (0.0, 0.0, z)
        top_height = scene.step_height * scene.step_count
        min_z, _ = self._rest_world_extents()[2]
        clearance = max(0.001, material.strip_thickness)
        return (scene.step_depth * 0.5 + scene.launch_offset, 0.0, top_height - min_z + clearance)

    def _rest_world_extents(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Return world-frame rest-shape bounds relative to the composite offset."""

        material = self.config.material
        samples = np.linspace(0.0, 1.0, max(256, self._segments + 1))
        phase = 2.0 * math.pi * material.turns * samples
        local = np.column_stack((material.radius * np.cos(phase), material.radius * np.sin(phase), self._height * samples))
        world = local @ _rotation_y(self._angle).T
        bounds = []
        for axis in range(3):
            bounds.append((float(np.min(world[:, axis])), float(np.max(world[:, axis]))))
        return tuple(bounds)  # type: ignore[return-value]

    def _cable_endpoint(self) -> tuple[float, float, float]:
        rotation = _rotation_y(self._angle)
        endpoint = rotation @ np.array([self.config.material.radius, 0.0, self._height], dtype=float)
        return tuple(np.asarray(self._offset, dtype=float) + endpoint)

    def _radial_geometry(self) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        material = self.config.material
        theta = np.linspace(0.0, 2.0 * math.pi * material.turns, self._segments + 1)
        local_vertices = np.column_stack((
            material.radius * np.cos(theta),
            material.radius * np.sin(theta),
            self._height * np.linspace(0.0, 1.0, self._segments + 1),
        ))
        # Put the held end at the root of the drop tree. A distal-end hold
        # otherwise creates a dense constraint Jacobian across every hinge.
        if self.config.scenario == "drop":
            local_vertices = local_vertices[::-1].copy()
            theta = theta[::-1].copy()
        rotation = _rotation_y(self._angle)
        vertices = local_vertices @ rotation.T + np.asarray(self._offset, dtype=float)
        frames: list[np.ndarray] = []
        lengths = np.empty(self._segments, dtype=float)
        for index in range(self._segments):
            tangent = vertices[index + 1] - vertices[index]
            length = float(np.linalg.norm(tangent))
            if length <= 0.0:
                raise ValueError("cable discretization produced a zero-length element")
            tangent /= length
            phase = 0.5 * (theta[index] + theta[index + 1])
            width = rotation @ np.array([-math.cos(phase), -math.sin(phase), 0.0], dtype=float)
            width -= tangent * float(np.dot(width, tangent))
            width /= np.linalg.norm(width)
            normal = np.cross(tangent, width)
            normal /= np.linalg.norm(normal)
            frames.append(np.column_stack((tangent, width, normal)))
            lengths[index] = length
        return vertices, frames, lengths

    def _build_composite_model_xml(self) -> str:
        material = self.config.material
        scene = self.config.scene
        numerics = self._resolved
        angle_quat = _rotation_y_quat(self._angle)
        segment_length = math.sqrt(
            (2.0 * math.pi * material.turns * material.radius) ** 2 + self._height**2
        ) / self._segments
        half_length = max(segment_length * 0.52, material.strip_width * 0.75)
        half_width = material.strip_width * 0.5
        half_thickness = material.strip_thickness * 0.5
        segment_mass = material.mass / self._segments
        gravity = _vec3((0.0, 0.0, -float(scene.gravity)))
        friction = _vec3((material.friction, material.friction * 0.8, material.friction * 0.02))
        quat = _vec3(angle_quat)
        offset = _vec3(self._offset)
        # The cable compiler evaluates cos/sin at pi * size[2] * s.  A
        # complete turn therefore needs size[2] = 2 * turns.
        size = _vec3((self._height, material.radius, float(2 * material.turns)))
        box_size = _vec3((half_length, half_width, half_thickness))
        cable_plugin = """<plugin plugin=\"mujoco.elasticity.cable\">
          <config key=\"twist\" value=\"{twist}\"/>
          <config key=\"bend\" value=\"{bend}\"/>
          <config key=\"flat\" value=\"false\"/>
        </plugin>""".format(
            twist=_xml_float(material.shear_modulus), bend=_xml_float(material.young_modulus)
        )
        stairs = self._stairs_xml() if self.config.scenario == "stairs" else ""
        hold = ""
        anchor_body = ""
        if self.config.scenario == "drop":
            anchor_body = f'<body name="drop_anchor" pos="{_vec3(self._anchor)}"/>'
            hold = """<equality>
          <connect name=\"drop_hold\" body1=\"B_last\" body2=\"drop_anchor\" anchor=\"0 0 0\"/>
        </equality>"""
        ground_z = -100.0 if self.config.scenario == "drop" else 0.0
        return f"""<mujoco model=\"slinky_lab\">
      <compiler angle=\"radian\" coordinate=\"local\" autolimits=\"true\"/>
      <option timestep=\"{_xml_float(self.dt)}\" gravity=\"{gravity}\" integrator=\"implicitfast\"
              iterations=\"{int(numerics['iterations'])}\" tolerance=\"{_xml_float(numerics['tolerance'])}\">
        <flag energy=\"enable\"/>
      </option>
      <size nconmax=\"{max(2000, self._segments * 12)}\" njmax=\"{max(2000, self._segments * 8)}\"/>
      <default>
        <joint damping=\"{_xml_float(material.damping)}\" armature=\"0\"/>
        <geom contype=\"1\" conaffinity=\"1\" friction=\"{friction}\"
              solref=\"{_xml_float(self.config.numerics.contact_time_constant)} 1\" solimp=\"0.95 0.99 0.001 0.5 2\"/>
      </default>
      <extension><plugin plugin=\"mujoco.elasticity.cable\"/></extension>
      <worldbody>
        <geom name=\"ground\" type=\"plane\" pos=\"0 0 {_xml_float(ground_z)}\" size=\"100 100 0.01\"
              contype=\"1\" conaffinity=\"1\"/>
        {stairs}
        {anchor_body}
        <composite type=\"cable\" curve=\"cos(s) sin(s) s\"
                   count=\"{self._segments + 1} 1 1\" size=\"{size}\" offset=\"{offset}\"
                   quat=\"{quat}\" initial=\"free\">
          {cable_plugin}
          <joint kind=\"main\" damping=\"{_xml_float(material.damping)}\" armature=\"0\"/>
          <geom type=\"box\" size=\"{box_size}\" mass=\"{_xml_float(segment_mass)}\"
                friction=\"{friction}\" rgba=\"0.1 0.6 0.8 1\" group=\"3\"/>
        </composite>
      </worldbody>
      {hold}
    </mujoco>"""

    def _build_model_xml(self) -> str:
        """Build an explicit radial-frame chain around the cable plugin.

        The stock composite generator uses a Bishop frame, which is valid for
        isotropic rods but can rotate a rectangular strip around a tight helix.
        Explicit body frames keep the strip width radial and the thickness
        normal to the helix while retaining the first-party cable plugin on
        every element.
        """

        root = ET.fromstring(self._build_composite_model_xml())
        world = root.find("worldbody")
        composite = world.find("composite") if world is not None else None
        extension_plugin = root.find("extension/plugin")
        if world is None or composite is None or extension_plugin is None:
            raise RuntimeError("failed to locate cable model template")
        world.remove(composite)
        # Terrain friction is independent of coil/coil friction. MuJoCo uses
        # the higher-priority geom's contact parameters at a terrain contact.
        for terrain in world.findall("geom"):
            terrain.set("priority", "1")
        instance = ET.SubElement(extension_plugin, "instance", {"name": "rod_material"})
        source_plugin = composite.find("plugin")
        if source_plugin is None:
            raise RuntimeError("cable plugin configuration is missing")
        for config in source_plugin.findall("config"):
            instance.append(ET.fromstring(ET.tostring(config, encoding="unicode")))
        if self.config.scenario == "drop":
            anchor_body = world.find("body[@name='drop_anchor']")
            ET.SubElement(anchor_body, "site", {"name": "hold_site", "size": ".001"})
            hold = root.find("equality/connect")
            hold.attrib.clear()
            hold.attrib.update({"name": "drop_hold", "site1": "S_first", "site2": "hold_site", "solref": "0.001 1",
                                "solimp": "0.99 0.9999 0.0001"})

        material = self.config.material
        vertices = self._rest_vertices
        parent = world
        previous_frame: np.ndarray | None = None
        previous_name: str | None = None
        contact = ET.SubElement(root, "contact")

        for index in range(self._segments):
            length = float(self._rest_lengths[index])
            frame = self._rest_frames[index]
            body_name = "B_first" if index == 0 else ("B_last" if index == self._segments - 1 else f"B_{index}")
            if previous_frame is None:
                body_pos = vertices[index]
                body_frame = frame
            else:
                body_pos = previous_frame.T @ (vertices[index] - vertices[index - 1])
                body_frame = previous_frame.T @ frame
            body = ET.SubElement(parent, "body", {
                "name": body_name,
                "pos": _vec3(body_pos),
                "quat": _vec3(_matrix_to_quat(body_frame)),
            })
            if index == 0:
                ET.SubElement(body, "freejoint", {"name": "J_first"})
            else:
                ET.SubElement(body, "joint", {
                    "name": f"J_{index}",
                    "type": "ball",
                    "damping": _xml_float(material.damping),
                    "armature": "0",
                })
            ET.SubElement(body, "geom", {
                "name": f"G{index}",
                "type": "box",
                "pos": _vec3((length * 0.5, 0.0, 0.0)),
                "size": _vec3((length * 0.5, material.strip_width * 0.5, material.strip_thickness * 0.5)),
                "mass": _xml_float(material.mass / self._segments),
                "friction": _vec3((material.self_friction, material.self_friction * 0.8, material.self_friction * 0.02)),
            })
            ET.SubElement(body, "plugin", {"instance": "rod_material"})
            if index == 0:
                ET.SubElement(body, "site", {"name": "S_first", "pos": "0 0 0", "size": ".001"})
            if index == self._segments - 1:
                ET.SubElement(body, "site", {"name": "S_last", "pos": _vec3((length, 0.0, 0.0)), "size": ".001"})
            if previous_name is not None:
                ET.SubElement(contact, "exclude", {"body1": previous_name, "bo…8956 tokens truncated…ly_elongated and self._collapse_threshold is not None:
            if self._material_vertical_span() <= self._collapse_threshold:
                self._collapse_time = self.time

    def _update_freefall(self) -> None:
        if self.config.scenario != "drop" or self._release_com_z is None or self._has_external_contact():
            return
        if self.time <= 0.2:
            initial_vz = self._release_com_vz or 0.0
            expected = self._release_com_z + initial_vz * self.time - 0.5 * self.config.scene.gravity * self.time**2
            error = abs(self._com_position()[2] - expected)
            self._freefall_error = max(error, self._freefall_error if math.isfinite(self._freefall_error) else 0.0)
            self._freefall_samples += 1

    def _update_steps(self) -> None:
        if self.config.scenario != "stairs":
            return
        # A step is counted only after a cable/stair contact is observed.  A
        # centre-of-mass crossing by itself would label a flight over a stair
        # as a descent even when no support transfer occurred.
        if self._last_stair_steps:
            for step_index in sorted(self._last_stair_steps):
                if step_index > self._max_step:
                    labels = self._last_stair_contact_labels.get(step_index, {"middle"})
                    if "first" in labels and "last" in labels:
                        end = "both"
                    elif "first" in labels:
                        end = "first"
                    elif "last" in labels:
                        end = "last"
                    else:
                        end = "middle"
                    self._step_events.append({"time": self.time, "step": step_index, "end": end})
                    self._max_step = step_index

    def _movement_classification(self) -> str:
        if self.config.scenario == "stairs":
            if abs(self._com_position()[1]) > self.config.scene.step_width * 0.5 + self.config.material.radius:
                return "side_fall"
            if self._quiet_duration >= 0.1:
                return "stopped"
        support = self._gait.summary()
        if support["confirmed_flip_count"] >= 2:
            return "flip"
        if support["candidate_flip_count"] >= 2:
            return "ambiguous_flip"
        if self._step_events or self._stair_contact_events:
            return "sliding"
        return "no_step_contact"

    def step(self) -> None:
        """Advance exactly one MuJoCo physical step."""

        if not self._prepared:
            self.prepare()
        if self._status == "cancelled" or self.time >= self.duration:
            self._status = "complete" if self.time >= self.duration else self._status
            return
        previous_time = self.time
        mujoco.mj_step(self.model, self.data)
        self._check_integrated_state(previous_time)
        self._steps += 1
        self._update_work()
        self._update_contact_diagnostics()
        # mj_step integrates qpos after evaluating the dynamics.  Recompute
        # kinematics so the frame pose and its timestamp describe one state;
        # the full forward pass is deferred to sampled frame/summary calls.
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        self._update_freefall()
        self._update_research_metrics()
        self._update_steps()
        if self.config.scenario == "stairs":
            mujoco.mj_energyVel(self.model, self.data)
            speed = math.sqrt(max(0.0, 2 * float(self.data.energy[1]) / self._model_mass))
            self._quiet_duration = self._quiet_duration + self.dt if speed < 0.005 else 0.0
        if self.time >= self.duration:
            self._status = "complete"
        else:
            self._status = "running"

    def advance_preview(self, max_steps: int) -> None:
        """Advance a prepared visual preview without collecting research metrics."""
        if not self._prepared:
            raise RuntimeError("Prepare the simulation before advancing the preview")
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.time >= self.duration:
            return

        remaining_steps = max(1, math.ceil((self.duration - self.time - 1e-12) / self.dt))
        steps = min(max_steps, remaining_steps)
        previous_time = self.time
        # The binding loops in C with the GIL released. Keep batches short so
        # the viewer can present progress even when one physics step is slow.
        mujoco.mj_step(self.model, self.data, nstep=steps)
        if not math.isclose(self.time, previous_time + steps * self.dt, rel_tol=0, abs_tol=1e-12):
            self._check_dynamics(previous_time)
            self._status = "unstable"
            raise RuntimeError("MuJoCo did not advance the requested preview steps")
        self._check_integrated_state(previous_time)
        self._steps += steps
        self._status = "complete" if self.time >= self.duration else "running"

    def _check_integrated_state(self, previous_time: float) -> None:
        self._check_dynamics(previous_time)
        if self.duration - 1e-12 <= self.time < self.duration:
            self.data.time = self.duration
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            self._status = "unstable"
            raise RuntimeError("MuJoCo state became non-finite")

    def _check_dynamics(self, previous_time: float) -> None:
        warnings = [mujoco.mjtWarning(index).name for index, item in enumerate(self.data.warning) if item.number]
        if warnings or self.time <= previous_time:
            self._status = "unstable"
            raise RuntimeError(f"MuJoCo rejected the integration step: {', '.join(warnings) or 'time reset'}")

    def _render_quaternions(self) -> np.ndarray:
        matrices = np.asarray(self.data.geom_xmat[self._geom_ids], dtype=float).reshape(-1, 3, 3)
        quaternions = np.vstack([_matrix_to_quat(matrix) for matrix in matrices])
        if self._previous_quaternions is not None:
            signs = np.sum(quaternions * self._previous_quaternions, axis=1) < 0.0
            quaternions[signs] *= -1.0
        self._previous_quaternions = quaternions.copy()
        return quaternions

    def _elastic_energy_estimate(self) -> float:
        material = self.config.material
        return cable_elastic_energy(self.model, self.data, self._body_ids, material.young_modulus, material.shear_modulus)

    def _metrics(self) -> dict[str, float]:
        positions = np.asarray(self.data.geom_xpos[self._geom_ids], dtype=float)
        matrices = np.asarray(self.data.geom_xmat[self._geom_ids], dtype=float).reshape(-1, 3, 3)
        extents = np.sum(np.abs(matrices[:, 2, :]) * self._half_sizes, axis=1)
        com = self._com_position()
        com_velocity = self._com_velocity()
        spatial_top_z = float(np.max(positions[:, 2] + extents))
        spatial_bottom_z = float(np.min(positions[:, 2] - extents))
        top_endpoint_index = self._top_endpoint_index
        bottom_endpoint_index = self._bottom_endpoint_index
        if self._static_equilibrium_length is None:
            top_endpoint_index = 0 if positions[0, 2] >= positions[-1, 2] else -1
            bottom_endpoint_index = -1 if top_endpoint_index == 0 else 0
        material_top_z = float(positions[top_endpoint_index, 2])
        material_bottom_z = float(positions[bottom_endpoint_index, 2])
        endpoints = np.asarray(self.data.site_xpos[self._endpoint_ids], dtype=float)
        material_top_z = float(endpoints[top_endpoint_index, 2])
        material_bottom_z = float(endpoints[bottom_endpoint_index, 2])
        top_z = material_top_z
        bottom_z = material_bottom_z
        mujoco.mj_energyPos(self.model, self.data)
        mujoco.mj_energyVel(self.model, self.data)
        elastic_energy = self._elastic_energy_estimate()
        return {
            "top_z": top_z,
            "bottom_z": bottom_z,
            "spatial_top_z": spatial_top_z,
            "spatial_bottom_z": spatial_bottom_z,
            "material_top_z": material_top_z,
            "material_bottom_z": material_bottom_z,
            "material_first_z": float(endpoints[0, 2]),
            "material_last_z": float(endpoints[-1, 2]),
            "material_vertical_span": self._material_vertical_span(),
            "com_x": float(com[0]),
            "com_y": float(com[1]),
            "com_z": float(com[2]),
            "com_vx": float(com_velocity[0]),
            "com_vy": float(com_velocity[1]),
            "com_vz": float(com_velocity[2]),
            "kinetic_energy": float(self.data.energy[1]),
            "gravitational_energy": float(self.data.energy[0]),
            "elastic_energy_estimate": elastic_energy,
            "cable_work": float(self._cable_work),
            "damping_work": float(self._damping_work),
            "contact_work": float(self._contact_work),
            "steps_descended": float(self._max_step),
            "max_penetration": float(self._max_penetration),
            "nonadjacent_self_contacts": float(self._nonadjacent_self_contacts),
            "stair_contact_events": float(self._stair_contact_events),
            "max_nonadjacent_self_contacts": float(self._max_nonadjacent_self_contacts),
            "max_stair_contacts": float(self._max_stair_contacts),
            "confirmed_flip_count": float(self._gait.summary()["confirmed_flip_count"]),
        }

    def frame(self) -> dict[str, Any]:
        """Return one renderer/API frame in material order."""

        mujoco.mj_forward(self.model, self.data)
        positions = np.asarray(self.data.geom_xpos[self._geom_ids], dtype=float)
        quaternions = self._render_quaternions()
        contacts: list[list[float]] = []
        contact_details: list[Contact] = []
        force = np.zeros(6)
        for index in range(int(self.data.ncon)):
            contact = self.data.contact[index]
            position = [float(value) for value in contact.pos]
            contacts.append(position)
            a, b = int(contact.geom[0]), int(contact.geom[1])
            material_a = self._cable_geom_to_material.get(a)
            material_b = self._cable_geom_to_material.get(b)
            stair_geom = a if a in self._stair_geom_ids else (b if b in self._stair_geom_ids else None)
            step = self._stair_geom_to_step.get(stair_geom)
            material_index = material_a if material_a is not None else material_b
            kind = "self" if material_a is not None and material_b is not None else ("stair" if step is not None else "external")
            mujoco.mj_contactForce(self.model, self.data, index, force)
            contact_details.append(Contact(position=position, geom_a=a, geom_b=b, normal_force=max(0.0, float(force[0])),
                                           kind=kind, stair_step=step, material_index=material_index,
                                           surface="tread" if step is not None and self._is_tread_contact(contact, step) else "other"))
        frame = Frame(
            time=self.time,
            positions=positions.tolist(),
            quaternions=quaternions.tolist(),
            contacts=contacts,
            contact_details=contact_details,
            metrics=self._metrics(),
        )
        return frame.model_dump(mode="json")

    def summary(self) -> dict[str, Any]:
        mujoco.mj_forward(self.model, self.data)
        metrics = self._metrics()
        return {
            "status": self._status,
            "scenario": self.config.scenario,
            "prepared": self._prepared,
            "released": self._released,
            "time": self.time,
            "duration": self.duration,
            "dt": self.dt,
            "steps": self._steps,
            "segment_count": self._segments,
            "mass": {
                "configured_kg": float(self.config.material.mass),
                "model_kg": self._model_mass,
                "error_kg": self._model_mass - float(self.config.material.mass),
            },
            "metrics": metrics,
            **metrics,
            "prepare_status": self._settle_status,
            "settle_speed": self._settle_speed,
            "settle_damping": self._settle_damping,
            "settle_steps": self._settle_steps,
            "initial_guess_used": self._initial_guess_used,
            "static_solve": self._static_solve,
            "settle_simulated_seconds": self._settle_steps * self.dt,
            "settle_residual_acceleration": None if not math.isfinite(self._settle_residual_acceleration) else self._settle_residual_acceleration,
            "settle_force_residual": None if not math.isfinite(self._settle_force_residual) else self._settle_force_residual,
            "settle_anchor_error_m": None if not math.isfinite(self._settle_anchor_error) else self._settle_anchor_error,
            "settle_thresholds": {"equivalent_speed_m_s": 0.002, "relative_force_residual": 0.01, "anchor_error_m": 0.0002},
            "settle_damping_note": "temporary inertia-scaled relaxation damping; physical damping restored before release, residual measured while held",
            "freefall_check": {
                "samples": self._freefall_samples,
                "max_height_error": None if not math.isfinite(self._freefall_error) else self._freefall_error,
                "release_com_z": self._release_com_z,
                "release_com_vz": self._release_com_vz,
                "status": "observed" if self._freefall_samples else "not_observed",
            },
            "energy_diagnostics": {
                "approximate": True,
                "d_energy_includes_cable_elastic": False,
                "elastic_energy_estimate": metrics["elastic_energy_estimate"],
                "elastic_energy_definition": "plugin rotation-vector difference and rectangular Saint-Venant J, Iy, Iz; diagnostic only",
                "elastic_energy_gradient_check": "small joint rotation differs from plugin torque by about 11%; do not treat as an exact potential",
                "cable_work_definition": "signed integral of qfrc_passive dot qvel after removing known joint damping",
                "damping_work_definition": "signed integral of -sum(dof_damping * qvel^2)",
                "contact_work_definition": "constraint generalized power; includes solver work and is diagnostic",
            },
            "contact_diagnostics": {
                "nonadjacent_self_contact_events": self._nonadjacent_self_contacts,
                "stair_contact_events": self._stair_contact_events,
                "max_nonadjacent_self_contacts_per_step": self._max_nonadjacent_self_contacts,
                "max_stair_contacts_per_step": self._max_stair_contacts,
                "steps_descended_definition": "highest lower stair index reached by an observed cable/stair contact; COM crossing alone is not counted",
            },
            "static_equilibrium_length": self._static_equilibrium_length,
            "bottom_onset_time": self._bottom_onset_time,
            "collapse_time": self._collapse_time,
            "step_events": self._step_events,
            "movement_classification": self._movement_classification(),
            "support_diagnostics": self._gait.summary(),
            "initial_pose_diagnostics": self._initial_pose_diagnostics,
            "quiet_duration_s": self._quiet_duration,
            "research_metric_definitions": {
                "static_equilibrium_length": "vertical distance between material endpoints immediately before release or after stairs placement",
                "bottom_onset_time": "first post-release time when the material lower endpoint moves beyond max(0.5 mm, 0.5% initial vertical span)",
                "collapse_time": "first post-release time with endpoint vertical span <= 1.05 * turns * strip_thickness, only when initial span exceeds this threshold",
                "step_events": "new lower stair indices reached by cable/stair contact, with endpoint class from material-order end regions",
            },
        }

    def metadata(self) -> dict[str, Any]:
        static_geoms = [{
            "name": "ground",
            "type": "plane",
            "position": [0.0, 0.0, -100.0 if self.config.scenario == "drop" else 0.0],
            "quaternion": [1.0, 0.0, 0.0, 0.0],
            "half_sizes": [100.0, 100.0, 0.01],
        }]
        if self.config.scenario == "stairs":
            for index in range(self.config.scene.step_count):
                height = self.config.scene.step_height * (self.config.scene.step_count - index)
                static_geoms.append({
                    "name": f"stair_{index}",
                    "type": "box",
                    "position": [self.config.scene.step_depth * (index + 0.5), 0.0, height * 0.5],
                    "half_sizes": [self.config.scene.step_depth * 0.5, self.config.scene.step_width * 0.5, height * 0.5],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                })
        return {
            "schema_version": self.config.schema_version,
            "model_version": MODEL_VERSION,
            "engine_version": "3.15.0",
            "mujoco_version": getattr(mujoco, "__version__", "3.15.0"),
            "units": {"length": "m", "mass": "kg", "time": "s", "force": "N", "energy": "J", "stiffness": "Pa"},
            "coordinate_system": {"world_up": "+z", "stairs_direction": "+x", "quaternion": "wxyz"},
            "initial_velocity_axes": {"forward": "world +x", "lateral": "world +y", "angular": "world +y"},
            "scenario": self.config.scenario,
            "segment_count": self._segments,
            "geom_ids": [int(value) for value in self._geom_ids],
            "body_ids": [int(value) for value in self._body_ids],
            "half_sizes": self._half_sizes.tolist(),
            "section_axes": {"x": "centerline tangent", "y": "strip width", "z": "strip thickness"},
            "friction": {"self": self.config.material.self_friction, "environment": self.config.material.friction,
                         "combination": "terrain priority 1 selects environment friction; cable/cable uses self friction"},
            "contact_solver": {"time_constant_s": self.config.numerics.contact_time_constant,
                               "damping_ratio": 1.0, "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
                               "note": "MuJoCo regularization; effective time constant is clipped to at least twice the timestep"},
            "collision_policy": "explicit contact exclusions cover only direct adjacent cable bodies; non-adjacent cable geoms retain contype/conaffinity self-collision",
            "steps_descended_definition": "highest lower stair index reached by an observed cable/stair contact; COM crossing alone is not counted",
            "rest_shape": {"curve": "cos(s) sin(s) s", "turns": self.config.material.turns, "height": self._height,
                           "radius": self.config.material.radius, "argument_speed": 2 * self.config.material.turns, "flat": False,
                           "tilt_deg": math.degrees(self._angle)},
            "initial_pose_diagnostics": self._initial_pose_diagnostics,
            "static_geoms": static_geoms,
            "stairs": [geom for geom in static_geoms if geom["name"].startswith("stair_")],
            "energy_diagnostics": {
                "d_energy_terms": ["gravitational_potential", "joint_spring_potential", "tendon_spring_potential", "flex_edge_potential", "kinetic"],
                "cable_elastic_energy": "not provided by the first-party cable plugin; cable_work is an approximate power integral",
                "elastic_energy_estimate": "available as an independent rectangular-section frame diagnostic; not included in d.energy",
                "contact_energy": "not included in d.energy",
            },
        }
