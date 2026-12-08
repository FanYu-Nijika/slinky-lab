import numpy as np
import pytest


mujoco = pytest.importorskip("mujoco")

from slinky_lab import MODEL_VERSION
from slinky_lab.physics import Simulation
from slinky_lab.schemas import Numerics, RunConfig, Scene


def _config(scenario: str) -> RunConfig:
    return RunConfig(
        scenario=scenario,
        scene=Scene(settle_time=0.05, step_count=3),
        numerics=Numerics(profile="preview", duration=0.02, segments_per_turn=8, timestep=0.0005),
    )


def test_box_cable_model_exposes_material_order_and_metadata():
    simulation = Simulation(_config("drop"))
    metadata = simulation.metadata()
    assert "mujoco.elasticity.cable" in simulation.model_xml
    assert metadata["segment_count"] == 12 * 8
    assert len(metadata["half_sizes"]) == metadata["segment_count"]
    assert all(len(size) == 3 for size in metadata["half_sizes"])
    assert metadata["coordinate_system"]["quaternion"] == "wxyz"
    assert metadata["engine_version"] == "3.15.0"
    assert metadata["model_version"] == MODEL_VERSION
    assert "instance=\"rod_material\"" in simulation.model_xml


def test_drop_prepare_releases_and_steps_with_finite_metrics():
    simulation = Simulation(_config("drop"))
    simulation.prepare()
    assert simulation.time == pytest.approx(0.0)
    assert simulation.summary()["released"] is True
    simulation.step()
    frame = simulation.frame()
    assert frame["time"] > 0.0
    assert len(frame["positions"]) == simulation.summary()["segment_count"]
    assert all(len(contact) == 3 for contact in frame["contacts"])
    assert all(name in frame["metrics"] for name in ("com_vx", "com_vy", "com_vz"))
    assert all(value == value for value in frame["metrics"].values())


def test_stairs_model_contains_static_geometry_and_real_contacts_can_be_reported():
    simulation = Simulation(_config("stairs"))
    simulation.prepare()
    metadata = simulation.metadata()
    assert len(metadata["stairs"]) == 3
    for _ in range(4):
        simulation.step()
    assert simulation.frame()["contacts"] is not None
    assert simulation.summary()["max_penetration"] >= 0.0
    assert simulation.summary()["movement_classification"] in {"no_step_contact", "sliding", "flip"}


def test_preview_batches_match_single_steps_and_stop_at_duration():
    config = _config("stairs")
    reference = Simulation(config)
    preview = Simulation(config)
    reference.prepare()
    preview.prepare()

    while reference.time < reference.duration:
        reference.step()
    preview.advance_preview(17)
    preview.advance_preview(100)
    preview.advance_preview(100)

    assert preview.time == reference.time
    assert preview.time == pytest.approx(config.numerics.duration)
    assert np.array_equal(preview.data.qpos, reference.data.qpos)
    assert np.array_equal(preview.data.qvel, reference.data.qvel)


def test_reference_geometry_preserves_chords_radial_section_and_mass():
    simulation = Simulation(_config("drop"))
    vertices = simulation._rest_vertices
    frames = np.asarray(simulation._rest_frames)
    assert np.linalg.norm(vertices[:, :2], axis=1) == pytest.approx(simulation.config.material.radius)
    assert abs(vertices[0, 2] - vertices[-1, 2]) == pytest.approx(simulation._height)
    assert np.linalg.norm(np.diff(vertices, axis=0), axis=1) == pytest.approx(simulation._rest_lengths)
    assert frames.transpose(0, 2, 1) @ frames == pytest.approx(np.broadcast_to(np.eye(3), frames.shape), abs=1e-12)
    assert np.linalg.det(frames) == pytest.approx(np.ones(len(frames)), abs=1e-12)
    assert simulation._model_mass == pytest.approx(simulation.config.material.mass, rel=1e-10)
    assert simulation.data.ncon == 0
    assert np.linalg.norm(simulation.data.qfrc_passive) < 1e-12


def test_nonadjacent_turns_have_real_self_contact_after_bending():
    config = RunConfig.model_validate({"scenario": "drop", "material": {"turns": 3},
                                     "numerics": {"segments_per_turn": 8}})
    simulation = Simulation(config)
    joint = simulation.model.joint("J_1")
    qadr = int(joint.qposadr[0])
    angle = -0.08
    simulation.data.qpos[qadr:qadr + 4] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
    mujoco.mj_forward(simulation.model, simulation.data)
    pairs = [(simulation._cable_geom_to_material.get(int(contact.geom[0]), -1),
              simulation._cable_geom_to_material.get(int(contact.geom[1]), -1))
             for contact in simulation.data.contact]
    assert any(a >= 0 and b >= 0 and abs(a - b) >= 6 for a, b in pairs)


def test_stair_angular_perturbation_uses_world_flip_axis():
    config = RunConfig.model_validate({"scenario": "stairs", "material": {"turns": 3},
                                     "scene": {"tilt_deg": 45, "initial_angular_velocity": 2},
                                     "numerics": {"segments_per_turn": 8}})
    simulation = Simulation(config)
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(simulation.model, simulation.data, mujoco.mjtObj.mjOBJ_BODY,
                            simulation._body_ids[0], velocity, 0)
    assert velocity[:3] == pytest.approx([0, 2, 0], abs=1e-10)
