"""Newton simulation environment for Task #4: bent CPU socket pin restoration."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.pcb_repair._common import (
    apply_single_fr3_targets,
    body_pose_from_state,
    build_mujoco_solver,
    extract_single_arm_command,
    find_arm_finger_bodies,
    make_single_fr3_ready_command,
)
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.cfg import TaskCfg
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.domain import (
    EpisodeSpec,
    SafetyTelemetry,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.rubric import evaluate_rubric
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.scene import (
    SocketPinSceneHandles,
    build_socket_pin_model,
)


class BentCpuSocketPinRestorationEnv(NewtonTaskEnv):
    """Single-arm FR3 bent CPU socket pin restoration environment backed by Newton SolverMuJoCo."""

    task_id = "pcb_repair/bent_cpu_socket_pin_restoration"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: SocketPinSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._contact_sensor: SensorContact | None = None
        self._sensor_rows: dict[str, int] = {}
        self._grasp_sensor: SensorContact | None = None
        self._grasp_sense_row: dict[int, int] = {}
        self._grasp_cp_col: dict[int, int] = {}
        self._finger_bodies: tuple[int, int] = (-1, -1)
        self._pin_target_angle: float = 0.0
        self._safety = SafetyTelemetry()
        self._tool_grasped_ever = False
        self._tool_currently_grasped = False
        self._unintended_drops = 0
        self._step_index = 0
        self._sim_time_s = 0.0
        self._last_grip_cmd = self._cfg.mount.ready_gripper_width

    @property
    def cfg(self) -> TaskCfg:
        return self._cfg

    @property
    def control_fps(self) -> float:
        return float(self._cfg.sim.control_hz)

    @property
    def episode(self) -> EpisodeSpec:
        if self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before accessing episode")
        return self._episode

    def render_source(self) -> tuple[newton.Model, newton.State]:
        if self._model is None or self._state_0 is None:
            raise RuntimeError("Environment must be reset(seed) before rendering")
        return self._model, self._state_0

    def dynamic_prop_body_indices(self) -> tuple[int, ...]:
        if self._handles is None:
            return ()
        return (self._handles.tool_body_idx, self._handles.bent_pin_body_idx)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        return {
            "quadrant": snapshot.episode.bent_quadrant.value,
            "bend_dir": snapshot.episode.bend_direction.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        return {
            "pin_deg": round(math.degrees(abs(snapshot.bent_pin_angle_rad)), 2),
            "pin_f_n": round(float(snapshot.safety.peak_pin_contact_force_n), 3),
            "nb_f_n": round(float(snapshot.safety.peak_neighbor_contact_force_n), 3),
            "drops": snapshot.unintended_drops,
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        sx, sy = ep.socket_xy if ep is not None else (0.04, 0.03)
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.08, -0.02, 0.20),
                distance=1.18,
                elevation_deg=-28.0,
                azimuth_deg=85.0,
                fovy_deg=44.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(sx, sy, 0.035),
                distance=0.26,
                elevation_deg=-32.0,
                azimuth_deg=65.0,
                fovy_deg=40.0,
            ),
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_socket_pin_model(self._episode, self._cfg)
        self._solver = build_mujoco_solver(self._model, self._cfg.sim)

        self._state_0 = self._model.state()
        self._state_1 = self._model.state()
        self._control = self._model.control()
        wp.copy(self._control.joint_target_q, self._model.joint_q)
        newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state_0)

        pipe = newton.CollisionPipeline(self._model, rigid_contact_max=self._cfg.sim.nconmax)
        self._contacts = pipe.contacts()
        self._observables = self._solver.observables(
            kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F},
            contacts=self._contacts,
        )

        sensing_shapes = [
            self._handles.bent_pin_shape_label,
            *self._handles.neighbor_pin_shape_labels,
            *self._handles.smd_shape_labels,
        ]
        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=sensing_shapes,
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._finger_bodies = find_arm_finger_bodies(self._model, self._handles.arm.tcp_body_idx)
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._finger_bodies[0], self._finger_bodies[1]],
            counterpart_bodies=[self._handles.tool_body_idx],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._pin_target_angle = self._episode.initial_bend_rad
        self._safety = SafetyTelemetry()
        self._tool_grasped_ever = False
        self._tool_currently_grasped = False
        self._unintended_drops = 0
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = make_single_fr3_ready_command(self._cfg.mount)
        arm_cmd = extract_single_arm_command(ready_cmd)
        self._last_grip_cmd = apply_single_fr3_targets(self._control, self._handles.arm, arm_cmd)
        self._write_pin_target(self._pin_target_angle)

        for _ in range(12):
            self._step_physics_substep(update_plasticity=False)
        self._safety = SafetyTelemetry()
        return self.snapshot()

    def _write_pin_target(self, angle_rad: float) -> None:
        assert self._control is not None and self._handles is not None
        targets = self._control.joint_target_q.numpy()
        targets[self._handles.bent_pin_dof_idx] = float(angle_rad)
        self._control.joint_target_q.assign(targets)

    def _step_physics_substep(self, update_plasticity: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None and self._handles is not None
        assert self._contact_sensor is not None

        self._state_0.clear_forces()
        self._solver.step(
            self._state_0,
            self._state_1,
            self._control,
            self._contacts,
            self._cfg.sim.sim_dt,
            observables=self._observables,
        )
        self._state_0, self._state_1 = self._state_1, self._state_0

        if not update_plasticity:
            return

        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()

        pin_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.bent_pin_shape_label]]))
        nb_f = max(
            float(np.linalg.norm(forces[self._sensor_rows[lbl]]))
            for lbl in self._handles.neighbor_pin_shape_labels
        )
        smd_f = max(
            float(np.linalg.norm(forces[self._sensor_rows[lbl]]))
            for lbl in self._handles.smd_shape_labels
        )

        pcfg = self._cfg.plasticity
        fractured = self._safety.pin_fractured or (pin_f > pcfg.fracture_force_n)
        if not fractured and pin_f >= pcfg.yield_force_n:
            cur_angle = float(self._state_0.joint_q.numpy()[self._handles.bent_pin_q_idx])
            # Plastic yield shifts the pin's equilibrium angle toward its deflected angle
            self._pin_target_angle = (
                (1.0 - pcfg.plastic_blend_rate) * self._pin_target_angle
                + pcfg.plastic_blend_rate * cur_angle
            )
            self._write_pin_target(self._pin_target_angle)

        self._safety = SafetyTelemetry(
            peak_pin_contact_force_n=max(self._safety.peak_pin_contact_force_n, pin_f),
            peak_neighbor_contact_force_n=max(self._safety.peak_neighbor_contact_force_n, nb_f),
            peak_smd_contact_force_n=max(self._safety.peak_smd_contact_force_n, smd_f),
            pin_fractured=fractured,
        )

    def _update_grasp_audit(self, grip_cmd: float) -> None:
        assert self._grasp_sensor is not None and self._state_0 is not None
        assert self._contacts is not None and self._handles is not None
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        net_f = self._grasp_sensor.force_matrix.numpy()
        r0 = self._grasp_sense_row[self._finger_bodies[0]]
        r1 = self._grasp_sense_row[self._finger_bodies[1]]
        col = self._grasp_cp_col[self._handles.tool_body_idx]
        f0 = float(np.linalg.norm(net_f[r0, col]))
        f1 = float(np.linalg.norm(net_f[r1, col]))

        tool_pos = self._state_0.body_q.numpy()[self._handles.tool_body_idx, :3]
        tcp_pos = self._state_0.body_q.numpy()[self._handles.arm.tcp_body_idx, :3]
        dist = float(np.linalg.norm(tool_pos - tcp_pos))
        in_grasp = (f0 > 0.05 and f1 > 0.05) or (grip_cmd < 0.015 and dist < 0.025)
        if in_grasp:
            self._tool_grasped_ever = True
            self._tool_currently_grasped = True
        elif self._tool_currently_grasped:
            # Intentional release only when gripper opens
            if grip_cmd < 0.020 and dist > 0.045:
                self._unintended_drops += 1
            if grip_cmd >= 0.020 or dist > 0.045:
                self._tool_currently_grasped = False

    def step(self, command: ActionCommand) -> SceneSnapshot:
        """Advance Newton simulation by one control step under ``command``."""
        if self._state_0 is None or self._episode is None or self._control is None or self._handles is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")

        arm_cmd = extract_single_arm_command(command)
        grip_cmd = apply_single_fr3_targets(self._control, self._handles.arm, arm_cmd)
        self._write_pin_target(self._pin_target_angle)

        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(update_plasticity=True)

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt
        self._last_grip_cmd = grip_cmd
        self._update_grasp_audit(grip_cmd)
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        assert self._state_0 is not None and self._episode is not None and self._handles is not None
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        arm = self._handles.arm
        arm_q = tuple(float(v) for v in jq[arm.q_start : arm.q_start + 7])
        grip_w = float(0.5 * (jq[arm.q_start + 7] + jq[arm.q_start + 8]))
        tcp = bq[arm.tcp_body_idx, :3]
        tool_pose = body_pose_from_state(bq, self._handles.tool_body_idx)

        pin_angle = float(jq[self._handles.bent_pin_q_idx])
        bx, by = self._episode.bent_pin_base_xy
        syaw = self._episode.socket_yaw_rad
        pin_len = self._episode.pin_length_m
        # Local X displacement of pin tip from revolute rotation about local +Y
        local_dx = pin_len * math.sin(pin_angle)
        local_dz = pin_len * math.cos(pin_angle)
        tip_x = bx + math.cos(syaw) * local_dx
        tip_y = by + math.sin(syaw) * local_dx
        tip_z = self._episode.pin_base_z + local_dz

        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=grip_w,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            tool_pose=tool_pose,
            bent_pin_angle_rad=pin_angle,
            bent_pin_target_rad=self._pin_target_angle,
            bent_pin_tip_pos=(float(tip_x), float(tip_y), float(tip_z)),
            tool_grasped_ever=self._tool_grasped_ever,
            unintended_drops=self._unintended_drops,
            safety=self._safety,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric)
