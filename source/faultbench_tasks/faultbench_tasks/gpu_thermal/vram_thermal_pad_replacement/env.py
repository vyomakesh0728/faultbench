"""Newton simulation environment for VRAM thermal pad replacement (Task #2, P1).

Single owner of live Newton simulation state, cohesive release-liner peel
physics, and SensorContact telemetry. Exposes read-only ``SceneSnapshot``
objects and delegates verification to pure ``evaluate_rubric``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_assets.consumables.thermal_pads import RELEASE_LINER_SPEC
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    BodyPose,
    EpisodeSpec,
    LinerFilmState,
    PadObservation,
    SafetyTelemetry,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.rubric import evaluate_rubric
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.scene import (
    VramSceneHandles,
    build_vram_replacement_model,
)


@dataclass
class _PadPeelTracker:
    """Mutable internal peel-bond progress owned exclusively by the environment."""

    peel_progress: float = 0.0
    detached: bool = False


def _quat_to_yaw(q_xyzw: np.ndarray) -> float:
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny_cosp, cosy_cosp))


def _quat_rotate_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector ``v`` by unit quaternion ``q_xyzw``."""
    qv = q_xyzw[:3]
    qw = float(q_xyzw[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


class VramThermalPadReplacementEnv(NewtonTaskEnv):
    """Dual-arm FR3 VRAM thermal pad replacement environment backed by Newton SolverMuJoCo."""

    task_id = "gpu_thermal/vram_thermal_pad_replacement"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: VramSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._contact_sensor: SensorContact | None = None
        self._peel_trackers: dict[str, _PadPeelTracker] = {}
        self._safety = SafetyTelemetry()
        self._step_index = 0
        self._sim_time_s = 0.0
        self._last_cmd: DualArmCommand | None = None

    @property
    def cfg(self) -> TaskCfg:
        return self._cfg

    @property
    def episode(self) -> EpisodeSpec:
        if self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before accessing episode")
        return self._episode

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_vram_replacement_model(self._episode, self._cfg)

        use_cpu = self._cfg.sim.use_mujoco_cpu or (wp.get_device().is_cpu)
        self._solver = newton.solvers.SolverMuJoCo(
            self._model,
            use_mujoco_cpu=use_cpu,
            use_mujoco_contacts=True,
            solver="newton",
            integrator="implicitfast",
            iterations=self._cfg.sim.solver_iterations,
            ls_iterations=self._cfg.sim.ls_iterations,
            nconmax=self._cfg.sim.nconmax,
            njmax=self._cfg.sim.njmax,
            cone="elliptic",
            impratio=100.0,
        )

        self._state_0 = self._model.state()
        self._state_1 = self._model.state()
        self._control = self._model.control()
        wp.copy(self._control.joint_target_q, self._model.joint_q)
        newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state_0)

        pipe = newton.CollisionPipeline(self._model)
        self._contacts = pipe.contacts()
        self._observables = self._solver.observables(
            kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F},
            contacts=self._contacts,
        )
        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=[
                self._handles.die_shape_label,
                self._handles.vrm_west_shape_label,
                self._handles.vrm_east_shape_label,
                self._handles.target_vram_shape_label,
            ],
            request_contact_attributes=False,
        )

        self._peel_trackers = {h.pad_id: _PadPeelTracker() for h in self._handles.fresh_pads}
        self._safety = SafetyTelemetry()
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = DualArmCommand(
            left_arm_q=self._cfg.robot.left_arm.ready_arm_q,
            left_gripper_width=self._cfg.robot.left_arm.ready_gripper_width,
            right_arm_q=self._cfg.robot.right_arm.ready_arm_q,
            right_gripper_width=self._cfg.robot.right_arm.ready_gripper_width,
        )
        self._last_cmd = ready_cmd

        # Brief deterministic settling under gravity so all pads rest flush before step 0
        self._apply_command_targets(ready_cmd)
        for _ in range(16):
            self._step_physics_substep(track_peel=False)
        self._safety = SafetyTelemetry()
        return self.snapshot()

    def _apply_command_targets(self, command: DualArmCommand) -> None:
        assert self._control is not None and self._handles is not None
        targets = self._control.joint_target_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right
        targets[lh.dof_start : lh.dof_start + 7] = command.left_arm_q
        targets[lh.dof_start + 7 : lh.dof_start + 9] = (
            command.left_gripper_width,
            command.left_gripper_width,
        )
        targets[rh.dof_start : rh.dof_start + 7] = command.right_arm_q
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (
            command.right_gripper_width,
            command.right_gripper_width,
        )
        self._control.joint_target_q.assign(targets)

    def _compute_peel_wrenches(self, track_peel: bool) -> np.ndarray:
        """Compute cohesive peel-adhesion spatial wrenches for attached pad/liner pairs."""
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        body_q = self._state_0.body_q.numpy()
        body_qd = self._state_0.body_qd.numpy()
        peel_cfg = self._cfg.peel

        for handle in self._handles.fresh_pads:
            tracker = self._peel_trackers[handle.pad_id]
            if tracker.detached:
                continue

            pad_tf = body_q[handle.pad_body_idx]
            lin_tf = body_q[handle.liner_body_idx]
            pad_p = pad_tf[:3].astype(np.float64)
            pad_q = pad_tf[3:7].astype(np.float64)
            lin_p = lin_tf[:3].astype(np.float64)
            lin_q = lin_tf[3:7].astype(np.float64)

            z_offset = 0.5 * handle.thickness.thickness_m + 0.5 * RELEASE_LINER_SPEC.film_thickness_z + 0.0002
            nominal_lin_p = pad_p + _quat_rotate_vec(pad_q, np.array([0.0, 0.0, z_offset], dtype=np.float64))
            dp = lin_p - nominal_lin_p
            sep = float(np.linalg.norm(dp))

            if track_peel and sep > peel_cfg.peel_start_sep_m:
                denom = max(1e-6, peel_cfg.peel_release_sep_m - peel_cfg.peel_start_sep_m)
                prog = (sep - peel_cfg.peel_start_sep_m) / denom
                tracker.peel_progress = min(1.0, max(tracker.peel_progress, prog))
                if tracker.peel_progress >= 1.0:
                    tracker.detached = True
                    continue

            bond_strength = 1.0 - tracker.peel_progress
            pad_v = body_qd[handle.pad_body_idx, :3].astype(np.float64)
            lin_v = body_qd[handle.liner_body_idx, :3].astype(np.float64)
            dv = lin_v - pad_v

            raw_force = -bond_strength * (
                peel_cfg.adhesion_stiffness_n_per_m * dp + peel_cfg.adhesion_damping_ns_per_m * dv
            )
            f_mag = float(np.linalg.norm(raw_force))
            if f_mag > peel_cfg.max_adhesion_force_n:
                raw_force *= peel_cfg.max_adhesion_force_n / f_mag

            # Gentle rotational alignment torque keeping the attached film parallel to the pad
            q_err = _quat_mul(lin_q, _quat_conj(pad_q))
            if q_err[3] < 0.0:
                q_err = -q_err
            rot_vec = 2.0 * q_err[:3]
            pad_w = body_qd[handle.pad_body_idx, 3:6].astype(np.float64)
            lin_w = body_qd[handle.liner_body_idx, 3:6].astype(np.float64)
            torque = -bond_strength * (
                peel_cfg.adhesion_rot_stiffness * rot_vec + peel_cfg.adhesion_rot_damping * (lin_w - pad_w)
            )

            body_f[handle.liner_body_idx, :3] += raw_force.astype(np.float32)
            body_f[handle.liner_body_idx, 3:6] += torque.astype(np.float32)
            body_f[handle.pad_body_idx, :3] -= raw_force.astype(np.float32)
            body_f[handle.pad_body_idx, 3:6] -= torque.astype(np.float32)

        return body_f

    def _step_physics_substep(self, track_peel: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        body_f = self._compute_peel_wrenches(track_peel=track_peel)
        self._state_0.body_f.assign(body_f)
        self._solver.step(
            self._state_0,
            self._state_1,
            self._control,
            self._contacts,
            self._cfg.sim.sim_dt,
            observables=self._observables,
        )
        self._state_0, self._state_1 = self._state_1, self._state_0

    def _update_safety_telemetry(self) -> None:
        assert self._contact_sensor is not None and self._state_0 is not None and self._contacts is not None
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()
        # Rows correspond to [GpuDie, VrmBankWest, VrmBankEast, target_vram_site]
        die_f = float(np.linalg.norm(forces[0]))
        vrm_f = float(max(np.linalg.norm(forces[1]), np.linalg.norm(forces[2])))
        vram_f = float(np.linalg.norm(forces[3]))

        self._safety = SafetyTelemetry(
            peak_die_contact_force_n=max(self._safety.peak_die_contact_force_n, die_f),
            peak_vrm_contact_force_n=max(self._safety.peak_vrm_contact_force_n, vrm_f),
            peak_seating_force_n=max(self._safety.peak_seating_force_n, vram_f),
        )

    def step(self, command: DualArmCommand) -> SceneSnapshot:
        """Advance Newton simulation by one control step under ``command``."""
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")

        self._last_cmd = command
        self._apply_command_targets(command)

        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(track_peel=True)
            self._update_safety_telemetry()

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt
        return self.snapshot()

    def _is_in_scrap_bin(self, pos_xyz: np.ndarray) -> bool:
        assert self._episode is not None
        bx, by = self._episode.scrap_bin_xy
        sx, sy = self._episode.scrap_bin_size_xy
        return (
            abs(float(pos_xyz[0]) - bx) <= 0.55 * sx
            and abs(float(pos_xyz[1]) - by) <= 0.55 * sy
            and float(pos_xyz[2]) <= 0.045
        )

    def snapshot(self) -> SceneSnapshot:
        """Build a read-only canonical snapshot from live Newton state buffers."""
        if self._state_0 is None or self._episode is None or self._handles is None:
            raise RuntimeError("Environment must be reset(seed) before snapshot()")

        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right

        dmg_tf = bq[self._handles.damaged_pad_body_idx]
        dmg_pose = BodyPose(
            pos=(float(dmg_tf[0]), float(dmg_tf[1]), float(dmg_tf[2])),
            yaw_rad=_quat_to_yaw(dmg_tf[3:7]),
        )

        fresh_obs: list[PadObservation] = []
        for h in self._handles.fresh_pads:
            pad_tf = bq[h.pad_body_idx]
            lin_tf = bq[h.liner_body_idx]
            tracker = self._peel_trackers[h.pad_id]

            if tracker.detached:
                liner_state = (
                    LinerFilmState.DISCARDED if self._is_in_scrap_bin(lin_tf[:3]) else LinerFilmState.DETACHED
                )
            elif tracker.peel_progress > 0.0:
                liner_state = LinerFilmState.PEELING
            else:
                liner_state = LinerFilmState.ATTACHED

            fresh_obs.append(
                PadObservation(
                    pad_id=h.pad_id,
                    thickness=h.thickness,
                    pose=BodyPose(
                        pos=(float(pad_tf[0]), float(pad_tf[1]), float(pad_tf[2])),
                        yaw_rad=_quat_to_yaw(pad_tf[3:7]),
                    ),
                    liner_pose=BodyPose(
                        pos=(float(lin_tf[0]), float(lin_tf[1]), float(lin_tf[2])),
                        yaw_rad=_quat_to_yaw(lin_tf[3:7]),
                    ),
                    liner_state=liner_state,
                    peel_progress=tracker.peel_progress,
                )
            )

        left_tcp = bq[lh.tcp_body_idx, :3]
        right_tcp = bq[rh.tcp_body_idx, :3]

        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            left_arm_q=tuple(float(v) for v in jq[lh.q_start : lh.q_start + 7]),
            left_gripper_width=float(0.5 * (jq[lh.q_start + 7] + jq[lh.q_start + 8])),
            right_arm_q=tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7]),
            right_gripper_width=float(0.5 * (jq[rh.q_start + 7] + jq[rh.q_start + 8])),
            left_tcp_pos=(float(left_tcp[0]), float(left_tcp[1]), float(left_tcp[2])),
            right_tcp_pos=(float(right_tcp[0]), float(right_tcp[1]), float(right_tcp[2])),
            damaged_pad_pose=dmg_pose,
            fresh_pads=tuple(fresh_obs),
            safety=self._safety,
        )

    def evaluate_rubric(self) -> RubricReport:
        """Evaluate the pure deterministic rubric against live physics state."""
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric, self._safety)

    @property
    def control_fps(self) -> float:
        return float(self._cfg.sim.control_hz)

    def render_source(self) -> tuple[newton.Model, newton.State]:
        if self._model is None or self._state_0 is None:
            raise RuntimeError("Environment must be reset(seed) before accessing render_source()")
        return self._model, self._state_0

    def camera_presets(self) -> dict[str, CameraSpec]:
        pcb_x, pcb_y = self._cfg.workcell.gpu_pcb_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.0, -0.04, 0.28),
                distance=1.42,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(pcb_x - 0.015, pcb_y - 0.115, 0.055),
                distance=0.48,
                elevation_deg=-21.0,
                azimuth_deg=90.0,
                fovy_deg=44.0,
            ),
        }
