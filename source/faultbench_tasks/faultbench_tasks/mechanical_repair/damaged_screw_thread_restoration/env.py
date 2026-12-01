"""Newton simulation environment for Task #10: Damaged Screw Thread Restoration."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.mechanical_repair._common import (
    find_fr3_finger_bodies,
    make_single_fr3_command,
    pose_from_body_q,
    quat_to_yaw_and_tilt,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.domain import (
    EpisodeSpec,
    RestorationTelemetry,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.rubric import (
    evaluate_rubric,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.scene import (
    ThreadRestorationSceneHandles,
    build_thread_restoration_model,
)


class DamagedScrewThreadRestorationEnv(NewtonTaskEnv):
    """Single-arm FR3 thread restoration & fastener seating environment in Newton."""

    task_id = "mechanical_repair/damaged_screw_thread_restoration"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: ThreadRestorationSceneHandles | None = None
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

        self._step_index: int = 0
        self._sim_time_s: float = 0.0
        self._last_tool_action: float = 0.0
        self._last_gripper_cmd: float = 0.035
        self._holding_tap: bool = False
        self._holding_fastener: bool = False
        self._prev_tap_yaw: float | None = None
        self._step_boss_force_n: float = 0.0
        self._telemetry = RestorationTelemetry()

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
        return (self._handles.tap_body_idx, self._handles.fastener_body_idx)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "boss": ep.target_boss.site_id,
            "damage_variant": ep.damage_variant.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        return {
            "restore_pct": round(tel.thread_restoration_progress * 100.0, 1),
            "tap_tilt_deg": round(math.degrees(tel.peak_tap_tilt_rad), 2),
            "boss_f_n": round(tel.peak_boss_force_n, 3),
            "seated": int(tel.fastener_engaged_in_boss),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        cxy = ep.chassis_xy if ep is not None else self._cfg.workcell.chassis_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.02, -0.04, 0.16),
                distance=1.18,
                elevation_deg=-28.0,
                azimuth_deg=118.0,
                fovy_deg=44.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(cxy[0], cxy[1] - 0.02, 0.050),
                distance=0.42,
                elevation_deg=-34.0,
                azimuth_deg=108.0,
                fovy_deg=42.0,
            ),
        }

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        tel = snapshot.telemetry
        ep = snapshot.episode
        if tel.thread_restoration_progress < 0.99:
            phase = "1/2 CHASE DAMAGED THREADS"
            key = "bimanual_peel"
        elif not tel.fastener_engaged_in_boss or snapshot.holding_fastener:
            phase = "2/2 SEAT M4 FASTENER"
            key = "compliant_place"
        else:
            phase = "COMPLETE"
            key = "complete"
        return {
            "phase": phase,
            "phase_key": key,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.target_boss.site_id} | {ep.damage_variant.value}",
            "metrics": (
                f"Thread {tel.thread_restoration_progress * 100:3.0f}%  |  "
                f"Tilt {math.degrees(tel.peak_tap_tilt_rad):4.1f} deg  |  "
                f"Boss {tel.peak_boss_force_n:.2f} N"
            ),
            "status": "",
        }

    def reset(self, seed: int) -> SceneSnapshot:
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_thread_restoration_model(self._episode, self._cfg)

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

        pipe = newton.CollisionPipeline(self._model, rigid_contact_max=self._cfg.sim.nconmax)
        self._contacts = pipe.contacts()
        self._observables = self._solver.observables(
            kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F},
            contacts=self._contacts,
        )
        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=[
                self._handles.chassis_shape_label,
                self._handles.boss_shape_label,
            ],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._finger_bodies = find_fr3_finger_bodies(self._model, self._handles.robot.tcp_body_idx)
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._finger_bodies[0], self._finger_bodies[1]],
            counterpart_bodies=[self._handles.tap_body_idx, self._handles.fastener_body_idx],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._step_index = 0
        self._sim_time_s = 0.0
        self._last_tool_action = 0.0
        self._last_gripper_cmd = self._cfg.mount.ready_gripper_width
        self._holding_tap = False
        self._holding_fastener = False
        self._prev_tap_yaw = None
        self._step_boss_force_n = 0.0
        self._telemetry = RestorationTelemetry()

        ready_cmd = make_single_fr3_command(
            self._cfg.mount.ready_arm_q,
            self._cfg.mount.ready_gripper_width,
        )
        self._apply_command_targets(ready_cmd)
        for _ in range(12):
            self._step_physics_substep(track_telemetry=False)
        self._telemetry = RestorationTelemetry()
        return self.snapshot()

    def _apply_command_targets(self, command: ActionCommand) -> None:
        if not isinstance(command, RobotCommand):
            raise TypeError(f"DamagedScrewThreadRestorationEnv expects RobotCommand, got {type(command).__name__}")
        arm = command.arms[0]
        if len(arm.joint_q) != 7:
            raise ValueError(f"Single-arm FR3 expects 7 joints, got {len(arm.joint_q)}")
        gw = self._last_gripper_cmd if arm.gripper_width is None else float(max(0.0, min(0.04, arm.gripper_width)))
        self._last_gripper_cmd = gw
        self._last_tool_action = float(arm.tool_action)

        assert self._control is not None and self._handles is not None
        targets = self._control.joint_target_q.numpy()
        rh = self._handles.robot
        targets[rh.dof_start : rh.dof_start + 7] = arm.joint_q
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (gw, gw)
        self._control.joint_target_q.assign(targets)

    def _compute_seating_wrenches(self) -> np.ndarray:
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        assert self._episode is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        if not self._telemetry.fastener_engaged_in_boss or self._holding_fastener:
            return body_f

        bq = self._state_0.body_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        bx, by = self._episode.target_boss.world_xy
        bz = self._episode.target_boss.boss_top_z + 0.009
        f_idx = self._handles.fastener_body_idx
        p = bq[f_idx, :3].astype(np.float64)
        v = bqd[f_idx, :3].astype(np.float64)
        dp = p - np.array([bx, by, bz], dtype=np.float64)
        force = -(
            self._cfg.threading.seat_stiffness_n_per_m * dp
            + self._cfg.threading.seat_damping_ns_per_m * v
        )
        mag = float(np.linalg.norm(force))
        if mag > self._cfg.threading.max_seat_wrench_n:
            force *= self._cfg.threading.max_seat_wrench_n / mag
        body_f[f_idx, :3] = force.astype(np.float32)
        return body_f

    def _step_physics_substep(self, track_telemetry: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        self._state_0.body_f.assign(self._compute_seating_wrenches())
        self._solver.step(
            self._state_0,
            self._state_1,
            self._control,
            self._contacts,
            self._cfg.sim.sim_dt,
            observables=self._observables,
        )
        self._state_0, self._state_1 = self._state_1, self._state_0
        if track_telemetry:
            self._update_contact_telemetry()

    def _update_contact_telemetry(self) -> None:
        assert self._contact_sensor is not None and self._handles is not None
        assert self._grasp_sensor is not None and self._state_0 is not None
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()

        chassis_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.chassis_shape_label]]))
        boss_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.boss_shape_label]]))
        if chassis_f < 0.25:
            chassis_f = 0.0
        if boss_f < 0.25:
            boss_f = 0.0
        self._step_boss_force_n = max(self._step_boss_force_n, boss_f)

        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        gf = self._grasp_sensor.force_matrix.numpy()
        lf_row = self._grasp_sense_row[self._finger_bodies[0]]
        rf_row = self._grasp_sense_row[self._finger_bodies[1]]
        bq = self._state_0.body_q.numpy()
        tcp_p = bq[self._handles.robot.tcp_body_idx, :3].astype(np.float64)

        def _is_grasped(body_idx: int, dist_tol: float) -> bool:
            col = self._grasp_cp_col[body_idx]
            f_l = float(np.linalg.norm(gf[lf_row, col]))
            f_r = float(np.linalg.norm(gf[rf_row, col]))
            dist = float(np.linalg.norm(bq[body_idx, :3].astype(np.float64) - tcp_p))
            return self._last_gripper_cmd < 0.018 and ((f_l > 0.05 and f_r > 0.05) or dist < dist_tol)

        self._holding_tap = _is_grasped(self._handles.tap_body_idx, 0.032)
        self._holding_fastener = _is_grasped(self._handles.fastener_body_idx, 0.025)

        self._telemetry = RestorationTelemetry(
            thread_restoration_progress=self._telemetry.thread_restoration_progress,
            tap_aligned_steps=self._telemetry.tap_aligned_steps,
            cross_thread_damage=self._telemetry.cross_thread_damage,
            peak_tap_tilt_rad=self._telemetry.peak_tap_tilt_rad,
            peak_boss_force_n=max(self._telemetry.peak_boss_force_n, boss_f),
            peak_chassis_force_n=max(self._telemetry.peak_chassis_force_n, chassis_f),
            fastener_engaged_in_boss=self._telemetry.fastener_engaged_in_boss,
        )

    def _update_threading_progression(self) -> None:
        assert self._state_0 is not None and self._handles is not None and self._episode is not None
        bq = self._state_0.body_q.numpy()
        bx, by = self._episode.target_boss.world_xy
        bz = self._episode.target_boss.boss_top_z
        t_cfg = self._cfg.threading

        prog = self._telemetry.thread_restoration_progress
        aligned_steps = self._telemetry.tap_aligned_steps
        cross_dmg = self._telemetry.cross_thread_damage
        peak_tilt = self._telemetry.peak_tap_tilt_rad
        engaged = self._telemetry.fastener_engaged_in_boss

        tap_row = bq[self._handles.tap_body_idx]
        tap_yaw, tap_tilt = quat_to_yaw_and_tilt(tap_row[3:7])
        delta_yaw = 0.0
        if self._prev_tap_yaw is not None:
            delta_yaw = ((tap_yaw - self._prev_tap_yaw + math.pi) % (2.0 * math.pi)) - math.pi
        self._prev_tap_yaw = tap_yaw

        if self._holding_tap and self._last_tool_action > 0.2:
            tap_p = tap_row[:3].astype(np.float64)
            xy_err = math.hypot(float(tap_p[0]) - bx, float(tap_p[1]) - by)
            z_dist = abs(float(tap_p[2]) - (bz + 0.036))
            if z_dist < 0.025 and xy_err < 0.040:
                peak_tilt = max(peak_tilt, tap_tilt)
                if xy_err <= t_cfg.tap_align_xy_tol_m and tap_tilt <= t_cfg.tap_align_tilt_tol_rad:
                    if (
                        z_dist <= t_cfg.tap_align_z_tol_m
                        and delta_yaw <= -t_cfg.min_cw_step_yaw_rad
                        and self._step_boss_force_n >= t_cfg.min_tap_contact_force_n
                    ):
                        aligned_steps += 1
                        if not cross_dmg:
                            prog = min(1.0, prog + t_cfg.tap_chase_rate_per_s * self._cfg.sim.control_dt)
                else:
                    cross_dmg = True

        # Check fastener seating onto restored boss
        fast_p = bq[self._handles.fastener_body_idx, :3].astype(np.float64)
        f_xy = math.hypot(float(fast_p[0]) - bx, float(fast_p[1]) - by)
        f_z = abs(float(fast_p[2]) - (bz + 0.009))
        if prog >= self._cfg.rubric.min_thread_restoration and not cross_dmg:
            if f_xy <= t_cfg.seat_xy_tol_m and f_z <= 0.018:
                engaged = True

        self._telemetry = RestorationTelemetry(
            thread_restoration_progress=prog,
            tap_aligned_steps=aligned_steps,
            cross_thread_damage=cross_dmg,
            peak_tap_tilt_rad=peak_tilt,
            peak_boss_force_n=self._telemetry.peak_boss_force_n,
            peak_chassis_force_n=self._telemetry.peak_chassis_force_n,
            fastener_engaged_in_boss=engaged,
        )

    def step(self, command: ActionCommand) -> SceneSnapshot:
        self._apply_command_targets(command)
        self._step_boss_force_n = 0.0
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(track_telemetry=True)
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        self._update_threading_progression()
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        assert self._state_0 is not None and self._handles is not None and self._episode is not None
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        rh = self._handles.robot
        arm_q = tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7])
        gw = float(0.5 * (jq[rh.q_start + 7] + jq[rh.q_start + 8]))
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=gw,
            tcp_pose=pose_from_body_q(bq[rh.tcp_body_idx]),
            tap_pose=pose_from_body_q(bq[self._handles.tap_body_idx]),
            fastener_pose=pose_from_body_q(bq[self._handles.fastener_body_idx]),
            holding_tap=self._holding_tap,
            holding_fastener=self._holding_fastener,
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric)
