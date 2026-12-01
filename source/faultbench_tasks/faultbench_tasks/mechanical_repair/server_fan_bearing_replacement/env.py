"""Newton simulation environment for Task #12: Server Fan Bearing Replacement (Dual-arm FR3)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, DualArmCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.mechanical_repair._common import (
    find_fr3_finger_bodies,
    pose_from_body_q,
    quat_to_yaw_and_tilt,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.domain import (
    BearingTelemetry,
    EpisodeSpec,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.rubric import (
    evaluate_rubric,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.scene import (
    FanBearingSceneHandles,
    build_fan_bearing_model,
)


class ServerFanBearingReplacementEnv(NewtonTaskEnv):
    """Dual-arm FR3 server fan press-fit bearing replacement environment in Newton."""

    task_id = "mechanical_repair/server_fan_bearing_replacement"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: FanBearingSceneHandles | None = None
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
        self._right_finger_bodies: tuple[int, int] = (-1, -1)
        self._rotor_q_index: int = -1
        self._prev_rotor_angle: float = 0.0

        self._step_index: int = 0
        self._sim_time_s: float = 0.0
        self._last_right_grip_cmd: float = 0.035
        self._holding_worn: bool = False
        self._holding_fresh: bool = False
        self._telemetry = BearingTelemetry()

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
        return (
            self._handles.worn_bearing_body_idx,
            self._handles.fresh_bearing_body_idx,
            self._handles.fan_rotor_body_idx,
        )

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "fan_bay": ep.fan_bay.value,
            "fault_variant": ep.fault_variant.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        return {
            "rot_rad": round(tel.rotor_total_rotation_rad, 3),
            "seated": int(tel.fresh_bearing_seated),
            "housing_f_n": round(tel.peak_housing_force_n, 2),
            "bimanual": int(tel.bimanual_stabilized),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        cxy = ep.fan_cradle_xy if ep is not None else self._cfg.workcell.fan_cradle_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.0, 0.02, 0.24),
                distance=1.40,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(cxy[0], cxy[1], 0.045),
                distance=0.44,
                elevation_deg=-36.0,
                azimuth_deg=82.0,
                fovy_deg=42.0,
            ),
        }

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        tel = snapshot.telemetry
        ep = snapshot.episode
        if not tel.worn_bearing_extracted:
            phase = "1/3 EXTRACT WORN BEARING"
            key = "remove_damaged_pad"
        elif not tel.fresh_bearing_seated or snapshot.holding_fresh_bearing:
            phase = "2/3 PRESS-FIT FRESH BEARING"
            key = "compliant_place"
        elif tel.rotor_total_rotation_rad < self._cfg.rubric.min_rotor_rotation_rad:
            phase = "3/3 SPIN-TEST FAN ROTOR"
            key = "bimanual_peel"
        else:
            phase = "COMPLETE"
            key = "complete"
        return {
            "phase": phase,
            "phase_key": key,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.fan_bay.value} | {ep.fault_variant.value}",
            "metrics": (
                f"Extracted {int(tel.worn_bearing_extracted)}  |  "
                f"Seated {int(tel.fresh_bearing_seated)}  |  "
                f"Rotor Spin {tel.rotor_total_rotation_rad:.2f} rad"
            ),
            "status": "",
        }

    def reset(self, seed: int) -> SceneSnapshot:
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_fan_bearing_model(self._episode, self._cfg)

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

        q_starts = self._model.joint_q_start.numpy()
        self._rotor_q_index = int(q_starts[self._handles.fan_rotor_joint_idx])
        self._prev_rotor_angle = float(self._state_0.joint_q.numpy()[self._rotor_q_index])

        pipe = newton.CollisionPipeline(self._model, rigid_contact_max=self._cfg.sim.nconmax)
        self._contacts = pipe.contacts()
        self._observables = self._solver.observables(
            kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F},
            contacts=self._contacts,
        )
        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=[self._handles.housing_shape_label, self._handles.bore_shape_label],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._right_finger_bodies = find_fr3_finger_bodies(
            self._model, self._handles.robots.right.tcp_body_idx
        )
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._right_finger_bodies[0], self._right_finger_bodies[1]],
            counterpart_bodies=[
                self._handles.worn_bearing_body_idx,
                self._handles.fresh_bearing_body_idx,
            ],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._step_index = 0
        self._sim_time_s = 0.0
        self._last_right_grip_cmd = self._cfg.robot.right_arm.ready_gripper_width
        self._holding_worn = False
        self._holding_fresh = False
        self._telemetry = BearingTelemetry()

        ready_cmd = DualArmCommand(
            left_arm_q=self._cfg.robot.left_arm.ready_arm_q,
            left_gripper_width=self._cfg.robot.left_arm.ready_gripper_width,
            right_arm_q=self._cfg.robot.right_arm.ready_arm_q,
            right_gripper_width=self._cfg.robot.right_arm.ready_gripper_width,
        )
        self._apply_command_targets(ready_cmd)
        for _ in range(12):
            self._step_physics_substep(track_telemetry=False)
        self._prev_rotor_angle = float(self._state_0.joint_q.numpy()[self._rotor_q_index])
        self._telemetry = BearingTelemetry()
        return self.snapshot()

    def _apply_command_targets(self, command: ActionCommand) -> None:
        if isinstance(command, RobotCommand):
            la = command.arm("left")
            ra = command.arm("right")
            left_q = la.joint_q
            left_g = 0.035 if la.gripper_width is None else la.gripper_width
            right_q = ra.joint_q
            right_g = 0.035 if ra.gripper_width is None else ra.gripper_width
        elif isinstance(command, DualArmCommand):
            left_q = command.left_arm_q
            left_g = command.left_gripper_width
            right_q = command.right_arm_q
            right_g = command.right_gripper_width
        else:
            raise TypeError(f"Unsupported command type: {type(command).__name__}")

        self._last_right_grip_cmd = float(right_g)
        assert self._control is not None and self._handles is not None
        targets = self._control.joint_target_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right
        targets[lh.dof_start : lh.dof_start + 7] = left_q
        targets[lh.dof_start + 7 : lh.dof_start + 9] = (left_g, left_g)
        targets[rh.dof_start : rh.dof_start + 7] = right_q
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (right_g, right_g)
        self._control.joint_target_q.assign(targets)

    def _compute_press_fit_and_rotor_wrenches(self) -> np.ndarray:
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        assert self._episode is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        bq = self._state_0.body_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        cx, cy = self._episode.fan_cradle_xy
        bz = self._episode.bore_top_z + 0.009
        pf = self._cfg.press_fit

        # 1. Press-fit retention on worn bearing until extracted
        if not self._telemetry.worn_bearing_extracted:
            w_idx = self._handles.worn_bearing_body_idx
            wp_pos = bq[w_idx, :3].astype(np.float64)
            wp_vel = bqd[w_idx, :3].astype(np.float64)
            dp = wp_pos - np.array([cx, cy, bz], dtype=np.float64)
            f_ext = -(pf.extract_stiffness_n_per_m * dp + pf.extract_damping_ns_per_m * wp_vel)
            mag = float(np.linalg.norm(f_ext))
            if mag > pf.max_extract_force_n:
                f_ext *= pf.max_extract_force_n / mag
            body_f[w_idx, :3] = f_ext.astype(np.float32)

        # 2. Press-fit seating retention on fresh bearing once properly seated
        if self._telemetry.fresh_bearing_seated and not self._holding_fresh:
            f_idx = self._handles.fresh_bearing_body_idx
            fp_pos = bq[f_idx, :3].astype(np.float64)
            fp_vel = bqd[f_idx, :3].astype(np.float64)
            dp = fp_pos - np.array([cx, cy, bz], dtype=np.float64)
            f_seat = -(pf.seat_stiffness_n_per_m * dp + pf.seat_damping_ns_per_m * fp_vel)
            mag = float(np.linalg.norm(f_seat))
            if mag > pf.max_seat_wrench_n:
                f_seat *= pf.max_seat_wrench_n / mag
            body_f[f_idx, :3] = f_seat.astype(np.float32)

        # 3. Bearing-dependent rotational drag on the revolute fan rotor
        rotor_idx = self._handles.fan_rotor_body_idx
        wz = float(bqd[rotor_idx, 5])
        free_bearing_ok = (
            self._telemetry.worn_bearing_extracted
            and self._telemetry.fresh_bearing_seated
            and not self._telemetry.cocked_insertion_fault
        )
        drag = pf.free_rotor_drag if free_bearing_ok else pf.seized_rotor_drag
        body_f[rotor_idx, 5] = float(max(-0.15, min(0.15, -drag * wz)))
        return body_f

    def _step_physics_substep(self, track_telemetry: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        self._state_0.body_f.assign(self._compute_press_fit_and_rotor_wrenches())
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
        assert self._grasp_sensor is not None and self._state_0 is not None and self._episode is not None
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()
        h_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.housing_shape_label]]))
        b_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.bore_shape_label]]))
        housing_f = max(h_f, b_f)
        if housing_f < 0.30:
            housing_f = 0.0

        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        gf = self._grasp_sensor.force_matrix.numpy()
        lf_row = self._grasp_sense_row[self._right_finger_bodies[0]]
        rf_row = self._grasp_sense_row[self._right_finger_bodies[1]]
        bq = self._state_0.body_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        rtcp = bq[self._handles.robots.right.tcp_body_idx, :3].astype(np.float64)
        ltcp = bq[self._handles.robots.left.tcp_body_idx, :3].astype(np.float64)

        def _is_grasped(body_idx: int, dist_tol: float) -> bool:
            col = self._grasp_cp_col[body_idx]
            f_l = float(np.linalg.norm(gf[lf_row, col]))
            f_r = float(np.linalg.norm(gf[rf_row, col]))
            dist = float(np.linalg.norm(bq[body_idx, :3].astype(np.float64) - rtcp))
            return self._last_right_grip_cmd < 0.018 and ((f_l > 0.05 and f_r > 0.05) or dist < dist_tol)

        self._holding_worn = _is_grasped(self._handles.worn_bearing_body_idx, 0.028)
        self._holding_fresh = _is_grasped(self._handles.fresh_bearing_body_idx, 0.028)

        cx, cy = self._episode.fan_cradle_xy
        bz = self._episode.bore_top_z + 0.009
        pf = self._cfg.press_fit

        # Check left arm stabilization on left ear of housing (must be active during extraction or seating)
        stab_dist = float(np.linalg.norm(ltcp - np.array([cx - 0.088, cy - 0.025, 0.044], dtype=np.float64)))
        left_stabilizing_now = stab_dist < 0.042

        # Check worn bearing extraction
        worn_p = bq[self._handles.worn_bearing_body_idx, :3].astype(np.float64)
        worn_sep = float(np.linalg.norm(worn_p - np.array([cx, cy, bz], dtype=np.float64)))
        was_extracted = self._telemetry.worn_bearing_extracted
        worn_extracted = was_extracted or (worn_sep >= pf.extract_release_sep_m)

        # Check fresh bearing press-fit insertion & cocked-tilt fault
        fresh_row = bq[self._handles.fresh_bearing_body_idx]
        fresh_p = fresh_row[:3].astype(np.float64)
        _, fresh_tilt = quat_to_yaw_and_tilt(fresh_row[3:7])
        f_xy = math.hypot(float(fresh_p[0]) - cx, float(fresh_p[1]) - cy)
        f_z = abs(float(fresh_p[2]) - bz)
        cocked = self._telemetry.cocked_insertion_fault
        was_seated = self._telemetry.fresh_bearing_seated
        seated = was_seated

        if f_xy < 0.032 and f_z < 0.024:
            if fresh_tilt > pf.seat_tilt_tol_rad or f_xy > pf.seat_xy_tol_m:
                cocked = True
            elif worn_extracted and not cocked:
                seated = True

        # Bimanual stabilization only latches if left arm stabilizes during extraction or press-fit seating
        bimanual = self._telemetry.bimanual_stabilized or (
            left_stabilizing_now and ((not was_extracted and worn_extracted) or (not was_seated and seated))
        )

        # Rotor spin integration: only accumulate post-replacement free-spin after fresh bearing is seated & released
        cur_angle = float(self._state_0.joint_q.numpy()[self._rotor_q_index])
        d_ang = abs(cur_angle - self._prev_rotor_angle)
        self._prev_rotor_angle = cur_angle
        rotor_speed = abs(float(bqd[self._handles.fan_rotor_body_idx, 5]))
        post_replacement_ready = (
            worn_extracted and seated and (not self._holding_fresh) and (not cocked)
        )
        new_rot_total = self._telemetry.rotor_total_rotation_rad + (d_ang if post_replacement_ready else 0.0)
        new_peak_speed = (
            max(self._telemetry.peak_rotor_speed_rad_s, rotor_speed)
            if post_replacement_ready
            else self._telemetry.peak_rotor_speed_rad_s
        )

        self._telemetry = BearingTelemetry(
            bimanual_stabilized=bimanual,
            worn_bearing_extracted=worn_extracted,
            fresh_bearing_seated=seated,
            cocked_insertion_fault=cocked,
            rotor_total_rotation_rad=new_rot_total,
            peak_rotor_speed_rad_s=new_peak_speed,
            peak_housing_force_n=max(self._telemetry.peak_housing_force_n, housing_f),
        )

    def step(self, command: ActionCommand) -> SceneSnapshot:
        self._apply_command_targets(command)
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(track_telemetry=True)
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        assert self._state_0 is not None and self._handles is not None and self._episode is not None
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right
        left_q = tuple(float(v) for v in jq[lh.q_start : lh.q_start + 7])
        right_q = tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7])
        left_g = float(0.5 * (jq[lh.q_start + 7] + jq[lh.q_start + 8]))
        right_g = float(0.5 * (jq[rh.q_start + 7] + jq[rh.q_start + 8]))
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            left_arm_q=left_q,
            right_arm_q=right_q,
            left_gripper_width=left_g,
            right_gripper_width=right_g,
            left_tcp_pose=pose_from_body_q(bq[lh.tcp_body_idx]),
            right_tcp_pose=pose_from_body_q(bq[rh.tcp_body_idx]),
            worn_bearing_pose=pose_from_body_q(bq[self._handles.worn_bearing_body_idx]),
            fresh_bearing_pose=pose_from_body_q(bq[self._handles.fresh_bearing_body_idx]),
            rotor_angle_rad=float(jq[self._rotor_q_index]),
            holding_worn_bearing=self._holding_worn,
            holding_fresh_bearing=self._holding_fresh,
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric)
