"""Newton simulation environment for Task #16: Damaged Connector Latch Repair (Single-arm FR3)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.networking.common import (
    find_arm_finger_bodies,
    quat_rotate_vec,
    quat_to_yaw_and_tilt,
    wrap_angle,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.cfg import TaskCfg
from faultbench_tasks.networking.damaged_connector_latch_repair.domain import (
    BodyPose,
    ConnectorType,
    EpisodeSpec,
    LatchTelemetry,
    SceneSnapshot,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.rubric import evaluate_rubric
from faultbench_tasks.networking.damaged_connector_latch_repair.scene import (
    CONNECTOR_HALF_EXTENTS,
    LATCH_HALF_EXTENTS,
    LatchRepairSceneHandles,
    build_latch_repair_model,
)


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


class DamagedConnectorLatchRepairEnv(NewtonTaskEnv):
    """Single-arm FR3 damaged connector latch repair environment backed by Newton SolverMuJoCo."""

    task_id = "networking/damaged_connector_latch_repair"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: LatchRepairSceneHandles | None = None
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
        self._telemetry = LatchTelemetry()
        self._connector_ever_mated: bool = False
        self._released_after_mate: bool = False
        self._pull_grasp_engaged: bool = False
        self._pull_start_tcp_z: float = 0.0
        self._pull_max_lift_m: float = 0.0
        self._pull_test_active: bool = False
        self._held_midair_body: int | None = None
        self._held_loss_streak: int = 0
        self._prev_grip_cmd: float = 0.038
        self._step_index: int = 0
        self._sim_time_s: float = 0.0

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
        indices = [self._handles.connector_body_idx, self._handles.damaged_latch_body_idx]
        indices.extend(h.body_idx for h in self._handles.spare_latches)
        return tuple(indices)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "connector_type": ep.connector_type.value,
            "damage": ep.damage_variant.value,
            "port_slot": ep.target_port_slot.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        return {
            "mate_n": round(float(tel.peak_port_mate_force_n), 3),
            "keepout_n": round(float(tel.peak_keepout_force_n), 3),
            "pull_mm": round(float(tel.pull_test_max_displacement_m * 1000.0), 3),
            "drops": int(tel.unintended_drops),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        cx, cy = ep.cradle_xy if ep is not None else (0.0, 0.0)
        mx, my = ep.switch_module_xy if ep is not None else (0.125, 0.0)
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.06, 0.0, 0.22),
                distance=1.18,
                elevation_deg=-30.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(0.5 * (cx + mx), 0.5 * (cy + my), 0.04),
                distance=0.42,
                elevation_deg=-36.0,
                azimuth_deg=72.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(cx + 0.04, cy, 0.045),
                distance=0.38,
                elevation_deg=-34.0,
                azimuth_deg=70.0,
                fovy_deg=42.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase == TaskPhase.REMOVE_DAMAGED_LATCH:
            return CameraSpec("phase_closeup", (ep.cradle_xy[0], ep.cradle_xy[1], 0.045), 0.34, -34.0, 68.0, 40.0)
        if phase == TaskPhase.INSTALL_REPLACEMENT_LATCH:
            return CameraSpec(
                "phase_closeup",
                (0.5 * (ep.cradle_xy[0] + ep.spare_tray_xy[0]), 0.5 * (ep.cradle_xy[1] + ep.spare_tray_xy[1]), 0.045),
                0.42,
                -36.0,
                58.0,
                42.0,
            )
        return CameraSpec(
            "phase_closeup",
            (ep.target_port_xy[0], ep.target_port_xy[1], 0.045),
            0.34,
            -32.0,
            78.0,
            40.0,
        )

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        labels = {
            TaskPhase.REMOVE_DAMAGED_LATCH: "1/4 REMOVE DAMAGED LATCH",
            TaskPhase.INSTALL_REPLACEMENT_LATCH: f"2/4 INSTALL {ep.connector_type.value.upper()} LATCH",
            TaskPhase.MATE_CONNECTOR: f"3/4 MATE IN {ep.target_port_slot.value.upper()}",
            TaskPhase.PULL_RETENTION_TEST: "4/4 PULL-RETENTION TEST",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric)
            ok_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {ok_n}/{len(rep.criteria)}"
        tel = snapshot.telemetry
        return {
            "phase": labels[phase],
            "phase_key": phase.value,
            "context": (
                f"t={snapshot.sim_time_s:5.2f}s | {ep.connector_type.value} | "
                f"{ep.damage_variant.value} | {ep.target_port_slot.value}"
            ),
            "metrics": (
                f"Latch={'LOCKED' if tel.latch_snapped else 'OPEN'}  |  "
                f"Mate={tel.peak_port_mate_force_n:4.2f}N  |  "
                f"PullDisp={tel.pull_test_max_displacement_m * 1000:4.2f}mm  |  "
                f"Keepout={tel.peak_keepout_force_n:.2f}N"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_latch_repair_model(self._episode, self._cfg)

        use_cpu = self._cfg.sim.use_mujoco_cpu or wp.get_device().is_cpu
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
                self._handles.target_port_shape_label,
                self._handles.keepout_port_shape_label,
            ],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._finger_bodies = find_arm_finger_bodies(self._model, self._handles.arm.tcp_body_idx)
        cp_bodies = [self._handles.connector_body_idx, self._handles.damaged_latch_body_idx]
        cp_bodies.extend(h.body_idx for h in self._handles.spare_latches)
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._finger_bodies[0], self._finger_bodies[1]],
            counterpart_bodies=cp_bodies,
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._telemetry = LatchTelemetry()
        self._connector_ever_mated = False
        self._released_after_mate = False
        self._pull_grasp_engaged = False
        self._pull_start_tcp_z = 0.0
        self._pull_max_lift_m = 0.0
        self._pull_test_active = False
        self._held_midair_body = None
        self._held_loss_streak = 0
        self._prev_grip_cmd = self._cfg.arm_mount.ready_gripper_width
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = RobotCommand.single_arm(
            joint_q=self._cfg.arm_mount.ready_arm_q,
            gripper_width=self._cfg.arm_mount.ready_gripper_width,
            robot_type="single_fr3",
            arm_id=self._cfg.arm_mount.name,
        )
        self._apply_command_targets(ready_cmd)
        for _ in range(16):
            self._step_physics_substep(apply_couplings=False)
        self._telemetry = LatchTelemetry()
        return self.snapshot()

    def _apply_command_targets(self, command: ActionCommand) -> float:
        assert self._control is not None and self._handles is not None
        if isinstance(command, RobotCommand):
            arm_cmd = command.arms[0]
            arm_q = arm_cmd.joint_q
            grip_w = self._prev_grip_cmd if arm_cmd.gripper_width is None else float(arm_cmd.gripper_width)
            tool_action = float(arm_cmd.tool_action)
        else:
            arm_q = command.left_arm_q
            grip_w = float(command.left_gripper_width)
            tool_action = 0.0

        targets = self._control.joint_target_q.numpy()
        ah = self._handles.arm
        targets[ah.dof_start : ah.dof_start + 7] = arm_q
        targets[ah.dof_start + 7 : ah.dof_start + 9] = (grip_w, grip_w)
        self._control.joint_target_q.assign(targets)
        self._prev_grip_cmd = grip_w
        return tool_action

    def _compute_coupling_wrenches(self) -> np.ndarray:
        """Compute physical snap-lock latch bond and port detent retention wrenches."""
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        assert self._episode is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        bq = self._state_0.body_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        lp = self._cfg.latch_physics

        conn_idx = self._handles.connector_body_idx
        conn_p = bq[conn_idx, :3].astype(np.float64)
        conn_q = bq[conn_idx, 3:7].astype(np.float64)
        conn_v = bqd[conn_idx, :3].astype(np.float64)
        conn_w = bqd[conn_idx, 3:6].astype(np.float64)

        # 1. Snapped replacement latch coupled to top of connector plug
        if self._telemetry.latch_snapped and self._telemetry.installed_latch_id is not None:
            sh = next(h for h in self._handles.spare_latches if h.latch_id == self._telemetry.installed_latch_id)
            l_hz = LATCH_HALF_EXTENTS[sh.connector_type][2]
            z_off = CONNECTOR_HALF_EXTENTS[2] + l_hz + 0.0002
            target_p = conn_p + quat_rotate_vec(conn_q, np.array([0.0, 0.0, z_off], dtype=np.float64))

            lp_p = bq[sh.body_idx, :3].astype(np.float64)
            lp_q = bq[sh.body_idx, 3:7].astype(np.float64)
            lp_v = bqd[sh.body_idx, :3].astype(np.float64)
            lp_w = bqd[sh.body_idx, 3:6].astype(np.float64)

            force = -(lp.latch_bond_kp * (lp_p - target_p) + lp.latch_bond_kd * (lp_v - conn_v))
            f_mag = float(np.linalg.norm(force))
            if f_mag > lp.latch_bond_max_force_n:
                force *= lp.latch_bond_max_force_n / f_mag

            q_err = _quat_mul(lp_q, _quat_conj(conn_q))
            if q_err[3] < 0.0:
                q_err = -q_err
            torque = -(lp.latch_bond_rot_kp * (2.0 * q_err[:3]) + lp.latch_bond_rot_kd * (lp_w - conn_w))

            body_f[sh.body_idx, :3] += force.astype(np.float32)
            body_f[sh.body_idx, 3:6] += torque.astype(np.float32)
            body_f[conn_idx, :3] -= force.astype(np.float32)
            body_f[conn_idx, 3:6] -= torque.astype(np.float32)

        # 2. Port latch detent holds connector seated in target port (ONLY when correct latch is snapped!)
        if self._telemetry.port_detent_engaged:
            tpx, tpy = self._episode.target_port_xy
            target_p = np.array(
                [tpx, tpy, self._episode.port_floor_z + CONNECTOR_HALF_EXTENTS[2]],
                dtype=np.float64,
            )
            force = -(lp.detent_kp * (conn_p - target_p) + lp.detent_kd * conn_v)
            f_mag = float(np.linalg.norm(force))
            if f_mag > lp.detent_max_force_n:
                force *= lp.detent_max_force_n / f_mag

            q_err = conn_q.copy()
            if q_err[3] < 0.0:
                q_err = -q_err
            torque = -(lp.detent_rot_kp * (2.0 * q_err[:3]) + lp.detent_rot_kd * conn_w)

            body_f[conn_idx, :3] += force.astype(np.float32)
            body_f[conn_idx, 3:6] += torque.astype(np.float32)

        return body_f

    def _step_physics_substep(self, apply_couplings: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        if apply_couplings:
            body_f = self._compute_coupling_wrenches()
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

    def _finger_forces_on_body(self, net_f: np.ndarray, body_idx: int) -> tuple[float, float]:
        r0 = self._grasp_sense_row[self._finger_bodies[0]]
        r1 = self._grasp_sense_row[self._finger_bodies[1]]
        col = self._grasp_cp_col[body_idx]
        return float(np.linalg.norm(net_f[r0, col])), float(np.linalg.norm(net_f[r1, col]))

    def _update_telemetry(self, is_control_step_end: bool) -> None:
        assert (
            self._contact_sensor is not None
            and self._grasp_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
        )
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()

        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        grasp_f = self._grasp_sensor.force_matrix.numpy()

        target_row = self._sensor_rows[self._handles.target_port_shape_label]
        keepout_row = self._sensor_rows[self._handles.keepout_port_shape_label]
        port_f = float(np.linalg.norm(forces[target_row]))
        keepout_f = float(np.linalg.norm(forces[keepout_row]))

        bq = self._state_0.body_q.numpy()
        tcp_p = bq[self._handles.arm.tcp_body_idx, :3].astype(np.float64)
        conn_p = bq[self._handles.connector_body_idx, :3].astype(np.float64)
        conn_yaw, _ = quat_to_yaw_and_tilt(bq[self._handles.connector_body_idx, 3:7])

        # Check latch snap-on detection (damaged latch must already be cleared)
        dmg_p = bq[self._handles.damaged_latch_body_idx, :3].astype(np.float64)
        dmg_clear = math.hypot(dmg_p[0] - conn_p[0], dmg_p[1] - conn_p[1]) > 0.045

        installed_id = self._telemetry.installed_latch_id
        installed_type = self._telemetry.installed_connector_type
        latch_snapped = self._telemetry.latch_snapped

        if not latch_snapped and dmg_clear:
            for sh in self._handles.spare_latches:
                lp = bq[sh.body_idx, :3].astype(np.float64)
                l_hz = LATCH_HALF_EXTENTS[sh.connector_type][2]
                expected_z = conn_p[2] + CONNECTOR_HALF_EXTENTS[2] + l_hz
                xy_err = math.hypot(lp[0] - conn_p[0], lp[1] - conn_p[1])
                z_err = abs(lp[2] - expected_z)
                if xy_err < 0.010 and z_err < 0.006 and self._prev_grip_cmd > 0.014:
                    installed_id = sh.latch_id
                    installed_type = sh.connector_type
                    latch_snapped = True
                    break

        # Check connector seating in target port
        tpx, tpy = self._episode.target_port_xy
        expected_port_z = self._episode.port_floor_z + CONNECTOR_HALF_EXTENTS[2]
        port_xy_err = math.hypot(conn_p[0] - tpx, conn_p[1] - tpy)
        port_z_err = abs(conn_p[2] - expected_port_z)

        mate_f = port_f if port_xy_err < 0.025 else 0.0
        peak_mate = max(self._telemetry.peak_port_mate_force_n, mate_f)
        peak_keepout = max(self._telemetry.peak_keepout_force_n, keepout_f)

        if port_xy_err < 0.012 and port_z_err < 0.005 and peak_mate >= self._cfg.rubric.min_mate_force_n:
            self._connector_ever_mated = True

        port_detent = self._telemetry.port_detent_engaged
        if (
            not port_detent
            and self._connector_ever_mated
            and latch_snapped
            and installed_type == self._episode.connector_type
            and abs(wrap_angle(conn_yaw)) < 0.25
        ):
            port_detent = True

        # Physical pull-retention test verification (requires bilateral finger grasp on mated connector + upward TCP pull)
        pull_attempted = self._telemetry.pull_test_attempted
        pull_max_disp = self._telemetry.pull_test_max_displacement_m
        f_conn_l, f_conn_r = self._finger_forces_on_body(grasp_f, self._handles.connector_body_idx)
        bilateral_conn_contact = (f_conn_l > 0.05 and f_conn_r > 0.05)

        if self._connector_ever_mated:
            if not self._released_after_mate and self._prev_grip_cmd > 0.020 and not bilateral_conn_contact:
                self._released_after_mate = True
            if (
                self._released_after_mate
                and not self._pull_grasp_engaged
                and bilateral_conn_contact
                and port_xy_err < 0.015
                and self._prev_grip_cmd < 0.015
            ):
                self._pull_grasp_engaged = True
                self._pull_start_tcp_z = float(tcp_p[2])
                self._pull_test_active = True
            if self._pull_grasp_engaged and self._prev_grip_cmd < 0.015:
                lift = float(tcp_p[2]) - self._pull_start_tcp_z
                self._pull_max_lift_m = max(self._pull_max_lift_m, lift)
                if self._pull_max_lift_m >= 0.012:
                    pull_attempted = True
        if self._pull_test_active:
            disp = float(
                np.linalg.norm(
                    conn_p - np.array([tpx, tpy, expected_port_z], dtype=np.float64)
                )
            )
            pull_max_disp = max(pull_max_disp, disp)

        # Bilateral grasp & unintended mid-air drop tracking via SensorContact
        unintended_drops = self._telemetry.unintended_drops
        if is_control_step_end:
            tracked_bodies = [self._handles.connector_body_idx, self._handles.damaged_latch_body_idx]
            tracked_bodies.extend(h.body_idx for h in self._handles.spare_latches)

            currently_held: int | None = None
            for b_idx in tracked_bodies:
                fl, fr = self._finger_forces_on_body(grasp_f, b_idx)
                if fl > 0.05 and fr > 0.05:
                    currently_held = b_idx
                    break

            if currently_held is not None:
                bz = float(bq[currently_held, 2])
                if bz > 0.058:
                    self._held_midair_body = currently_held
                    self._held_loss_streak = 0
                elif self._held_midair_body == currently_held:
                    # Lowered safely to benchtop/fixture height (< 58 mm)
                    self._held_midair_body = None
                    self._held_loss_streak = 0
            elif self._held_midair_body is not None:
                bz = float(bq[self._held_midair_body, 2])
                if bz > 0.058:
                    self._held_loss_streak += 1
                    if self._held_loss_streak >= 2:
                        unintended_drops += 1
                        self._held_midair_body = None
                        self._held_loss_streak = 0
                else:
                    self._held_midair_body = None
                    self._held_loss_streak = 0

        self._telemetry = LatchTelemetry(
            installed_latch_id=installed_id,
            installed_connector_type=installed_type,
            latch_snapped=latch_snapped,
            port_detent_engaged=port_detent,
            pull_test_attempted=pull_attempted,
            pull_test_max_displacement_m=pull_max_disp,
            peak_port_mate_force_n=peak_mate,
            peak_keepout_force_n=peak_keepout,
            unintended_drops=unintended_drops,
        )

    def step(self, command: ActionCommand) -> SceneSnapshot:
        """Advance Newton physics by one control step under ``command``."""
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")
        self._apply_command_targets(command)
        n_sub = self._cfg.sim.substeps
        for sub_idx in range(n_sub):
            self._step_physics_substep(apply_couplings=True)
            self._update_telemetry(is_control_step_end=(sub_idx == n_sub - 1))
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        return self.snapshot()

    def _body_pose(self, bq: np.ndarray, body_idx: int) -> BodyPose:
        row = bq[body_idx]
        yaw, tilt = quat_to_yaw_and_tilt(row[3:7])
        return BodyPose(
            pos=(float(row[0]), float(row[1]), float(row[2])),
            quat_xyzw=(float(row[3]), float(row[4]), float(row[5]), float(row[6])),
            yaw_rad=yaw,
            tilt_rad=tilt,
        )

    def snapshot(self) -> SceneSnapshot:
        if self._state_0 is None or self._handles is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling snapshot()")
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        ah = self._handles.arm
        tcp = bq[ah.tcp_body_idx, :3]
        grip_w = float(0.5 * (jq[ah.q_start + 7] + jq[ah.q_start + 8]))

        spare_poses = tuple(
            (sh.latch_id, sh.connector_type, self._body_pose(bq, sh.body_idx))
            for sh in self._handles.spare_latches
        )
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            gripper_width=grip_w,
            connector_pose=self._body_pose(bq, self._handles.connector_body_idx),
            damaged_latch_pose=self._body_pose(bq, self._handles.damaged_latch_body_idx),
            spare_latch_poses=spare_poses,
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        snap = self.snapshot()
        return evaluate_rubric(snap, snap.episode, self._cfg.rubric)
