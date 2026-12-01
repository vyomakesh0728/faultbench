"""Newton simulation environment for GPU heatsink fin straightening (Task #3, P3)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.domain import (
    BodyPose,
    DropEvent,
    EpisodeSpec,
    FinObservation,
    GraspState,
    SafetyTelemetry,
    SceneSnapshot,
    StageAudit,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.rubric import evaluate_rubric
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.scene import (
    HeatsinkSceneHandles,
    build_heatsink_straightening_model,
)


def _quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


class HeatsinkFinStraighteningEnv(NewtonTaskEnv):
    """Single-arm FR3 GPU heatsink fin straightening environment in Newton SolverMuJoCo."""

    task_id = "gpu_thermal/heatsink_fin_straightening"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: HeatsinkSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._fin_sensor: SensorContact | None = None
        self._fin_sensor_rows: dict[str, int] = {}
        self._grasp_sensor: SensorContact | None = None
        self._grasp_sense_row: dict[int, int] = {}
        self._grasp_cp_col: dict[int, int] = {}
        self._finger_bodies: tuple[int, int] = (-1, -1)

        self._fin_rest_angles: list[float] = []
        self._fin_peak_forces: list[float] = []
        self._fin_fractured: list[bool] = []

        self._safety = SafetyTelemetry()
        self._grasp_state = GraspState()
        self._stage_audit = StageAudit()
        self._hold_steps: int = 0
        self._loss_streak: int = 0
        self._tracked_obj: str | None = None
        self._prev_grip_cmd: float = 0.035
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
        return (self._handles.tool_body_idx, *(f.body_idx for f in self._handles.fins))

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "target_fin": f"fin_{ep.target_fin_index}",
            "direction": ep.bend_direction.value,
            "severity": ep.bend_severity.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        ep = snapshot.episode
        tf = snapshot.fins[ep.target_fin_index]
        spacings = [
            snapshot.fins[i + 1].tip_local_x_m - snapshot.fins[i].tip_local_x_m
            for i in range(len(snapshot.fins) - 1)
        ]
        max_sp_err_mm = max(abs(s - self._cfg.fin.fin_pitch_m) for s in spacings) * 1000.0
        return {
            "drops": len(snapshot.stage_audit.unintended_drops),
            "target_deg": round(abs(math.degrees(tf.angle_rad)), 2),
            "spacing_err_mm": round(max_sp_err_mm, 3),
            "peak_fin_n": round(snapshot.safety.peak_fin_contact_force_n, 3),
            "fractured": sum(1 for f in snapshot.fins if f.fractured),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        hs_xy = ep.heatsink_xy if ep is not None else self._cfg.workcell.heatsink_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.06, -0.02, 0.22),
                distance=1.22,
                elevation_deg=-26.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(hs_xy[0], hs_xy[1], 0.060),
                distance=0.36,
                elevation_deg=-24.0,
                azimuth_deg=88.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(hs_xy[0], hs_xy[1], 0.060),
                distance=0.32,
                elevation_deg=-22.0,
                azimuth_deg=88.0,
                fovy_deg=40.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase in (TaskPhase.PICK_TOOL, TaskPhase.RETURN_TOOL):
            return CameraSpec(
                name="phase_closeup",
                lookat=(ep.tool_cradle_xy[0], ep.tool_cradle_xy[1], 0.065),
                distance=0.34,
                elevation_deg=-30.0,
                azimuth_deg=60.0,
                fovy_deg=42.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(ep.heatsink_xy[0], ep.heatsink_xy[1], 0.060),
            distance=0.30,
            elevation_deg=-20.0,
            azimuth_deg=88.0,
            fovy_deg=40.0,
        )

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        tf = snapshot.fins[ep.target_fin_index]
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric, self._cfg.fin, snapshot.safety)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        return {
            "phase": phase.value,
            "phase_key": phase.value,
            "context": (
                f"t={snapshot.sim_time_s:5.2f}s | fin_{ep.target_fin_index} | "
                f"{ep.bend_direction.value} ({ep.bend_severity.value})"
            ),
            "metrics": (
                f"Angle {math.degrees(tf.angle_rad):+5.1f} deg (rest {math.degrees(tf.rest_angle_rad):+5.1f})  |  "
                f"Force {snapshot.safety.peak_fin_contact_force_n:4.2f} N  |  "
                f"Frac {sum(1 for f in snapshot.fins if f.fractured)}"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_heatsink_straightening_model(self._episode, self._cfg)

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

        self._fin_sensor = SensorContact(
            self._model,
            sensing_shapes=[f.shape_label for f in self._handles.fins],
            request_contact_attributes=False,
        )
        self._fin_sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._fin_sensor.sensing_indices)
        }

        body_labels = [str(lbl) for lbl in self._model.body_label]
        tcp_idx = self._handles.robot.tcp_body_idx
        lo = max(0, tcp_idx - 4)
        hi = min(len(body_labels), tcp_idx + 8)
        lf = next(i for i in range(lo, hi) if "leftfinger" in body_labels[i].lower())
        rf = next(i for i in range(lo, hi) if "rightfinger" in body_labels[i].lower())
        self._finger_bodies = (lf, rf)

        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[lf, rf],
            counterpart_bodies=[self._handles.tool_body_idx],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        n_fins = self._cfg.fin.num_fins
        self._fin_rest_angles = [
            self._episode.initial_bend_rad if i == self._episode.target_fin_index else 0.0
            for i in range(n_fins)
        ]
        self._fin_peak_forces = [0.0 for _ in range(n_fins)]
        self._fin_fractured = [False for _ in range(n_fins)]

        self._safety = SafetyTelemetry()
        self._grasp_state = GraspState()
        self._stage_audit = StageAudit()
        self._hold_steps = 0
        self._loss_streak = 0
        self._tracked_obj = None
        self._prev_grip_cmd = self._cfg.arm_mount.ready_gripper_width
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = RobotCommand.single_arm(
            joint_q=self._cfg.arm_mount.ready_arm_q,
            gripper_width=self._cfg.arm_mount.ready_gripper_width,
            robot_type="single_fr3",
            arm_id="fr3",
        )
        self._apply_command_targets(ready_cmd)
        for _ in range(12):
            self._step_physics_substep(update_plasticity=False)
        self._safety = SafetyTelemetry()
        self._fin_peak_forces = [0.0 for _ in range(n_fins)]
        return self.snapshot()

    def _extract_arm_cmd(self, command: ActionCommand):
        if not isinstance(command, RobotCommand):
            raise TypeError(
                f"HeatsinkFinStraighteningEnv requires RobotCommand (single-arm FR3), got {type(command).__name__}"
            )
        arm_cmd = command.arms[0]
        if len(arm_cmd.joint_q) != 7:
            raise ValueError(f"FR3 arm_q must have 7 joints, got {len(arm_cmd.joint_q)}")
        grip = float(arm_cmd.gripper_width if arm_cmd.gripper_width is not None else self._prev_grip_cmd)
        if not (0.0 <= grip <= 0.04):
            raise ValueError(f"FR3 gripper_width out of [0.0, 0.04]: {grip}")
        return arm_cmd.joint_q, grip

    def _apply_command_targets(self, command: ActionCommand) -> float:
        assert self._control is not None and self._handles is not None
        joint_q, grip = self._extract_arm_cmd(command)
        targets = self._control.joint_target_q.numpy()
        rh = self._handles.robot
        targets[rh.dof_start : rh.dof_start + 7] = joint_q
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (grip, grip)
        for fh in self._handles.fins:
            targets[fh.q_idx] = self._fin_rest_angles[fh.fin_index]
        self._control.joint_target_q.assign(targets)
        return grip

    def _step_physics_substep(self, update_plasticity: bool) -> None:
        assert (
            self._solver is not None
            and self._state_0 is not None
            and self._state_1 is not None
            and self._control is not None
            and self._contacts is not None
            and self._handles is not None
            and self._fin_sensor is not None
            and self._episode is not None
        )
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

        # Read real SensorContact forces on all 7 fins & update elasto-plastic rest angles
        self._fin_sensor.update(self._state_0, self._contacts, observables=self._observables)
        fin_forces = self._fin_sensor.total_force.numpy()
        jq = self._state_0.joint_q.numpy()
        targets = self._control.joint_target_q.numpy()
        fcfg = self._cfg.fin
        target_idx = self._episode.target_fin_index

        peak_any = self._safety.peak_fin_contact_force_n
        peak_target = self._safety.peak_target_fin_force_n
        max_neighbor = self._safety.max_neighbor_angle_rad
        reshaping_seen = self._stage_audit.reshaping_contact_verified
        targets_changed = False

        for fh in self._handles.fins:
            i = fh.fin_index
            theta = float(jq[fh.q_idx])
            row = self._fin_sensor_rows[fh.shape_label]
            f_mag = float(np.linalg.norm(fin_forces[row]))
            if f_mag > self._fin_peak_forces[i]:
                self._fin_peak_forces[i] = f_mag
            if f_mag > peak_any:
                peak_any = f_mag
            if i == target_idx:
                if f_mag > peak_target:
                    peak_target = f_mag
                if f_mag >= 0.15:
                    reshaping_seen = True
            else:
                if abs(theta) > max_neighbor:
                    max_neighbor = abs(theta)

            # Fracture check (excessive bend angle or contact force)
            if abs(theta) >= fcfg.fracture_angle_rad or f_mag >= fcfg.fracture_force_n:
                self._fin_fractured[i] = True

            # Elasto-plastic yielding: rest angle yields once elastic deflection exceeds yield_angle_rad
            diff = theta - self._fin_rest_angles[i]
            if abs(diff) > fcfg.yield_angle_rad:
                new_rest = theta - math.copysign(fcfg.yield_angle_rad, diff)
                self._fin_rest_angles[i] = float(np.clip(new_rest, -0.55, 0.55))
                targets[fh.q_idx] = self._fin_rest_angles[i]
                targets_changed = True

        if targets_changed:
            self._control.joint_target_q.assign(targets)

        self._safety = SafetyTelemetry(
            peak_fin_contact_force_n=peak_any,
            peak_target_fin_force_n=peak_target,
            max_neighbor_angle_rad=max_neighbor,
        )
        if reshaping_seen and not self._stage_audit.reshaping_contact_verified:
            self._stage_audit = StageAudit(
                tool_grasped=self._stage_audit.tool_grasped,
                reshaping_contact_verified=True,
                unintended_drops=self._stage_audit.unintended_drops,
            )

    def _update_grasp_audit(self, grip_cmd: float) -> None:
        assert (
            self._grasp_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
        )
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        g_forces = self._grasp_sensor.force_matrix.numpy()
        lf_row = self._grasp_sense_row[self._finger_bodies[0]]
        rf_row = self._grasp_sense_row[self._finger_bodies[1]]
        col = self._grasp_cp_col[self._handles.tool_body_idx]
        f_l = float(np.linalg.norm(g_forces[lf_row, col]))
        f_r = float(np.linalg.norm(g_forces[rf_row, col]))
        f_tot = f_l + f_r
        holding = "straightener_tool" if (f_l > 0.05 and f_r > 0.05) else None
        self._grasp_state = GraspState(holding=holding, finger_force_n=f_tot)

        audit = self._stage_audit
        tool_grasped = audit.tool_grasped or (holding == "straightener_tool")
        drops = list(audit.unintended_drops)

        gripper_closed = grip_cmd <= 0.015 and self._prev_grip_cmd <= 0.015
        if holding is not None and gripper_closed:
            self._tracked_obj = holding
            self._hold_steps += 1
            self._loss_streak = 0
        elif self._tracked_obj is not None:
            if not gripper_closed:
                self._tracked_obj = None
                self._hold_steps = 0
                self._loss_streak = 0
            else:
                bq = self._state_0.body_q.numpy()
                obj_pos = bq[self._handles.tool_body_idx, :3].astype(np.float64)
                tcp_pos = bq[self._handles.robot.tcp_body_idx, :3].astype(np.float64)
                if float(np.linalg.norm(obj_pos - tcp_pos)) > 0.045 and self._hold_steps >= 8:
                    self._loss_streak += 1
                    if self._loss_streak >= 4:
                        drops.append(
                            DropEvent(
                                step_index=self._step_index,
                                object_id=self._tracked_obj,
                                drop_pos=(float(obj_pos[0]), float(obj_pos[1]), float(obj_pos[2])),
                                reason="lost_grasp_while_closed",
                            )
                        )
                        self._tracked_obj = None
                        self._hold_steps = 0
                        self._loss_streak = 0
                else:
                    self._loss_streak = 0

        self._stage_audit = StageAudit(
            tool_grasped=tool_grasped,
            reshaping_contact_verified=audit.reshaping_contact_verified,
            unintended_drops=tuple(drops),
        )
        self._prev_grip_cmd = grip_cmd

    def step(self, command: ActionCommand) -> SceneSnapshot:
        """Advance Newton physics by one control step under ``command``."""
        if self._model is None or self._state_0 is None:
            raise RuntimeError("Environment must be reset(seed) before stepping")
        grip_cmd = self._apply_command_targets(command)
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(update_plasticity=True)
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        self._update_grasp_audit(grip_cmd)
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        """Return a read-only canonical snapshot of live simulation state."""
        if self._episode is None or self._state_0 is None or self._handles is None:
            raise RuntimeError("Environment must be reset(seed) before snapshot()")
        jq = self._state_0.joint_q.numpy()
        bq = self._state_0.body_q.numpy()
        rh = self._handles.robot
        arm_q = tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7])
        grip_w = 0.5 * float(jq[rh.q_start + 7] + jq[rh.q_start + 8])
        tcp = bq[rh.tcp_body_idx, :3]

        tbq = bq[self._handles.tool_body_idx]
        yaw, tilt = _quat_to_yaw_and_tilt(tbq[3:7])
        tool_pose = BodyPose(
            pos=(float(tbq[0]), float(tbq[1]), float(tbq[2])),
            yaw_rad=yaw,
            tilt_rad=tilt,
        )

        fin_h = self._cfg.fin.fin_height_m
        fin_obs = []
        for fh in self._handles.fins:
            i = fh.fin_index
            theta = float(jq[fh.q_idx])
            tip_x = self._episode.fin_base_local_x[i] + fin_h * math.sin(theta)
            fin_obs.append(
                FinObservation(
                    fin_index=i,
                    angle_rad=theta,
                    rest_angle_rad=self._fin_rest_angles[i],
                    tip_local_x_m=tip_x,
                    peak_force_n=self._fin_peak_forces[i],
                    fractured=self._fin_fractured[i],
                )
            )

        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=grip_w,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            tool_pose=tool_pose,
            fins=tuple(fin_obs),
            safety=self._safety,
            grasp=self._grasp_state,
            stage_audit=self._stage_audit,
        )

    def evaluate_rubric(self) -> RubricReport:
        """Deterministically evaluate the heatsink fin straightening rubric."""
        snap = self.snapshot()
        return evaluate_rubric(snap, self.episode, self._cfg.rubric, self._cfg.fin, snap.safety)
