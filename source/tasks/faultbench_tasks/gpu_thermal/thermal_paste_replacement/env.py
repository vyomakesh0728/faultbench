"""Newton simulation environment for GPU thermal paste replacement (Task #1, P2)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.domain import (
    BodyPose,
    DropEvent,
    EpisodeSpec,
    GraspState,
    PasteGridState,
    SafetyTelemetry,
    SceneSnapshot,
    StageAudit,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.rubric import evaluate_rubric
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.scene import (
    TOOL_GRASP_HEIGHT_ABOVE_TIP_M,
    ThermalPasteSceneHandles,
    build_thermal_paste_model,
)


def _quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


def _quat_rotate_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q_xyzw[:3]
    qw = float(q_xyzw[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _world_to_die_local(
    world_xy: tuple[float, float],
    pcb_xy: tuple[float, float],
    pcb_yaw_rad: float,
) -> tuple[float, float]:
    dx = world_xy[0] - pcb_xy[0]
    dy = world_xy[1] - pcb_xy[1]
    c = math.cos(-pcb_yaw_rad)
    s = math.sin(-pcb_yaw_rad)
    return (c * dx - s * dy, s * dx + c * dy)


class ThermalPasteReplacementEnv(NewtonTaskEnv):
    """Single-arm FR3 thermal paste removal and reapplication environment in Newton SolverMuJoCo."""

    task_id = "gpu_thermal/thermal_paste_replacement"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: ThermalPasteSceneHandles | None = None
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

        self._old_residue: np.ndarray = np.zeros((1, 1), dtype=np.float64)
        self._fresh_thickness: np.ndarray = np.zeros((1, 1), dtype=np.float64)
        self._contaminated_mask: np.ndarray = np.zeros((1, 1), dtype=bool)
        self._off_die_spill_mm: float = 0.0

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
        return (self._handles.wipe_tool_body_idx, self._handles.syringe_tool_body_idx)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "condition": ep.paste_condition.value,
            "pattern": ep.dispense_pattern.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        g = snapshot.paste_grid
        mean_t, _ = g.covered_thickness_stats(self._cfg.rubric.min_cell_thickness_mm)
        return {
            "drops": len(snapshot.stage_audit.unintended_drops),
            "residue": round(g.mean_residue, 4),
            "coverage": round(g.coverage_ratio(self._cfg.rubric.min_cell_thickness_mm), 4),
            "thickness_mm": round(mean_t, 4),
            "die_force_n": round(snapshot.safety.peak_die_contact_force_n, 3),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        pcb_xy = ep.pcb_xy if ep is not None else self._cfg.workcell.gpu_pcb_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.06, -0.02, 0.22),
                distance=1.22,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(pcb_xy[0], pcb_xy[1] - 0.02, 0.055),
                distance=0.38,
                elevation_deg=-36.0,
                azimuth_deg=70.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(pcb_xy[0], pcb_xy[1], 0.055),
                distance=0.34,
                elevation_deg=-36.0,
                azimuth_deg=66.0,
                fovy_deg=40.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase in (TaskPhase.PICK_WIPE_TOOL, TaskPhase.RETURN_WIPE_TOOL):
            return CameraSpec(
                name="phase_closeup",
                lookat=(ep.wipe_cradle_xy[0], ep.wipe_cradle_xy[1], 0.060),
                distance=0.32,
                elevation_deg=-28.0,
                azimuth_deg=118.0,
                fovy_deg=40.0,
            )
        if phase == TaskPhase.PICK_SYRINGE:
            return CameraSpec(
                name="phase_closeup",
                lookat=(ep.syringe_cradle_xy[0], ep.syringe_cradle_xy[1], 0.060),
                distance=0.32,
                elevation_deg=-28.0,
                azimuth_deg=60.0,
                fovy_deg=40.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(ep.pcb_xy[0], ep.pcb_xy[1], ep.die_top_z + 0.012),
            distance=0.28,
            elevation_deg=-26.0,
            azimuth_deg=122.0,
            fovy_deg=38.0,
        )

    def visual_state_updates(self, snapshot: SceneSnapshot) -> dict[str, tuple[float, float, float, float]]:
        """Update per-cell visual paste film RGBA from live old-residue and fresh-paste grids."""
        updates: dict[str, tuple[float, float, float, float]] = {}
        old_g = snapshot.paste_grid.old_residue
        fresh_g = snapshot.paste_grid.fresh_thickness_mm
        for r, (old_row, fresh_row) in enumerate(zip(old_g, fresh_g)):
            for c, (old_v, fresh_v) in enumerate(zip(old_row, fresh_row)):
                label = f"/GpuDiePaste/Cell_{r}_{c}"
                if fresh_v >= 0.02:
                    alpha = min(0.96, 0.35 + 3.2 * fresh_v)
                    updates[label] = (0.78, 0.84, 0.90, alpha)
                elif old_v >= 0.05:
                    alpha = min(0.95, 0.15 + 0.85 * old_v)
                    updates[label] = (0.62, 0.44, 0.24, alpha)
                else:
                    updates[label] = (0.18, 0.20, 0.24, 0.0)
        return updates

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        g = snapshot.paste_grid
        cov = g.coverage_ratio(self._cfg.rubric.min_cell_thickness_mm) * 100.0
        mean_t, _ = g.covered_thickness_stats(self._cfg.rubric.min_cell_thickness_mm)
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric, snapshot.safety)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        return {
            "phase": phase.value,
            "phase_key": phase.value,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.paste_condition.value} | {ep.dispense_pattern.value}",
            "metrics": (
                f"Residue {g.mean_residue * 100:4.1f}%  |  Cov {cov:4.1f}% ({mean_t:.2f} mm)  |  "
                f"Die {snapshot.safety.peak_die_contact_force_n:4.2f} N  |  Drops {len(snapshot.stage_audit.unintended_drops)}"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_thermal_paste_model(self._episode, self._cfg)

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
                self._handles.die_shape_label,
                self._handles.vrm_west_shape_label,
                self._handles.vrm_east_shape_label,
            ],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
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
            counterpart_bodies=[
                self._handles.wipe_tool_body_idx,
                self._handles.syringe_tool_body_idx,
            ],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        n = self._cfg.paste.grid_size
        self._old_residue = np.array(self._episode.initial_residue_grid, dtype=np.float64)
        self._fresh_thickness = np.zeros((n, n), dtype=np.float64)
        self._contaminated_mask = np.zeros((n, n), dtype=bool)
        self._off_die_spill_mm = 0.0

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
            self._step_physics_substep()
        self._safety = SafetyTelemetry()
        return self.snapshot()

    def _extract_arm_cmd(self, command: ActionCommand):
        if not isinstance(command, RobotCommand):
            raise TypeError(
                f"ThermalPasteReplacementEnv requires RobotCommand (single-arm FR3), got {type(command).__name__}"
            )
        arm_cmd = command.arms[0]
        if len(arm_cmd.joint_q) != 7:
            raise ValueError(f"FR3 arm_q must have 7 joints, got {len(arm_cmd.joint_q)}")
        grip = float(arm_cmd.gripper_width if arm_cmd.gripper_width is not None else self._prev_grip_cmd)
        if not (0.0 <= grip <= 0.04):
            raise ValueError(f"FR3 gripper_width out of [0.0, 0.04]: {grip}")
        return arm_cmd.joint_q, grip, float(arm_cmd.tool_action)

    def _apply_command_targets(self, command: ActionCommand) -> tuple[float, float]:
        assert self._control is not None and self._handles is not None
        joint_q, grip, tool_action = self._extract_arm_cmd(command)
        targets = self._control.joint_target_q.numpy()
        rh = self._handles.robot
        targets[rh.dof_start : rh.dof_start + 7] = joint_q
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (grip, grip)
        self._control.joint_target_q.assign(targets)
        return grip, tool_action

    def _step_physics_substep(self) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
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

    def _update_sensors_and_paste(
        self,
        grip_cmd: float,
        tool_action: float,
        die_f: float,
        vrm_f: float,
    ) -> None:
        assert (
            self._grasp_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
        )
        body_q = self._state_0.body_q.numpy()

        # Contact-verified grasp detection between FR3 fingers and tools
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        g_forces = self._grasp_sensor.force_matrix.numpy()
        lf_row = self._grasp_sense_row[self._finger_bodies[0]]
        rf_row = self._grasp_sense_row[self._finger_bodies[1]]

        candidates = (
            ("wipe_tool", self._handles.wipe_tool_body_idx),
            ("syringe_tool", self._handles.syringe_tool_body_idx),
        )
        holding: str | None = None
        best_force = 0.0
        for name, b_idx in candidates:
            col = self._grasp_cp_col[b_idx]
            f_l = float(np.linalg.norm(g_forces[lf_row, col]))
            f_r = float(np.linalg.norm(g_forces[rf_row, col]))
            f_tot = f_l + f_r
            if f_l > 0.05 and f_r > 0.05 and f_tot > best_force:
                holding = name
                best_force = f_tot

        self._grasp_state = GraspState(holding=holding, finger_force_n=best_force)

        # Track grasp milestones & unintended mid-transit drops
        audit = self._stage_audit
        wipe_grasped = audit.wipe_tool_grasped or (holding == "wipe_tool")
        syringe_grasped = audit.syringe_tool_grasped or (holding == "syringe_tool")
        wipe_contact_verified = audit.wipe_contact_verified
        dispense_verified = audit.dispense_active_verified
        drops = list(audit.unintended_drops)

        gripper_closed = grip_cmd <= 0.015 and self._prev_grip_cmd <= 0.015
        if holding is not None and gripper_closed:
            if holding == self._tracked_obj:
                self._hold_steps += 1
            else:
                self._tracked_obj = holding
                self._hold_steps = 1
            self._loss_streak = 0
        elif self._tracked_obj is not None:
            if not gripper_closed:
                # Intentional release
                self._tracked_obj = None
                self._hold_steps = 0
                self._loss_streak = 0
            else:
                b_idx = (
                    self._handles.wipe_tool_body_idx
                    if self._tracked_obj == "wipe_tool"
                    else self._handles.syringe_tool_body_idx
                )
                obj_pos = body_q[b_idx, :3].astype(np.float64)
                tcp_pos = body_q[self._handles.robot.tcp_body_idx, :3].astype(np.float64)
                sep = float(np.linalg.norm(obj_pos - tcp_pos))
                if sep > 0.045 and self._hold_steps >= 8:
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

        # Update wiping physics when wipe_tool is held and physically contacting the GPU die
        pcfg = self._cfg.paste
        ep = self._episode
        n = pcfg.grid_size
        dx_die, dy_die = ep.die_size_xy
        cell_centers_x = np.linspace(-0.5 * dx_die + 0.5 * dx_die / n, 0.5 * dx_die - 0.5 * dx_die / n, n)
        cell_centers_y = np.linspace(-0.5 * dy_die + 0.5 * dy_die / n, 0.5 * dy_die - 0.5 * dy_die / n, n)

        wipe_f_this_step = 0.0
        if holding == "wipe_tool":
            wt_tf = body_q[self._handles.wipe_tool_body_idx]
            wt_p = wt_tf[:3].astype(np.float64)
            wt_q = wt_tf[3:7].astype(np.float64)
            tip_p = wt_p + _quat_rotate_vec(wt_q, np.array([0.0, 0.0, -TOOL_GRASP_HEIGHT_ABOVE_TIP_M]))
            z_above_die = float(tip_p[2] - ep.die_top_z)
            lx, ly = _world_to_die_local((float(tip_p[0]), float(tip_p[1])), ep.pcb_xy, ep.pcb_yaw_rad)
            over_die = abs(lx) <= 0.5 * dx_die + 0.012 and abs(ly) <= 0.5 * dy_die + 0.012
            if over_die and z_above_die <= pcfg.wipe_contact_height_m and die_f >= 0.02:
                wipe_f_this_step = die_f
                wipe_contact_verified = True
                for r in range(n):
                    for c in range(n):
                        dist = math.hypot(cell_centers_x[c] - lx, cell_centers_y[r] - ly)
                        if dist <= pcfg.wipe_radius_m:
                            weight = max(0.0, 1.0 - (dist / pcfg.wipe_radius_m) ** 2)
                            self._old_residue[r, c] = max(
                                0.0,
                                self._old_residue[r, c] - pcfg.wipe_rate_per_step * weight,
                            )

        # Update controlled dispensing physics when syringe_tool is held and tool_action > 0.5
        if holding == "syringe_tool" and tool_action > 0.5:
            st_tf = body_q[self._handles.syringe_tool_body_idx]
            st_p = st_tf[:3].astype(np.float64)
            st_q = st_tf[3:7].astype(np.float64)
            tip_p = st_p + _quat_rotate_vec(st_q, np.array([0.0, 0.0, -TOOL_GRASP_HEIGHT_ABOVE_TIP_M]))
            z_above_die = float(tip_p[2] - ep.die_top_z)
            lx, ly = _world_to_die_local((float(tip_p[0]), float(tip_p[1])), ep.pcb_xy, ep.pcb_yaw_rad)
            if pcfg.dispense_min_height_m <= z_above_die <= pcfg.dispense_max_height_m:
                dispense_verified = True
                on_die = abs(lx) <= 0.5 * dx_die + 0.004 and abs(ly) <= 0.5 * dy_die + 0.004
                if not on_die:
                    self._off_die_spill_mm += pcfg.dispense_rate_mm_per_step * 2.0
                else:
                    sigma = 0.58 * pcfg.dispense_radius_m
                    for r in range(n):
                        for c in range(n):
                            dist = math.hypot(cell_centers_x[c] - lx, cell_centers_y[r] - ly)
                            if dist <= pcfg.dispense_radius_m:
                                w = math.exp(-0.5 * (dist / sigma) ** 2)
                                delta = pcfg.dispense_rate_mm_per_step * w
                                self._fresh_thickness[r, c] += delta
                                if (
                                    delta >= 0.01
                                    and self._old_residue[r, c] > pcfg.contamination_residue_threshold
                                ):
                                    self._contaminated_mask[r, c] = True

        self._safety = SafetyTelemetry(
            peak_die_contact_force_n=max(self._safety.peak_die_contact_force_n, die_f),
            peak_vrm_contact_force_n=max(self._safety.peak_vrm_contact_force_n, vrm_f),
            peak_wipe_contact_force_n=max(self._safety.peak_wipe_contact_force_n, wipe_f_this_step),
        )
        self._stage_audit = StageAudit(
            wipe_tool_grasped=wipe_grasped,
            wipe_contact_verified=wipe_contact_verified,
            syringe_tool_grasped=syringe_grasped,
            dispense_active_verified=dispense_verified,
            unintended_drops=tuple(drops),
        )
        self._prev_grip_cmd = grip_cmd

    def step(self, command: ActionCommand) -> SceneSnapshot:
        """Advance Newton physics by one control step under ``command``."""
        if self._model is None or self._state_0 is None or self._contact_sensor is None or self._handles is None:
            raise RuntimeError("Environment must be reset(seed) before stepping")
        grip_cmd, tool_action = self._apply_command_targets(command)
        die_f_max = 0.0
        vrm_f_max = 0.0
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep()
            self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
            c_forces = self._contact_sensor.total_force.numpy()
            die_f = float(np.linalg.norm(c_forces[self._sensor_rows[self._handles.die_shape_label]]))
            vrm_w_f = float(np.linalg.norm(c_forces[self._sensor_rows[self._handles.vrm_west_shape_label]]))
            vrm_e_f = float(np.linalg.norm(c_forces[self._sensor_rows[self._handles.vrm_east_shape_label]]))
            die_f_max = max(die_f_max, die_f)
            vrm_f_max = max(vrm_f_max, vrm_w_f, vrm_e_f)
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        self._update_sensors_and_paste(grip_cmd, tool_action, die_f_max, vrm_f_max)
        return self.snapshot()

    def _body_pose(self, body_idx: int) -> BodyPose:
        assert self._state_0 is not None
        bq = self._state_0.body_q.numpy()[body_idx]
        yaw, tilt = _quat_to_yaw_and_tilt(bq[3:7])
        return BodyPose(
            pos=(float(bq[0]), float(bq[1]), float(bq[2])),
            yaw_rad=yaw,
            tilt_rad=tilt,
        )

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

        paste_grid = PasteGridState(
            old_residue=tuple(tuple(float(v) for v in row) for row in self._old_residue),
            fresh_thickness_mm=tuple(tuple(float(v) for v in row) for row in self._fresh_thickness),
            off_die_spill_mm=float(self._off_die_spill_mm),
            contaminated_cells=int(np.sum(self._contaminated_mask)),
        )
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=grip_w,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            wipe_tool_pose=self._body_pose(self._handles.wipe_tool_body_idx),
            syringe_tool_pose=self._body_pose(self._handles.syringe_tool_body_idx),
            paste_grid=paste_grid,
            safety=self._safety,
            grasp=self._grasp_state,
            stage_audit=self._stage_audit,
        )

    def evaluate_rubric(self) -> RubricReport:
        """Deterministically evaluate the thermal paste replacement rubric."""
        snap = self.snapshot()
        return evaluate_rubric(snap, self.episode, self._cfg.rubric, snap.safety)
