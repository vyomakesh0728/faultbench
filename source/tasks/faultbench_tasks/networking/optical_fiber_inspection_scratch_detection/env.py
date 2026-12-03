"""Newton simulation environment for Task #18: Optical Fiber Inspection & Scratch Detection."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.networking.common import quat_rotate_vec, quat_to_yaw_and_tilt
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.cfg import TaskCfg
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.domain import (
    BodyPose,
    DefectClass,
    EpisodeSpec,
    InspectionTelemetry,
    SceneSnapshot,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.rubric import (
    evaluate_rubric,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.scene import (
    FiberInspectionSceneHandles,
    SCOPE_LENS_TIP_LOCAL_Z,
    build_fiber_inspection_model,
)


class OpticalFiberInspectionEnv(NewtonTaskEnv):
    """Single-arm FR3 active-vision optical fiber inspection environment in Newton SolverMuJoCo."""

    task_id = "networking/optical_fiber_inspection_scratch_detection"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: FiberInspectionSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._contact_sensor: SensorContact | None = None
        self._sensor_rows: dict[str, int] = {}
        self._telemetry = InspectionTelemetry()
        self._port_dwell_counts: dict[str, int] = {}
        self._best_focus: dict[str, float] = {}
        self._pressed_classes: list[DefectClass] = []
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
        return (self._handles.scope_body_idx,)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "defect_class": ep.defect_class.value,
            "defect_port": ep.defect_port_id,
            "fiber_type": ep.fiber_type.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        return {
            "scanned": len(tel.ports_scanned),
            "loc_mm": round(float(tel.localization_xy_error_m * 1000.0), 2),
            "focus": round(float(tel.localization_focus_quality), 3),
            "ferrule_n": round(float(tel.peak_ferrule_contact_force_n), 3),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        px, py = ep.fiber_panel_xy if ep is not None else (0.045, 0.0)
        return {
            "wide": CameraSpec("wide", (-0.06, 0.0, 0.22), 1.18, -30.0, 90.0, 45.0),
            "closeup": CameraSpec("closeup", (px, py, 0.055), 0.42, -34.0, 74.0, 42.0),
            "phase_closeup": CameraSpec("phase_closeup", (px, py, 0.055), 0.36, -32.0, 72.0, 40.0),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase == TaskPhase.PICK_SCOPE:
            return CameraSpec("phase_closeup", (ep.scope_dock_xy[0], ep.scope_dock_xy[1], 0.055), 0.30, -26.0, 64.0, 40.0)
        if phase in (TaskPhase.SCAN_FERRULES, TaskPhase.LOCALIZE_DEFECT):
            return CameraSpec("phase_closeup", (ep.fiber_panel_xy[0], ep.fiber_panel_xy[1], 0.052), 0.28, -24.0, 118.0, 38.0)
        return CameraSpec("phase_closeup", (ep.console_xy[0], ep.console_xy[1], 0.045), 0.32, -28.0, 114.0, 40.0)

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        labels = {
            TaskPhase.PICK_SCOPE: "1/4 PICK OPTICAL SCOPE",
            TaskPhase.SCAN_FERRULES: "2/4 ACTIVE-VISION FERRULE SCAN",
            TaskPhase.LOCALIZE_DEFECT: f"3/4 LOCALIZE DEFECT ({ep.defect_port_id})",
            TaskPhase.CLASSIFY_DEFECT: f"4/4 CLASSIFY ({ep.defect_class.value.upper()})",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric, self._cfg.optics)
            ok_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {ok_n}/{len(rep.criteria)}"
        tel = snapshot.telemetry
        return {
            "phase": labels[phase],
            "phase_key": phase.value,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.fiber_type.value} | Keys: SCRATCH / CHIP / CONTAM",
            "metrics": (
                f"Scanned={len(tel.ports_scanned)}/3  |  "
                f"Focus={tel.localization_focus_quality:.2f}  |  "
                f"LocErr={tel.localization_xy_error_m * 1000:4.1f}mm  |  "
                f"FerruleF={tel.peak_ferrule_contact_force_n:.2f}N"
            ),
            "status": status,
        }

    def hud_inset(self, snapshot: SceneSnapshot) -> dict[str, object]:
        """Return live magnified optical end-face inspection view driven by lens alignment."""
        ep = snapshot.episode
        tel = snapshot.telemetry
        lx, ly, lz = snapshot.lens_tip_pos
        focus_map = dict(tel.best_focus_quality_by_port)

        # Show live port under the scope lens, or hold the localized defect view during classification
        active_port = None
        best_dist = 0.026
        for port in ep.ports:
            d = math.hypot(lx - port.world_xy[0], ly - port.world_xy[1])
            if d < best_dist and (lz - port.top_z) <= 0.085:
                best_dist = d
                active_port = port

        if active_port is None and tel.localization_triggered and tel.localized_port_id is not None:
            for port in ep.ports:
                if port.port_id == tel.localized_port_id:
                    active_port = port
                    break

        defect_map = {
            DefectClass.CORE_SCRATCH: "scratch",
            DefectClass.CONTAMINATION: "contamination",
            DefectClass.CLADDING_CHIP: "pit_chip",
        }
        if active_port is None:
            defect_key = "idle"
            line1 = f"Scanned: {len(tel.ports_scanned)}/3 ports"
            line2 = "Aligning scope..."
        else:
            f_q = focus_map.get(active_port.port_id, tel.localization_focus_quality)
            if active_port.has_defect and active_port.defect_class is not None:
                defect_key = defect_map[active_port.defect_class]
                cls_label = active_port.defect_class.value.upper()
            else:
                defect_key = "none"
                cls_label = "CLEAN PASS"
            line1 = f"{active_port.port_id.upper()} | Focus {f_q:.2f}"
            if tel.pressed_classes:
                line2 = f"Selected: {tel.pressed_classes[-1].value.upper()}"
            else:
                line2 = f"Finding: {cls_label}"

        return {
            "kind": "optical_scope",
            "title": "FIBER END-FACE SCOPE",
            "defect": defect_key,
            "line1": line1,
            "line2": line2,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Single-FR3 optical inspection scene."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_fiber_inspection_model(self._episode, self._cfg)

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

        sensing_labels = list(self._handles.ferrule_shape_labels) + [
            lbl for _, lbl in self._handles.button_shape_labels
        ]
        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=sensing_labels,
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._port_dwell_counts = {p.port_id: 0 for p in self._episode.ports}
        self._best_focus = {p.port_id: 0.0 for p in self._episode.ports}
        self._pressed_classes = []
        self._telemetry = InspectionTelemetry(
            best_focus_quality_by_port=tuple((p.port_id, 0.0) for p in self._episode.ports)
        )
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
            self._step_physics_substep()
        self._telemetry = InspectionTelemetry(
            best_focus_quality_by_port=tuple((p.port_id, 0.0) for p in self._episode.ports)
        )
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

    def _lens_tip_world(self, bq: np.ndarray) -> tuple[np.ndarray, float]:
        assert self._handles is not None
        row = bq[self._handles.scope_body_idx]
        p = row[:3].astype(np.float64)
        q = row[3:7].astype(np.float64)
        tip = p + quat_rotate_vec(q, np.array([0.0, 0.0, SCOPE_LENS_TIP_LOCAL_Z], dtype=np.float64))
        _, tilt = quat_to_yaw_and_tilt(q)
        return tip, tilt

    def _focus_quality(self, lens_tip: np.ndarray, tilt: float, port_xy: tuple[float, float], port_top_z: float) -> tuple[float, float]:
        opt = self._cfg.optics
        xy_err = math.hypot(float(lens_tip[0]) - port_xy[0], float(lens_tip[1]) - port_xy[1])
        standoff = float(lens_tip[2]) - port_top_z
        z_err = abs(standoff - opt.optimal_standoff_z_m)
        if standoff < 0.002:
            return 0.0, xy_err
        q_xy = max(0.0, 1.0 - (xy_err / (2.0 * opt.max_focus_xy_error_m)) ** 2)
        q_z = max(0.0, 1.0 - (z_err / (2.0 * opt.max_focus_z_error_m)) ** 2)
        q_tilt = max(0.0, 1.0 - (tilt / (2.0 * opt.max_focus_tilt_rad)) ** 2)
        return float(q_xy * q_z * q_tilt), xy_err

    def _update_telemetry(self, tool_action: float, is_control_step_end: bool) -> None:
        assert (
            self._contact_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
        )
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()

        ferrule_f = max(
            float(np.linalg.norm(forces[self._sensor_rows[lbl]]))
            for lbl in self._handles.ferrule_shape_labels
        )
        peak_ferrule = max(self._telemetry.peak_ferrule_contact_force_n, ferrule_f)

        peak_btn_f = self._telemetry.peak_button_force_n
        for dcls, lbl in self._handles.button_shape_labels:
            bf = float(np.linalg.norm(forces[self._sensor_rows[lbl]]))
            peak_btn_f = max(peak_btn_f, bf)
            if bf >= self._cfg.rubric.min_button_press_force_n and dcls not in self._pressed_classes:
                self._pressed_classes.append(dcls)

        bq = self._state_0.body_q.numpy()
        scope_p = bq[self._handles.scope_body_idx, :3].astype(np.float64)
        lens_tip, tilt = self._lens_tip_world(bq)

        scope_picked = self._telemetry.scope_picked or (float(scope_p[2]) > self._episode.scope_dock_z + 0.055)

        loc_triggered = self._telemetry.localization_triggered
        loc_port = self._telemetry.localized_port_id
        loc_xy_err = self._telemetry.localization_xy_error_m
        loc_focus = self._telemetry.localization_focus_quality

        if is_control_step_end and scope_picked:
            opt = self._cfg.optics
            best_port_now: tuple[str, float, float] | None = None
            for port in self._episode.ports:
                fq, xy_err = self._focus_quality(lens_tip, tilt, port.world_xy, port.top_z)
                if fq > self._best_focus[port.port_id]:
                    self._best_focus[port.port_id] = fq
                if fq >= opt.min_focus_quality and xy_err <= opt.max_focus_xy_error_m:
                    self._port_dwell_counts[port.port_id] += 1
                if best_port_now is None or xy_err < best_port_now[2]:
                    best_port_now = (port.port_id, fq, xy_err)

            if tool_action > 0.5 and best_port_now is not None and not loc_triggered:
                loc_triggered = True
                loc_port = best_port_now[0]
                loc_focus = best_port_now[1]
                loc_xy_err = best_port_now[2]

        scanned = tuple(
            p.port_id
            for p in self._episode.ports
            if self._port_dwell_counts[p.port_id] >= self._cfg.optics.min_scan_dwell_steps
        )
        self._telemetry = InspectionTelemetry(
            scope_picked=scope_picked,
            ports_scanned=scanned,
            best_focus_quality_by_port=tuple((p.port_id, self._best_focus[p.port_id]) for p in self._episode.ports),
            localization_triggered=loc_triggered,
            localized_port_id=loc_port,
            localization_xy_error_m=loc_xy_err,
            localization_focus_quality=loc_focus,
            pressed_classes=tuple(self._pressed_classes),
            peak_button_force_n=peak_btn_f,
            peak_ferrule_contact_force_n=peak_ferrule,
        )

    def step(self, command: ActionCommand) -> SceneSnapshot:
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")
        tool_action = self._apply_command_targets(command)
        n_sub = self._cfg.sim.substeps
        for sub_idx in range(n_sub):
            self._step_physics_substep()
            self._update_telemetry(tool_action, is_control_step_end=(sub_idx == n_sub - 1))
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        if self._state_0 is None or self._handles is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling snapshot()")
        bq = self._state_0.body_q.numpy()
        tcp = bq[self._handles.arm.tcp_body_idx, :3]
        srow = bq[self._handles.scope_body_idx]
        yaw, tilt = quat_to_yaw_and_tilt(srow[3:7])
        lens_tip, _ = self._lens_tip_world(bq)
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            scope_pose=BodyPose(
                pos=(float(srow[0]), float(srow[1]), float(srow[2])),
                quat_xyzw=(float(srow[3]), float(srow[4]), float(srow[5]), float(srow[6])),
                yaw_rad=yaw,
                tilt_rad=tilt,
            ),
            lens_tip_pos=(float(lens_tip[0]), float(lens_tip[1]), float(lens_tip[2])),
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        snap = self.snapshot()
        return evaluate_rubric(snap, snap.episode, self._cfg.rubric, self._cfg.optics)
