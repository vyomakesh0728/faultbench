"""Newton simulation environment for Task #20: Multi-fault server diagnosis and restoration.

Single owner of live Newton SolverMuJoCo state, server FRU swap & prismatic breaker
physics, and label-verified SensorContact seating/CPU-keepout/POST-button telemetry.
"""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.cfg import TaskCfg
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.domain import (
    BodyPose,
    EpisodeSpec,
    SceneSnapshot,
    ServerDiagnosticsTelemetry,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.rubric import (
    evaluate_rubric,
    evaluate_subsystem_health,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.scene import (
    ServerRestorationSceneHandles,
    build_server_restoration_model,
)


def _quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


class MultiFaultServerRestorationEnv(NewtonTaskEnv):
    """Dual-arm FR3 multi-fault server diagnosis and restoration environment backed by Newton."""

    task_id = "fault_diagnosis/multi_fault_server_diagnosis_restoration"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: ServerRestorationSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None

        self._bay_sensor: SensorContact | None = None
        self._bay_rows: dict[str, int] = {}
        self._grasp_sensor: SensorContact | None = None
        self._grasp_sense_row: dict[int, int] = {}
        self._grasp_cp_col: dict[int, int] = {}
        self._left_finger_bodies: tuple[int, int] = (-1, -1)
        self._right_finger_bodies: tuple[int, int] = (-1, -1)

        self._telemetry = ServerDiagnosticsTelemetry()
        self._diag_btn_was_pressed = False
        self._left_tracked_body: int | None = None
        self._right_tracked_body: int | None = None
        self._left_loss_streak = 0
        self._right_loss_streak = 0
        self._step_index = 0
        self._sim_time_s = 0.0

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
            self._handles.dimm_in_bay_body_idx,
            self._handles.spare_dimm_body_idx,
            self._handles.fan_in_bay_body_idx,
            self._handles.spare_fan_body_idx,
            self._handles.breaker_body_idx,
        )

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "fault_pair": ep.fault_pair.value,
            "breaker_fault": str(ep.breaker_fault).lower(),
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        return {
            "drops": tel.unintended_drops,
            "diag_runs": tel.diagnostics_run_count,
            "breaker_mm": round(float(tel.breaker_q_m * 1000.0), 2),
            "cpu_f_n": round(float(tel.peak_cpu_keepout_force_n), 3),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        cxy = ep.chassis_xy if ep is not None else self._cfg.workcell.chassis_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.0, -0.02, 0.24),
                distance=1.42,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(cxy[0], cxy[1] - 0.01, 0.05),
                distance=0.48,
                elevation_deg=-36.0,
                azimuth_deg=85.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(cxy[0], cxy[1], 0.05),
                distance=0.46,
                elevation_deg=-36.0,
                azimuth_deg=82.0,
                fovy_deg=42.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase == TaskPhase.INITIAL_DIAGNOSTICS:
            return CameraSpec(
                name="phase_closeup",
                lookat=(ep.diag_btn_xy[0] - 0.02, ep.diag_btn_xy[1], 0.045),
                distance=0.34,
                elevation_deg=-30.0,
                azimuth_deg=110.0,
                fovy_deg=40.0,
            )
        if phase == TaskPhase.DIAGNOSE_AND_RECOVER_DIMM:
            return CameraSpec(
                name="phase_closeup",
                lookat=(ep.dimm_bay_xy[0] - 0.01, ep.dimm_bay_xy[1] - 0.03, 0.055),
                distance=0.44,
                elevation_deg=-28.0,
                azimuth_deg=64.0,
                fovy_deg=42.0,
            )
        if phase == TaskPhase.DIAGNOSE_AND_RECOVER_FAN:
            return CameraSpec(
                name="phase_closeup",
                lookat=(ep.fan_bay_xy[0] + 0.01, ep.fan_bay_xy[1] - 0.03, 0.055),
                distance=0.44,
                elevation_deg=-28.0,
                azimuth_deg=116.0,
                fovy_deg=42.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(ep.chassis_xy[0], ep.chassis_xy[1] - 0.04, 0.05),
            distance=0.40,
            elevation_deg=-30.0,
            azimuth_deg=108.0,
            fovy_deg=40.0,
        )

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        tel = snapshot.telemetry
        phase = infer_task_phase(snapshot)
        phase_labels = {
            TaskPhase.INITIAL_DIAGNOSTICS: "1/5 INITIAL POST DIAGNOSIS",
            TaskPhase.DIAGNOSE_AND_RECOVER_DIMM: "2/5 SWAP FAULTY DIMM",
            TaskPhase.DIAGNOSE_AND_RECOVER_FAN: "3/5 SWAP FAULTY FAN",
            TaskPhase.RESET_POWER_BREAKER: "4/5 RESET POWER BREAKER",
            TaskPhase.RUN_SERVER_DIAGNOSTICS: "5/5 VERIFY SERVER POST",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        post_state = (
            "PASS"
            if tel.diagnostics_passed
            else ("FAIL (FAULTS)" if tel.diagnostics_run_count >= 1 else "PENDING")
        )
        return {
            "phase": phase_labels[phase],
            "phase_key": phase.value,
            "context": f"t={snapshot.sim_time_s:5.2f}s | POST={post_state}",
            "metrics": (
                f"Breaker={tel.breaker_q_m * 1000:.1f}mm | "
                f"CPU_F={tel.peak_cpu_keepout_force_n:.2f}N | "
                f"POST_Runs={tel.diagnostics_run_count} | Drops={tel.unintended_drops}"
            ),
            "status": status,
        }

    def hud_inset(self, snapshot: SceneSnapshot) -> dict[str, object]:
        """Return live server BMC / POST diagnostic status log for the instrument inset."""
        ep = snapshot.episode
        tel = snapshot.telemetry
        if tel.diagnostics_run_count == 0:
            rows = [
                {"text": "SUBSYSTEM      STATUS", "tone": "dim"},
                {"text": "DIMM SLOT A    UNCHECKED", "tone": "dim"},
                {"text": "COOLING FAN    UNCHECKED", "tone": "dim"},
                {"text": "PWR BREAKER    UNCHECKED", "tone": "dim"},
            ]
            footer = "Press POST btn to diagnose"
        else:
            d_ok, f_ok, b_ok, _ = evaluate_subsystem_health(snapshot, ep, self._cfg.rubric)
            rows = [
                {"text": "SUBSYSTEM      STATUS", "tone": "dim"},
                {
                    "text": f"DIMM SLOT A    {'OK' if d_ok else 'FAULT (ECC)'}",
                    "tone": "ok" if d_ok else "fault",
                },
                {
                    "text": f"COOLING FAN    {'OK' if f_ok else 'FAULT (RPM=0)'}",
                    "tone": "ok" if f_ok else "fault",
                },
                {
                    "text": f"PWR BREAKER    {'ENGAGED' if b_ok else 'TRIPPED'}",
                    "tone": "ok" if b_ok else "fault",
                },
            ]
            if tel.diagnostics_passed:
                footer = f"POST #{tel.diagnostics_run_count}: ALL SYSTEMS PASS"
            else:
                footer = f"POST #{tel.diagnostics_run_count}: FAIL - REPAIR FAULTS"
        return {
            "kind": "meter_table",
            "title": "SERVER BMC / POST LOG",
            "width": 258,
            "rows": rows,
            "footer": footer,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_server_restoration_model(self._episode, self._cfg)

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

        self._bay_sensor = SensorContact(
            self._model,
            sensing_shapes=[
                self._handles.dimm_bay_shape_label,
                self._handles.fan_bay_shape_label,
                self._handles.cpu_keepout_shape_label,
                self._handles.diag_btn_shape_label,
            ],
            request_contact_attributes=False,
        )
        self._bay_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._bay_sensor.sensing_indices)
        }

        body_labels = [str(lbl) for lbl in self._model.body_label]

        def _find_arm_fingers(tcp_idx: int) -> tuple[int, int]:
            lo = max(0, tcp_idx - 4)
            hi = min(len(body_labels), tcp_idx + 8)
            lf = next(i for i in range(lo, hi) if "leftfinger" in body_labels[i].lower())
            rf = next(i for i in range(lo, hi) if "rightfinger" in body_labels[i].lower())
            return (lf, rf)

        self._left_finger_bodies = _find_arm_fingers(self._handles.robots.left.tcp_body_idx)
        self._right_finger_bodies = _find_arm_fingers(self._handles.robots.right.tcp_body_idx)

        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[
                self._left_finger_bodies[0],
                self._left_finger_bodies[1],
                self._right_finger_bodies[0],
                self._right_finger_bodies[1],
            ],
            counterpart_bodies=[
                self._handles.dimm_in_bay_body_idx,
                self._handles.spare_dimm_body_idx,
                self._handles.fan_in_bay_body_idx,
                self._handles.spare_fan_body_idx,
            ],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._telemetry = ServerDiagnosticsTelemetry()
        self._diag_btn_was_pressed = False
        self._left_tracked_body = None
        self._right_tracked_body = None
        self._left_loss_streak = 0
        self._right_loss_streak = 0
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = DualArmCommand(
            left_arm_q=self._cfg.robot.left_arm.ready_arm_q,
            left_gripper_width=self._cfg.robot.left_arm.ready_gripper_width,
            right_arm_q=self._cfg.robot.right_arm.ready_arm_q,
            right_gripper_width=self._cfg.robot.right_arm.ready_gripper_width,
        )
        self._apply_command_targets(ready_cmd)
        for _ in range(16):
            self._step_physics_substep()

        # Initialize breaker telemetry from settled joint_q, zeroing contact peaks
        jq = self._state_0.joint_q.numpy()
        q_start = int(self._model.joint_q_start.numpy()[self._handles.breaker_joint_idx])
        self._telemetry = ServerDiagnosticsTelemetry(breaker_q_m=float(jq[q_start]))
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

    def _update_bay_and_diag_telemetry(self) -> None:
        assert (
            self._bay_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
            and self._model is not None
        )
        self._bay_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._bay_sensor.total_force.numpy()
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()

        q_start = int(self._model.joint_q_start.numpy()[self._handles.breaker_joint_idx])
        breaker_q = float(jq[q_start])

        dimm_bay_f = float(np.linalg.norm(forces[self._bay_rows[self._handles.dimm_bay_shape_label]]))
        fan_bay_f = float(np.linalg.norm(forces[self._bay_rows[self._handles.fan_bay_shape_label]]))
        cpu_f = float(np.linalg.norm(forces[self._bay_rows[self._handles.cpu_keepout_shape_label]]))
        diag_f = float(np.linalg.norm(forces[self._bay_rows[self._handles.diag_btn_shape_label]]))

        # Only record spare seating force when the spare module is actually over the bay
        spare_d_dist = math.hypot(
            float(bq[self._handles.spare_dimm_body_idx, 0]) - self._episode.dimm_bay_xy[0],
            float(bq[self._handles.spare_dimm_body_idx, 1]) - self._episode.dimm_bay_xy[1],
        )
        spare_f_dist = math.hypot(
            float(bq[self._handles.spare_fan_body_idx, 0]) - self._episode.fan_bay_xy[0],
            float(bq[self._handles.spare_fan_body_idx, 1]) - self._episode.fan_bay_xy[1],
        )

        dimm_seat_peak = max(
            self._telemetry.dimm_bay_seating_force_n,
            dimm_bay_f if spare_d_dist < 0.025 else 0.0,
        )
        fan_seat_peak = max(
            self._telemetry.fan_bay_seating_force_n,
            fan_bay_f if spare_f_dist < 0.025 else 0.0,
        )
        cpu_peak = max(self._telemetry.peak_cpu_keepout_force_n, cpu_f)
        diag_peak = max(self._telemetry.peak_diag_press_force_n, diag_f)

        diag_runs = self._telemetry.diagnostics_run_count
        diag_passed = self._telemetry.diagnostics_passed

        # Update telemetry before checking subsystem health on POST press
        self._telemetry = ServerDiagnosticsTelemetry(
            breaker_q_m=breaker_q,
            dimm_bay_seating_force_n=dimm_seat_peak,
            fan_bay_seating_force_n=fan_seat_peak,
            peak_cpu_keepout_force_n=cpu_peak,
            peak_diag_press_force_n=diag_peak,
            diagnostics_run_count=diag_runs,
            diagnostics_passed=diag_passed,
            unintended_drops=self._telemetry.unintended_drops,
        )

        btn_pressed = diag_f >= self._cfg.rubric.min_diag_press_force_n
        if btn_pressed and not self._diag_btn_was_pressed:
            diag_runs += 1
            snap_now = self.snapshot()
            d_ok, f_ok, b_ok, _ = evaluate_subsystem_health(snap_now, self._episode, self._cfg.rubric)
            if d_ok and f_ok and b_ok:
                diag_passed = True
            self._telemetry = ServerDiagnosticsTelemetry(
                breaker_q_m=breaker_q,
                dimm_bay_seating_force_n=dimm_seat_peak,
                fan_bay_seating_force_n=fan_seat_peak,
                peak_cpu_keepout_force_n=cpu_peak,
                peak_diag_press_force_n=diag_peak,
                diagnostics_run_count=diag_runs,
                diagnostics_passed=diag_passed,
                unintended_drops=self._telemetry.unintended_drops,
            )
        self._diag_btn_was_pressed = btn_pressed

    def _update_drop_audit(self, command: DualArmCommand) -> None:
        assert self._grasp_sensor is not None and self._state_0 is not None and self._contacts is not None
        assert self._handles is not None
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        net_f = self._grasp_sensor.force_matrix.numpy()

        candidates = (
            self._handles.dimm_in_bay_body_idx,
            self._handles.spare_dimm_body_idx,
            self._handles.fan_in_bay_body_idx,
            self._handles.spare_fan_body_idx,
        )

        def _active_held(fingers: tuple[int, int]) -> int | None:
            r0 = self._grasp_sense_row[fingers[0]]
            r1 = self._grasp_sense_row[fingers[1]]
            for b in candidates:
                col = self._grasp_cp_col[b]
                if float(np.linalg.norm(net_f[r0, col])) > 0.02 and float(np.linalg.norm(net_f[r1, col])) > 0.02:
                    return b
            return None

        drops = self._telemetry.unintended_drops
        lh_held = _active_held(self._left_finger_bodies)
        if lh_held is not None:
            self._left_tracked_body = lh_held
            self._left_loss_streak = 0
        elif self._left_tracked_body is not None:
            if command.left_gripper_width > 0.020:
                self._left_tracked_body = None
                self._left_loss_streak = 0
            else:
                self._left_loss_streak += 1
                if self._left_loss_streak >= 8:
                    drops += 1
                    self._left_tracked_body = None
                    self._left_loss_streak = 0

        rh_held = _active_held(self._right_finger_bodies)
        if rh_held is not None:
            self._right_tracked_body = rh_held
            self._right_loss_streak = 0
        elif self._right_tracked_body is not None:
            if command.right_gripper_width > 0.020:
                self._right_tracked_body = None
                self._right_loss_streak = 0
            else:
                self._right_loss_streak += 1
                if self._right_loss_streak >= 8:
                    drops += 1
                    self._right_tracked_body = None
                    self._right_loss_streak = 0

        if drops != self._telemetry.unintended_drops:
            self._telemetry = ServerDiagnosticsTelemetry(
                breaker_q_m=self._telemetry.breaker_q_m,
                dimm_bay_seating_force_n=self._telemetry.dimm_bay_seating_force_n,
                fan_bay_seating_force_n=self._telemetry.fan_bay_seating_force_n,
                peak_cpu_keepout_force_n=self._telemetry.peak_cpu_keepout_force_n,
                peak_diag_press_force_n=self._telemetry.peak_diag_press_force_n,
                diagnostics_run_count=self._telemetry.diagnostics_run_count,
                diagnostics_passed=self._telemetry.diagnostics_passed,
                unintended_drops=drops,
            )

    def step(self, command: DualArmCommand) -> SceneSnapshot:
        """Advance Newton simulation by one control step under ``command``."""
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")

        self._apply_command_targets(command)
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep()
            self._update_bay_and_diag_telemetry()

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt
        self._update_drop_audit(command)
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        """Return a read-only canonical snapshot of live simulation state."""
        assert (
            self._episode is not None
            and self._state_0 is not None
            and self._handles is not None
        )
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right

        def _body_pose(body_idx: int) -> BodyPose:
            tf = bq[body_idx]
            yaw, tilt = _quat_to_yaw_and_tilt(tf[3:7])
            return BodyPose(
                pos=(float(tf[0]), float(tf[1]), float(tf[2])),
                yaw_rad=yaw,
                tilt_rad=tilt,
            )

        left_q = tuple(float(v) for v in jq[lh.q_start : lh.q_start + 7])
        left_gw = float(0.5 * (jq[lh.q_start + 7] + jq[lh.q_start + 8]))
        right_q = tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7])
        right_gw = float(0.5 * (jq[rh.q_start + 7] + jq[rh.q_start + 8]))

        left_tcp = tuple(float(v) for v in bq[lh.tcp_body_idx, :3])
        right_tcp = tuple(float(v) for v in bq[rh.tcp_body_idx, :3])

        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            left_arm_q=left_q,
            left_gripper_width=left_gw,
            right_arm_q=right_q,
            right_gripper_width=right_gw,
            left_tcp_pos=left_tcp,  # type: ignore[arg-type]
            right_tcp_pos=right_tcp,  # type: ignore[arg-type]
            dimm_in_bay_pose=_body_pose(self._handles.dimm_in_bay_body_idx),
            spare_dimm_pose=_body_pose(self._handles.spare_dimm_body_idx),
            fan_in_bay_pose=_body_pose(self._handles.fan_in_bay_body_idx),
            spare_fan_pose=_body_pose(self._handles.spare_fan_body_idx),
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        """Deterministically evaluate the Task #20 rubric against live physics state."""
        snap = self.snapshot()
        return evaluate_rubric(snap, self.episode, self._cfg.rubric)
