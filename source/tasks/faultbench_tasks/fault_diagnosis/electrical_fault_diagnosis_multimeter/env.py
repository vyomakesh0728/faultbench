"""Newton simulation environment for Task #19: Electrical fault diagnosis using multimeter probes.

Single owner of live Newton SolverMuJoCo state, bimanual multimeter probe contact physics,
and label-verified SensorContact electrical/short-circuit telemetry.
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
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.cfg import TaskCfg
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.domain import (
    BodyPose,
    ElectricalTelemetry,
    EpisodeSpec,
    ProbeAudit,
    SceneSnapshot,
    TaskPhase,
    VoltageRail,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.rubric import (
    evaluate_rubric,
)
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.scene import (
    PROBE_TIP_BOTTOM_LOCAL_Z,
    MultimeterSceneHandles,
    build_multimeter_diagnosis_model,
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


class ElectricalFaultDiagnosisEnv(NewtonTaskEnv):
    """Dual-arm FR3 multimeter electrical fault diagnosis environment backed by Newton SolverMuJoCo."""

    task_id = "fault_diagnosis/electrical_fault_diagnosis_multimeter"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: MultimeterSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None

        self._pad_sensor: SensorContact | None = None
        self._pad_rows: dict[str, int] = {}
        self._grasp_sensor: SensorContact | None = None
        self._grasp_sense_row: dict[int, int] = {}
        self._grasp_cp_col: dict[int, int] = {}
        self._left_finger_bodies: tuple[int, int] = (-1, -1)
        self._right_finger_bodies: tuple[int, int] = (-1, -1)

        self._probed_readings: dict[str, float] = {}
        self._rail_contact_steps: dict[str, int] = {}
        self._electrical = ElectricalTelemetry()
        self._probe_audit = ProbeAudit()
        self._left_holding = False
        self._right_holding = False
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
        return (self._handles.black_probe_body_idx, self._handles.red_probe_body_idx)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "faulty_rail": ep.faulty_rail.value,
            "fault_type": ep.fault_type.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        el = snapshot.electrical
        return {
            "shorts": el.short_circuit_count,
            "drops": snapshot.probe_audit.unintended_drops,
            "peak_probe_n": round(float(el.peak_probe_force_n), 3),
            "rails_probed": len(el.probed_readings_v or {}),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        pcb_xy = ep.pcb_xy if ep is not None else self._cfg.workcell.pcb_xy
        console_xy = ep.console_xy if ep is not None else self._cfg.workcell.console_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.0, -0.02, 0.24),
                distance=1.38,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(pcb_xy[0], pcb_xy[1] - 0.02, 0.06),
                distance=0.46,
                elevation_deg=-36.0,
                azimuth_deg=85.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(pcb_xy[0], pcb_xy[1], 0.06),
                distance=0.42,
                elevation_deg=-36.0,
                azimuth_deg=78.0,
                fovy_deg=42.0,
            ),
            "console_closeup": CameraSpec(
                name="console_closeup",
                lookat=(console_xy[0], console_xy[1] + 0.01, 0.05),
                distance=0.38,
                elevation_deg=-38.0,
                azimuth_deg=85.0,
                fovy_deg=42.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase == TaskPhase.PICK_PROBES:
            return CameraSpec(
                name="phase_closeup",
                lookat=(0.0, -0.115, 0.08),
                distance=0.62,
                elevation_deg=-32.0,
                azimuth_deg=90.0,
                fovy_deg=44.0,
            )
        if phase in (TaskPhase.PLACE_GND_PROBE, TaskPhase.PROBE_RAILS):
            return CameraSpec(
                name="phase_closeup",
                lookat=(ep.pcb_xy[0] + 0.01, ep.pcb_xy[1], 0.055),
                distance=0.38,
                elevation_deg=-28.0,
                azimuth_deg=112.0,
                fovy_deg=40.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(ep.console_xy[0], ep.console_xy[1] + 0.01, 0.050),
            distance=0.34,
            elevation_deg=-30.0,
            azimuth_deg=112.0,
            fovy_deg=40.0,
        )

    def hud_inset(self, snapshot: SceneSnapshot) -> dict[str, object]:
        """Return persistent multimeter rail measurement log for the instrument inset."""
        ep = snapshot.episode
        el = snapshot.electrical
        probed = el.probed_readings_v or {}
        rows: list[dict[str, str]] = [
            {"text": "RAIL      NOM    MEAS   STATUS", "tone": "dim"},
        ]
        for tp in ep.rail_points:
            rail_name = tp.pad_id.removeprefix("TP_").ljust(6)
            nom_s = f"{tp.nominal_volts:5.2f}V"
            if tp.pad_id in probed:
                meas = float(probed[tp.pad_id])
                abnormal = abs(meas - tp.nominal_volts) > 0.15 * tp.nominal_volts
                status_s = "FAULT!" if abnormal else "OK"
                tone = "fault" if abnormal else "ok"
                meas_s = f"{meas:5.2f}V"
            else:
                meas_s = "  --- "
                status_s = "WAIT"
                tone = "dim"
            rows.append({"text": f"{rail_name}  {nom_s} {meas_s}  {status_s}", "tone": tone})

        gnd_s = "GND:OK" if el.gnd_contact_established else "GND:--"
        loc_s = f"SEL:{el.localized_fault_rail}" if el.localized_fault_rail else "SCANNING"
        return {
            "kind": "meter_table",
            "title": "DIGITAL MULTIMETER LOG",
            "width": 272,
            "rows": rows,
            "footer": f"{gnd_s} | {loc_s}",
        }

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        el = snapshot.electrical
        phase = infer_task_phase(snapshot)
        phase_labels = {
            TaskPhase.PICK_PROBES: "1/4 PICK MULTIMETER PROBES",
            TaskPhase.PLACE_GND_PROBE: "2/4 PLACE BLACK COM ON GND",
            TaskPhase.PROBE_RAILS: "3/4 PROBE VOLTAGE RAILS",
            TaskPhase.CONFIRM_DIAGNOSIS: "4/4 CONFIRM FAULT RAIL",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        v_str = "--" if el.measured_voltage_v is None else f"{el.measured_voltage_v:.2f}V"
        return {
            "phase": phase_labels[phase],
            "phase_key": phase.value,
            "context": (
                f"t={snapshot.sim_time_s:5.2f}s | fault={ep.faulty_rail.value} ({ep.fault_type.value}) | "
                f"active={el.active_rail or '--'} ({v_str})"
            ),
            "metrics": (
                f"GND={'OK' if el.gnd_contact_established else '--'} | "
                f"Probed={len(el.probed_readings_v or {})}/4 | "
                f"Loc={el.localized_fault_rail or '--'} | "
                f"Shorts={el.short_circuit_count} | Force={el.peak_probe_force_n:.2f}N"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_multimeter_diagnosis_model(self._episode, self._cfg)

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

        sensing_shapes = [
            self._handles.gnd_shape_label,
            *self._handles.rail_shape_labels.values(),
            *self._handles.short_bus_shape_labels,
            *self._handles.diag_pad_shape_labels.values(),
        ]
        self._pad_sensor = SensorContact(
            self._model,
            sensing_shapes=sensing_shapes,
            request_contact_attributes=False,
        )
        self._pad_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._pad_sensor.sensing_indices)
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
                self._handles.black_probe_body_idx,
                self._handles.red_probe_body_idx,
            ],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._probed_readings = {}
        self._rail_contact_steps = {}
        self._electrical = ElectricalTelemetry()
        self._probe_audit = ProbeAudit()
        self._left_holding = False
        self._right_holding = False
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
        self._electrical = ElectricalTelemetry()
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

    def _probe_tip_world(self, bq: np.ndarray, body_idx: int) -> np.ndarray:
        tf = bq[body_idx]
        p = tf[:3].astype(np.float64)
        q = tf[3:7].astype(np.float64)
        return p + _quat_rotate_vec(q, np.array([0.0, 0.0, PROBE_TIP_BOTTOM_LOCAL_Z], dtype=np.float64))

    def _update_electrical_telemetry(self) -> None:
        assert (
            self._pad_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
        )
        self._pad_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._pad_sensor.total_force.numpy()
        bq = self._state_0.body_q.numpy()

        black_tip = self._probe_tip_world(bq, self._handles.black_probe_body_idx)
        red_tip = self._probe_tip_world(bq, self._handles.red_probe_body_idx)

        min_f = self._cfg.rubric.min_probe_contact_force_n
        gnd_f = float(np.linalg.norm(forces[self._pad_rows[self._handles.gnd_shape_label]]))
        gnd_near = math.hypot(
            black_tip[0] - self._episode.gnd_pad_xy[0],
            black_tip[1] - self._episode.gnd_pad_xy[1],
        ) < 0.030
        gnd_now = (gnd_f >= min_f) and gnd_near

        peak_probe_f = max(self._electrical.peak_probe_force_n, gnd_f if gnd_near else 0.0)
        peak_gnd_f = max(self._electrical.gnd_contact_force_n, gnd_f if gnd_near else 0.0)
        gnd_established = self._electrical.gnd_contact_established or gnd_now

        # Short-circuit busbar monitoring
        peak_short_f = self._electrical.peak_short_bus_force_n
        short_events = self._electrical.short_circuit_count
        bus_hit_now = False
        for bus_lbl in self._handles.short_bus_shape_labels:
            bf = float(np.linalg.norm(forces[self._pad_rows[bus_lbl]]))
            peak_short_f = max(peak_short_f, bf)
            if bf > self._cfg.rubric.max_short_bus_force_n:
                bus_hit_now = True

        # Voltage rail probing
        active_rail: str | None = None
        measured_v: float | None = None
        rails_touched_now: list[VoltageRail] = []
        for rail in VoltageRail:
            lbl = self._handles.rail_shape_labels[rail]
            rf = float(np.linalg.norm(forces[self._pad_rows[lbl]]))
            tp = self._episode.rail_spec(rail)
            red_near = math.hypot(red_tip[0] - tp.world_xy[0], red_tip[1] - tp.world_xy[1]) < 0.028
            if rf >= min_f:
                rails_touched_now.append(rail)
                if red_near:
                    peak_probe_f = max(peak_probe_f, rf)
                    if gnd_now:
                        active_rail = rail.value
                        measured_v = tp.actual_volts
                        self._rail_contact_steps[rail.value] = self._rail_contact_steps.get(rail.value, 0) + 1
                        if self._rail_contact_steps[rail.value] >= self._cfg.rubric.min_probed_steps_for_reading:
                            self._probed_readings[rail.value] = tp.actual_volts

        if bus_hit_now or len(rails_touched_now) >= 2:
            short_events += 1

        faulty_detected = (
            self._electrical.faulty_rail_detected
            or (self._episode.faulty_rail.value in self._probed_readings)
        )

        # Physical diagnostic confirmation pad press
        localized_rail = self._electrical.localized_fault_rail
        peak_diag_f = self._electrical.peak_diag_press_force_n
        for rail in VoltageRail:
            lbl = self._handles.diag_pad_shape_labels[rail]
            df = float(np.linalg.norm(forces[self._pad_rows[lbl]]))
            pad_xy = self._episode.diag_pads[rail]
            red_near_diag = math.hypot(red_tip[0] - pad_xy[0], red_tip[1] - pad_xy[1]) < 0.030
            if df >= self._cfg.rubric.min_diag_press_force_n and red_near_diag:
                peak_diag_f = max(peak_diag_f, df)
                localized_rail = rail.value

        self._electrical = ElectricalTelemetry(
            gnd_contact_established=gnd_established,
            gnd_contact_force_n=peak_gnd_f,
            active_rail=active_rail,
            measured_voltage_v=measured_v,
            probed_readings_v=dict(self._probed_readings),
            faulty_rail_detected=faulty_detected,
            localized_fault_rail=localized_rail,
            short_circuit_count=short_events,
            peak_short_bus_force_n=peak_short_f,
            peak_probe_force_n=peak_probe_f,
            peak_diag_press_force_n=peak_diag_f,
        )

    def _update_grasp_audit(self, command: DualArmCommand) -> None:
        assert self._grasp_sensor is not None and self._state_0 is not None and self._contacts is not None
        assert self._handles is not None
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        net_f = self._grasp_sensor.force_matrix.numpy()

        def _pair_force(fingers: tuple[int, int], body: int) -> tuple[float, float]:
            r0 = self._grasp_sense_row[fingers[0]]
            r1 = self._grasp_sense_row[fingers[1]]
            col = self._grasp_cp_col[body]
            return float(np.linalg.norm(net_f[r0, col])), float(np.linalg.norm(net_f[r1, col]))

        lf0, lf1 = _pair_force(self._left_finger_bodies, self._handles.black_probe_body_idx)
        rf0, rf1 = _pair_force(self._right_finger_bodies, self._handles.red_probe_body_idx)

        left_bilateral = (lf0 > 0.02 and lf1 > 0.02)
        right_bilateral = (rf0 > 0.02 and rf1 > 0.02)

        black_grasped = self._probe_audit.black_probe_grasped or left_bilateral
        red_grasped = self._probe_audit.red_probe_grasped or right_bilateral
        drops = self._probe_audit.unintended_drops

        if left_bilateral:
            self._left_holding = True
            self._left_loss_streak = 0
        elif self._left_holding:
            if command.left_gripper_width > 0.022:
                self._left_holding = False
                self._left_loss_streak = 0
            else:
                self._left_loss_streak += 1
                if self._left_loss_streak >= 8:
                    drops += 1
                    self._left_holding = False
                    self._left_loss_streak = 0

        if right_bilateral:
            self._right_holding = True
            self._right_loss_streak = 0
        elif self._right_holding:
            if command.right_gripper_width > 0.022:
                self._right_holding = False
                self._right_loss_streak = 0
            else:
                self._right_loss_streak += 1
                if self._right_loss_streak >= 8:
                    drops += 1
                    self._right_holding = False
                    self._right_loss_streak = 0

        self._probe_audit = ProbeAudit(
            black_probe_grasped=black_grasped,
            red_probe_grasped=red_grasped,
            unintended_drops=drops,
        )

    def step(self, command: DualArmCommand) -> SceneSnapshot:
        """Advance Newton simulation by one control step under ``command``."""
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")

        self._apply_command_targets(command)
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep()
            self._update_electrical_telemetry()

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt
        self._update_grasp_audit(command)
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
            black_probe_pose=_body_pose(self._handles.black_probe_body_idx),
            red_probe_pose=_body_pose(self._handles.red_probe_body_idx),
            electrical=self._electrical,
            probe_audit=self._probe_audit,
        )

    def evaluate_rubric(self) -> RubricReport:
        """Deterministically evaluate the Task #19 rubric against live physics state."""
        snap = self.snapshot()
        return evaluate_rubric(snap, self.episode, self._cfg.rubric)
