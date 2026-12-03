"""Newton simulation environment for Task #5: capacitor replacement and microsoldering."""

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
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.cfg import TaskCfg
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.domain import (
    CapObservation,
    EpisodeSpec,
    SceneSnapshot,
    SolderTelemetry,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.rubric import evaluate_rubric
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.scene import (
    CapacitorSceneHandles,
    build_capacitor_repair_model,
)


class CapacitorReplacementMicrosolderingEnv(NewtonTaskEnv):
    """Single-arm FR3 capacitor replacement & microsoldering environment backed by Newton SolverMuJoCo."""

    task_id = "pcb_repair/capacitor_replacement_microsoldering"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: CapacitorSceneHandles | None = None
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
        self._solder = SolderTelemetry()
        self._damaged_cap_grasped = False
        self._fresh_cap_grasped = False
        self._iron_grasped = False
        self._tracked_obj: str | None = None
        self._unintended_drops = 0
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
            self._handles.damaged_cap_body_idx,
            *(h.body_idx for h in self._handles.fresh_caps),
            self._handles.iron_body_idx,
        )

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        return {
            "site": snapshot.episode.target_site_id.value,
            "rating": snapshot.episode.required_rating.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        return {
            "solder_f_n": round(float(snapshot.solder.peak_solder_contact_force_n), 3),
            "ic_f_n": round(float(snapshot.solder.peak_ic_contact_force_n), 3),
            "bridge": int(snapshot.solder.solder_bridge_detected),
            "drops": snapshot.unintended_drops,
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        px, py = ep.pcb_xy if ep is not None else (0.06, 0.05)
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.06, -0.02, 0.20),
                distance=1.24,
                elevation_deg=-28.0,
                azimuth_deg=86.0,
                fovy_deg=44.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(px, py, 0.032),
                distance=0.28,
                elevation_deg=-26.0,
                azimuth_deg=118.0,
                fovy_deg=38.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(px, py, 0.032),
                distance=0.25,
                elevation_deg=-24.0,
                azimuth_deg=118.0,
                fovy_deg=38.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        sx, sy = ep.target_site_xy
        tx, ty = ep.tray_xy
        ix, iy = ep.iron_dock_xy
        tcp = snapshot.tcp_pos
        d_tray = math.hypot(tcp[0] - tx, tcp[1] - ty)
        d_iron = math.hypot(tcp[0] - ix, tcp[1] - iy)
        d_site = math.hypot(tcp[0] - sx, tcp[1] - sy)
        if d_tray < min(d_site, d_iron) and d_tray < 0.14:
            return CameraSpec(
                name="phase_closeup",
                lookat=(tx, ty, 0.032),
                distance=0.32,
                elevation_deg=-28.0,
                azimuth_deg=110.0,
                fovy_deg=40.0,
            )
        if d_iron < min(d_site, d_tray) and d_iron < 0.12 and not (
            snapshot.solder.anode_soldered and snapshot.solder.cathode_soldered and tcp[2] > 0.20
        ):
            return CameraSpec(
                name="phase_closeup",
                lookat=(ix, iy, 0.055),
                distance=0.30,
                elevation_deg=-26.0,
                azimuth_deg=60.0,
                fovy_deg=40.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(sx, sy, self._cfg.workcell.pcb_top_z + 0.012),
            distance=0.24,
            elevation_deg=-24.0,
            azimuth_deg=120.0,
            fovy_deg=38.0,
        )

    def visual_state_updates(self, snapshot: SceneSnapshot) -> dict[str, tuple[float, float, float, float]]:
        """Render visible shiny silver solder fillets once each capacitor terminal is soldered."""
        s = snapshot.solder
        fillet_rgba = (0.90, 0.24, 0.20, 0.96) if s.solder_bridge_detected else (0.86, 0.91, 0.96, 0.98)
        hidden = (0.86, 0.91, 0.96, 0.0)
        return {
            "/pcb/anode_solder_fillet": fillet_rgba if s.anode_soldered else hidden,
            "/pcb/cathode_solder_fillet": fillet_rgba if s.cathode_soldered else hidden,
        }

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        s = snapshot.solder
        both = s.anode_soldered and s.cathode_soldered
        if both and snapshot.tcp_pos[2] > 0.18:
            phase = "VERIFIED COMPLETE"
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        elif s.anode_soldered or s.cathode_soldered or snapshot.iron_grasped:
            phase = "RETURN IRON" if both else "SOLDER TERMINALS"
            status = ""
        elif snapshot.fresh_cap_grasped:
            phase = "PLACE FRESH CAP"
            status = ""
        else:
            phase = "REMOVE DAMAGED CAP"
            status = ""
        cont = "PASS" if (both and not s.solder_bridge_detected) else ("SHORT" if s.solder_bridge_detected else "OPEN")
        return {
            "phase": phase,
            "phase_key": phase,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.target_site_id.value} | {ep.required_rating.value}",
            "metrics": (
                f"Anode {'OK' if s.anode_soldered else '--'}  |  Cathode {'OK' if s.cathode_soldered else '--'}  |  "
                f"Continuity {cont}  |  SolderF {s.peak_solder_contact_force_n:4.2f} N"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_capacitor_repair_model(self._episode, self._cfg)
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
            self._handles.anode_pad_label,
            self._handles.cathode_pad_label,
            *self._handles.ic_keepout_labels,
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
        counterparts = [
            self._handles.damaged_cap_body_idx,
            *(h.body_idx for h in self._handles.fresh_caps),
            self._handles.iron_body_idx,
        ]
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._finger_bodies[0], self._finger_bodies[1]],
            counterpart_bodies=counterparts,
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._solder = SolderTelemetry()
        self._damaged_cap_grasped = False
        self._fresh_cap_grasped = False
        self._iron_grasped = False
        self._tracked_obj = None
        self._unintended_drops = 0
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = make_single_fr3_ready_command(self._cfg.mount)
        apply_single_fr3_targets(self._control, self._handles.arm, extract_single_arm_command(ready_cmd))
        for _ in range(12):
            self._step_physics_substep(tool_action=0.0, track_solder=False)
        self._solder = SolderTelemetry()
        return self.snapshot()

    def _iron_tip_world_pos(self, bq: np.ndarray) -> np.ndarray:
        assert self._handles is not None
        row = bq[self._handles.iron_body_idx]
        p = row[:3].astype(np.float64)
        q = row[3:7].astype(np.float64)
        # Tip bottom is at local z = -0.046 m
        v = np.array([0.0, 0.0, -0.046], dtype=np.float64)
        qv = q[:3]
        qw = float(q[3])
        t = 2.0 * np.cross(qv, v)
        return p + v + qw * t + np.cross(qv, t)

    def _step_physics_substep(self, tool_action: float, track_solder: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None and self._handles is not None
        assert self._contact_sensor is not None and self._episode is not None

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

        if not track_solder:
            return

        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()
        anode_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.anode_pad_label]]))
        cathode_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.cathode_pad_label]]))
        ic_f = max(
            float(np.linalg.norm(forces[self._sensor_rows[lbl]]))
            for lbl in self._handles.ic_keepout_labels
        )

        bq = self._state_0.body_q.numpy()
        tip = self._iron_tip_world_pos(bq)
        ep = self._episode
        pcb_top = self._cfg.workcell.pcb_top_z

        anode_soldered = self._solder.anode_soldered
        cathode_soldered = self._solder.cathode_soldered
        bridge = self._solder.solder_bridge_detected
        peak_solder_f = self._solder.peak_solder_contact_force_n

        # Heated micro-soldering iron active (tool_action >= 0.5)
        if tool_action >= 0.5 and self._iron_grasped and tip[2] <= pcb_top + 0.018:
            d_anode = math.hypot(tip[0] - ep.anode_pad_xy[0], tip[1] - ep.anode_pad_xy[1])
            d_cathode = math.hypot(tip[0] - ep.cathode_pad_xy[0], tip[1] - ep.cathode_pad_xy[1])
            d_center = math.hypot(tip[0] - ep.target_site_xy[0], tip[1] - ep.target_site_xy[1])

            if d_anode <= 0.0085 and anode_f >= self._cfg.rubric.min_solder_force_n:
                anode_soldered = True
                peak_solder_f = max(peak_solder_f, anode_f)
            if d_cathode <= 0.0085 and cathode_f >= self._cfg.rubric.min_solder_force_n:
                cathode_soldered = True
                peak_solder_f = max(peak_solder_f, cathode_f)

            # Dragging heated iron across the inter-pad gap at board/cap height creates a solder bridge
            if d_center <= 0.0058 and tip[2] <= pcb_top + 0.022:
                bridge = True

        self._solder = SolderTelemetry(
            anode_soldered=anode_soldered,
            cathode_soldered=cathode_soldered,
            solder_bridge_detected=bridge,
            peak_solder_contact_force_n=peak_solder_f,
            peak_ic_contact_force_n=max(self._solder.peak_ic_contact_force_n, ic_f),
        )

    def _update_grasp_audit(self, grip_cmd: float) -> None:
        assert self._grasp_sensor is not None and self._state_0 is not None
        assert self._contacts is not None and self._handles is not None
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        net_f = self._grasp_sensor.force_matrix.numpy()
        r0 = self._grasp_sense_row[self._finger_bodies[0]]
        r1 = self._grasp_sense_row[self._finger_bodies[1]]
        bq = self._state_0.body_q.numpy()
        tcp = bq[self._handles.arm.tcp_body_idx, :3]

        objs: list[tuple[str, int]] = [
            ("damaged_cap", self._handles.damaged_cap_body_idx),
            *((h.cap_id, h.body_idx) for h in self._handles.fresh_caps),
            ("iron", self._handles.iron_body_idx),
        ]
        held: str | None = None
        for name, b_idx in objs:
            col = self._grasp_cp_col[b_idx]
            f0 = float(np.linalg.norm(net_f[r0, col]))
            f1 = float(np.linalg.norm(net_f[r1, col]))
            dist = float(np.linalg.norm(bq[b_idx, :3] - tcp))
            if (f0 > 0.05 and f1 > 0.05) or (grip_cmd < 0.015 and dist < 0.025):
                held = name
                if name == "damaged_cap":
                    self._damaged_cap_grasped = True
                elif name == "iron":
                    self._iron_grasped = True
                else:
                    self._fresh_cap_grasped = True
                break

        if held is not None:
            self._tracked_obj = held
        elif self._tracked_obj is not None:
            # Check unintended drop only if gripper is still commanded closed
            b_idx = dict(objs)[self._tracked_obj]
            dist = float(np.linalg.norm(bq[b_idx, :3] - tcp))
            if grip_cmd < 0.018 and dist > 0.050:
                self._unintended_drops += 1
                self._tracked_obj = None
            elif grip_cmd >= 0.020:
                self._tracked_obj = None

    def step(self, command: ActionCommand) -> SceneSnapshot:
        """Advance Newton simulation by one control step under ``command``."""
        if self._state_0 is None or self._episode is None or self._control is None or self._handles is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")

        arm_cmd = extract_single_arm_command(command)
        grip_cmd = apply_single_fr3_targets(self._control, self._handles.arm, arm_cmd)

        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(tool_action=arm_cmd.tool_action, track_solder=True)

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt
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

        fresh_obs = tuple(
            CapObservation(
                cap_id=h.cap_id,
                rating=h.rating,
                pose=body_pose_from_state(bq, h.body_idx),
            )
            for h in self._handles.fresh_caps
        )
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=grip_w,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            damaged_cap_pose=body_pose_from_state(bq, self._handles.damaged_cap_body_idx),
            fresh_caps=fresh_obs,
            iron_pose=body_pose_from_state(bq, self._handles.iron_body_idx),
            damaged_cap_grasped=self._damaged_cap_grasped,
            fresh_cap_grasped=self._fresh_cap_grasped,
            iron_grasped=self._iron_grasped,
            unintended_drops=self._unintended_drops,
            solder=self._solder,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric, self._cfg.workcell)
