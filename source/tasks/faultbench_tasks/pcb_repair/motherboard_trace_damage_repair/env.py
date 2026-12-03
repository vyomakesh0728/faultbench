"""Newton simulation environment for Task #7: motherboard trace damage repair."""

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
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.cfg import TaskCfg
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.domain import (
    EpisodeSpec,
    SceneSnapshot,
    TraceTelemetry,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.rubric import evaluate_rubric
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.scene import (
    TraceSceneHandles,
    build_trace_repair_model,
)


class MotherboardTraceDamageRepairEnv(NewtonTaskEnv):
    """Single-arm FR3 motherboard trace damage repair environment backed by Newton SolverMuJoCo."""

    task_id = "pcb_repair/motherboard_trace_damage_repair"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: TraceSceneHandles | None = None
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
        self._nodes_bridged: list[bool] = []
        self._short_circuit_count = 0
        self._peak_trace_force_n = 0.0
        self._peak_rail_force_n = 0.0
        self._tool_grasped_ever = False
        self._tool_currently_grasped = False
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
        return (self._handles.pen_body_idx,)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        return {
            "lane": snapshot.episode.lane.value,
            "profile": snapshot.episode.break_profile.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        return {
            "continuity": round(snapshot.trace.continuity_ratio, 3),
            "shorts": snapshot.trace.short_circuit_count,
            "trace_f_n": round(snapshot.trace.peak_trace_force_n, 3),
            "drops": snapshot.unintended_drops,
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        px, py = ep.pcb_xy if ep is not None else (0.05, 0.03)
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.06, -0.02, 0.20),
                distance=1.20,
                elevation_deg=-28.0,
                azimuth_deg=86.0,
                fovy_deg=44.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(px, py, 0.032),
                distance=0.26,
                elevation_deg=-26.0,
                azimuth_deg=118.0,
                fovy_deg=38.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(px, py, 0.032),
                distance=0.22,
                elevation_deg=-25.0,
                azimuth_deg=118.0,
                fovy_deg=38.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        mid_x = 0.5 * (ep.trace_nodes_xy[0][0] + ep.trace_nodes_xy[-1][0])
        mid_y = 0.5 * (ep.trace_nodes_xy[0][1] + ep.trace_nodes_xy[-1][1])
        dx, dy = ep.tool_dock_xy
        tcp = snapshot.tcp_pos
        d_dock = math.hypot(tcp[0] - dx, tcp[1] - dy)
        d_trace = math.hypot(tcp[0] - mid_x, tcp[1] - mid_y)
        if d_dock < d_trace and d_dock < 0.12 and snapshot.trace.continuity_ratio < 0.85:
            return CameraSpec(
                name="phase_closeup",
                lookat=(dx, dy, 0.055),
                distance=0.30,
                elevation_deg=-26.0,
                azimuth_deg=60.0,
                fovy_deg=40.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(mid_x, mid_y, self._cfg.workcell.pcb_top_z + 0.010),
            distance=0.22,
            elevation_deg=-25.0,
            azimuth_deg=118.0,
            fovy_deg=38.0,
        )

    def visual_state_updates(self, snapshot: SceneSnapshot) -> dict[str, tuple[float, float, float, float]]:
        """Reveal bright conductive silver-ink bridge segments as each trace node is bridged."""
        updates: dict[str, tuple[float, float, float, float]] = {}
        for idx, bridged in enumerate(snapshot.trace.nodes_bridged):
            updates[f"/motherboard/trace_seg_{idx}"] = (
                (0.90, 0.94, 0.99, 0.98) if bridged else (0.90, 0.94, 0.99, 0.0)
            )
        return updates

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        t = snapshot.trace
        bridged_n = sum(1 for b in t.nodes_bridged if b)
        total_n = len(t.nodes_bridged)
        cont_pct = t.continuity_ratio * 100.0
        if t.continuity_ratio >= 0.99 and snapshot.tcp_pos[2] > 0.18:
            phase = "VERIFIED COMPLETE"
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        elif t.continuity_ratio >= 0.99:
            phase = "RETURN PEN"
            status = ""
        elif snapshot.tool_grasped_ever:
            phase = "BRIDGE SEVERED TRACE"
            status = ""
        else:
            phase = "PICK CONDUCTIVE PEN"
            status = ""
        cont_lbl = "BRIDGED" if t.continuity_ratio >= 0.99 else "OPEN"
        return {
            "phase": phase,
            "phase_key": phase,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.lane.value} | {ep.break_profile.value}",
            "metrics": (
                f"Continuity {cont_pct:5.1f}% ({bridged_n}/{total_n} {cont_lbl})  |  "
                f"Shorts {t.short_circuit_count}  |  Force {t.peak_trace_force_n:4.2f} N"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_trace_repair_model(self._episode, self._cfg)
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

        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=[self._handles.trace_corridor_label, self._handles.adjacent_rail_label],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._finger_bodies = find_arm_finger_bodies(self._model, self._handles.arm.tcp_body_idx)
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._finger_bodies[0], self._finger_bodies[1]],
            counterpart_bodies=[self._handles.pen_body_idx],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._nodes_bridged = [False for _ in self._episode.trace_nodes_xy]
        self._short_circuit_count = 0
        self._peak_trace_force_n = 0.0
        self._peak_rail_force_n = 0.0
        self._tool_grasped_ever = False
        self._tool_currently_grasped = False
        self._unintended_drops = 0
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = make_single_fr3_ready_command(self._cfg.mount)
        apply_single_fr3_targets(self._control, self._handles.arm, extract_single_arm_command(ready_cmd))
        for _ in range(12):
            self._step_physics_substep(tool_action=0.0, track_trace=False)
        self._peak_trace_force_n = 0.0
        self._peak_rail_force_n = 0.0
        return self.snapshot()

    def _pen_tip_world_pos(self, bq: np.ndarray) -> np.ndarray:
        assert self._handles is not None
        row = bq[self._handles.pen_body_idx]
        p = row[:3].astype(np.float64)
        q = row[3:7].astype(np.float64)
        v = np.array([0.0, 0.0, -0.046], dtype=np.float64)
        qv = q[:3]
        qw = float(q[3])
        t = 2.0 * np.cross(qv, v)
        return p + v + qw * t + np.cross(qv, t)

    def _step_physics_substep(self, tool_action: float, track_trace: bool) -> None:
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

        if not track_trace:
            return

        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()
        trace_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.trace_corridor_label]]))
        rail_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.adjacent_rail_label]]))
        self._peak_rail_force_n = max(self._peak_rail_force_n, rail_f)

        bq = self._state_0.body_q.numpy()
        tip = self._pen_tip_world_pos(bq)
        pcb_top = self._cfg.workcell.pcb_top_z
        ep = self._episode

        if tool_action >= 0.5 and self._tool_grasped_ever and tip[2] <= pcb_top + 0.014:
            if trace_f >= self._cfg.rubric.min_trace_force_n:
                self._peak_trace_force_n = max(self._peak_trace_force_n, trace_f)
                for idx, (nx, ny) in enumerate(ep.trace_nodes_xy):
                    if math.hypot(tip[0] - nx, tip[1] - ny) <= 0.0095:
                        self._nodes_bridged[idx] = True

            # Check if conductive ink is dispensed onto the adjacent ground rail
            c, s = math.cos(-ep.pcb_yaw_rad), math.sin(-ep.pcb_yaw_rad)
            dx_pcb = tip[0] - ep.pcb_xy[0]
            dy_pcb = tip[1] - ep.pcb_xy[1]
            local_x = c * dx_pcb - s * dy_pcb
            local_y = s * dx_pcb + c * dy_pcb
            if (abs(local_x) <= 0.036 and abs(local_y - ep.adjacent_rail_y_local) <= 0.009) or rail_f >= 0.15:
                self._short_circuit_count += 1

    def _update_grasp_audit(self, grip_cmd: float) -> None:
        assert self._grasp_sensor is not None and self._state_0 is not None
        assert self._contacts is not None and self._handles is not None
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        net_f = self._grasp_sensor.force_matrix.numpy()
        r0 = self._grasp_sense_row[self._finger_bodies[0]]
        r1 = self._grasp_sense_row[self._finger_bodies[1]]
        col = self._grasp_cp_col[self._handles.pen_body_idx]
        f0 = float(np.linalg.norm(net_f[r0, col]))
        f1 = float(np.linalg.norm(net_f[r1, col]))
        bq = self._state_0.body_q.numpy()
        dist = float(np.linalg.norm(bq[self._handles.pen_body_idx, :3] - bq[self._handles.arm.tcp_body_idx, :3]))
        in_grasp = (f0 > 0.05 and f1 > 0.05) or (grip_cmd < 0.015 and dist < 0.025)
        if in_grasp:
            self._tool_grasped_ever = True
            self._tool_currently_grasped = True
        elif self._tool_currently_grasped:
            if grip_cmd < 0.018 and dist > 0.050:
                self._unintended_drops += 1
                self._tool_currently_grasped = False
            elif grip_cmd >= 0.020:
                self._tool_currently_grasped = False

    def step(self, command: ActionCommand) -> SceneSnapshot:
        """Advance Newton simulation by one control step under ``command``."""
        if self._state_0 is None or self._episode is None or self._control is None or self._handles is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")

        arm_cmd = extract_single_arm_command(command)
        grip_cmd = apply_single_fr3_targets(self._control, self._handles.arm, arm_cmd)

        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(tool_action=arm_cmd.tool_action, track_trace=True)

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
        trace = TraceTelemetry(
            nodes_bridged=tuple(self._nodes_bridged),
            short_circuit_count=self._short_circuit_count,
            peak_trace_force_n=self._peak_trace_force_n,
            peak_rail_contact_force_n=self._peak_rail_force_n,
        )
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=grip_w,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            pen_pose=body_pose_from_state(bq, self._handles.pen_body_idx),
            tool_grasped_ever=self._tool_grasped_ever,
            unintended_drops=self._unintended_drops,
            trace=trace,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric)
