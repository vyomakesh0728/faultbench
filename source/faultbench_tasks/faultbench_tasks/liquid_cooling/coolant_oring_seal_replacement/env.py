"""Newton simulation environment for Coolant O-Ring Seal Replacement (Task #13, Dual-arm FR3)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.liquid_cooling._common import (
    create_mujoco_solver,
    find_arm_fingers,
    read_body_pose,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.cfg import TaskCfg
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.domain import (
    EpisodeSpec,
    SafetyTelemetry,
    SceneSnapshot,
    SealObservation,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.rubric import (
    compute_modeled_pressure_test,
    evaluate_rubric,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.scene import (
    OringSceneHandles,
    build_oring_replacement_model,
)


class CoolantOringSealReplacementEnv(NewtonTaskEnv):
    """Dual-arm FR3 coolant O-ring seal replacement environment backed by Newton SolverMuJoCo."""

    task_id = "liquid_cooling/coolant_oring_seal_replacement"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: OringSceneHandles | None = None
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
        self._left_fingers: tuple[int, int] = (-1, -1)
        self._held_seal_id: str | None = None
        self._hold_steps: int = 0
        self._loss_streak: int = 0
        self._last_left_grip_cmd: float = 0.035
        self._safety = SafetyTelemetry()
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
        indices = [self._handles.damaged_seal_body_idx, self._handles.valve_body_idx]
        for h in self._handles.fresh_seals:
            indices.extend([h.bot_body_idx, h.top_body_idx])
        return tuple(indices)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "port": ep.target_port.port_id,
            "seal": ep.required_seal.value,
            "damage": ep.damage_variant.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        s = snapshot.safety
        return {
            "seat_n": round(float(s.peak_seating_force_n), 3),
            "comp_mm": round(float(s.peak_seal_compression_mm), 4),
            "valve_rad": round(float(s.valve_angle_rad), 3),
            "pressure_kpa": round(float(s.modeled_pressure_kpa), 1),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        mx, my = ep.manifold_xy if ep is not None else self._cfg.workcell.manifold_xy
        px, py = ep.target_port.world_xy if ep is not None else (mx, my)
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.0, -0.04, 0.26),
                distance=1.38,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(mx + 0.02, my, 0.055),
                distance=0.40,
                elevation_deg=-34.0,
                azimuth_deg=72.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(px, py, 0.055),
                distance=0.34,
                elevation_deg=-34.0,
                azimuth_deg=65.0,
                fovy_deg=40.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        px, py = ep.target_port.world_xy
        if phase == TaskPhase.PICK_FRESH_SEAL:
            tx, ty = ep.tray_xy
            return CameraSpec("phase_closeup", (tx, ty, 0.045), 0.36, -38.0, 125.0, 42.0)
        if phase == TaskPhase.PRESSURE_TEST:
            vx, vy = ep.valve_world_xy
            return CameraSpec("phase_closeup", (vx, vy, 0.058), 0.32, -32.0, 58.0, 40.0)
        return CameraSpec("phase_closeup", (px, py, 0.055), 0.34, -34.0, 68.0, 40.0)

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        labels = {
            TaskPhase.REMOVE_DAMAGED_SEAL: "1/4 REMOVE DAMAGED O-RING",
            TaskPhase.PICK_FRESH_SEAL: f"2/4 PICK {ep.required_seal.value.upper()}",
            TaskPhase.SEAT_AND_COMPRESS: "3/4 SEAT & COMPRESS SEAL",
            TaskPhase.PRESSURE_TEST: "4/4 HYDROSTATIC PRESSURE TEST",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric, snapshot.safety)
            status = f"{'PASS' if rep.passed else 'FAIL'} {sum(c.passed for c in rep.criteria)}/{len(rep.criteria)}"
        return {
            "phase": labels[phase],
            "phase_key": phase.value,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.target_port.port_id} | req={ep.required_seal.value}",
            "metrics": (
                f"Comp {snapshot.safety.peak_seal_compression_mm:.3f}mm | "
                f"Valve {math.degrees(snapshot.safety.valve_angle_rad):4.1f}deg | "
                f"P {snapshot.safety.modeled_pressure_kpa:5.1f}kPa"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_oring_replacement_model(self._episode, self._cfg)
        self._solver = create_mujoco_solver(self._model, self._cfg.sim)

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
                self._handles.transducer_shape_label,
            ],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(s_idx)]: row
            for row, s_idx in enumerate(self._contact_sensor.sensing_indices)
        }
        self._left_fingers = find_arm_fingers(self._model, self._handles.robots.left.tcp_body_idx)
        grasp_counterparts: list[int] = [self._handles.damaged_seal_body_idx]
        for h in self._handles.fresh_seals:
            grasp_counterparts.extend([h.bot_body_idx, h.top_body_idx])
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._left_fingers[0], self._left_fingers[1]],
            counterpart_bodies=grasp_counterparts,
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}
        self._held_seal_id = None
        self._hold_steps = 0
        self._loss_streak = 0
        self._last_left_grip_cmd = self._cfg.robot.left_arm.ready_gripper_width

        self._safety = SafetyTelemetry()
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = DualArmCommand(
            left_arm_q=self._cfg.robot.left_arm.ready_arm_q,
            left_gripper_width=self._cfg.robot.left_arm.ready_gripper_width,
            right_arm_q=self._cfg.robot.right_arm.ready_arm_q,
            right_gripper_width=self._cfg.robot.right_arm.ready_gripper_width,
        )
        self._apply_command(ready_cmd)
        for _ in range(16):
            self._substep()
        self._safety = SafetyTelemetry()
        return self.snapshot()

    def _apply_command(self, command: DualArmCommand | RobotCommand) -> None:
        assert self._control is not None and self._handles is not None
        if isinstance(command, RobotCommand):
            la = command.arm("left")
            ra = command.arm("right")
            lq, lg = la.joint_q, 0.035 if la.gripper_width is None else la.gripper_width
            rq, rg = ra.joint_q, 0.035 if ra.gripper_width is None else ra.gripper_width
        else:
            lq, lg = command.left_arm_q, command.left_gripper_width
            rq, rg = command.right_arm_q, command.right_gripper_width

        targets = self._control.joint_target_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right
        targets[lh.dof_start : lh.dof_start + 7] = lq
        targets[lh.dof_start + 7 : lh.dof_start + 9] = (lg, lg)
        targets[rh.dof_start : rh.dof_start + 7] = rq
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (rg, rg)
        self._control.joint_target_q.assign(targets)
        self._last_left_grip_cmd = float(lg)

    def _substep(self) -> None:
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

    def _update_telemetry(self) -> None:
        assert (
            self._contact_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
            and self._model is not None
        )
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()
        port_row = self._sensor_rows[self._handles.target_port_shape_label]
        trans_row = self._sensor_rows[self._handles.transducer_shape_label]
        port_f = float(np.linalg.norm(forces[port_row]))
        trans_f = float(np.linalg.norm(forces[trans_row]))

        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()

        px, py = self._episode.target_port.world_xy
        seat_f = 0.0
        comp_mm = 0.0
        for h in self._handles.fresh_seals:
            sx, sy = float(bq[h.bot_body_idx, 0]), float(bq[h.bot_body_idx, 1])
            if math.hypot(sx - px, sy - py) < 0.028:
                seat_f = port_f
                q_comp = float(jq[int(q_starts[h.comp_joint_idx])])
                comp_mm = max(comp_mm, max(0.0, -q_comp * 1000.0))

        valve_q = float(jq[int(q_starts[self._handles.valve_joint_idx])])
        self._safety = SafetyTelemetry(
            peak_manifold_damage_force_n=max(self._safety.peak_manifold_damage_force_n, trans_f),
            peak_seating_force_n=max(self._safety.peak_seating_force_n, seat_f),
            peak_seal_compression_mm=max(self._safety.peak_seal_compression_mm, comp_mm),
            valve_angle_rad=valve_q,
            peak_valve_angle_rad=max(self._safety.peak_valve_angle_rad, valve_q),
            modeled_pressure_kpa=self._safety.modeled_pressure_kpa,
            modeled_leak_rate_kpa_per_s=self._safety.modeled_leak_rate_kpa_per_s,
            pressure_test_active=self._safety.pressure_test_active,
            unintended_drops=self._safety.unintended_drops,
        )

    def _update_drop_tracking(self) -> int:
        """Track bilateral left-finger grasps via SensorContact and count unintended mid-air drops."""
        assert (
            self._grasp_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
        )
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        net_f = self._grasp_sensor.force_matrix.numpy()
        bq = self._state_0.body_q.numpy()
        left_tcp = bq[self._handles.robots.left.tcp_body_idx, :3].astype(np.float64)

        r0 = self._grasp_sense_row[self._left_fingers[0]]
        r1 = self._grasp_sense_row[self._left_fingers[1]]

        candidates: list[tuple[str, tuple[int, ...], np.ndarray]] = [
            (
                "damaged_seal",
                (self._handles.damaged_seal_body_idx,),
                bq[self._handles.damaged_seal_body_idx, :3].astype(np.float64),
            )
        ]
        for h in self._handles.fresh_seals:
            pos = 0.5 * (bq[h.bot_body_idx, :3] + bq[h.top_body_idx, :3]).astype(np.float64)
            candidates.append((h.seal_id, (h.bot_body_idx, h.top_body_idx), pos))

        holding_id: str | None = None
        best_force = 0.0
        grip_closed = self._last_left_grip_cmd < 0.020
        for obj_id, bodies, obj_pos in candidates:
            f0 = sum(float(np.linalg.norm(net_f[r0, self._grasp_cp_col[b]])) for b in bodies)
            f1 = sum(float(np.linalg.norm(net_f[r1, self._grasp_cp_col[b]])) for b in bodies)
            dist = float(np.linalg.norm(left_tcp - obj_pos))
            bilateral = (f0 > 0.02 and f1 > 0.02)
            strong = (f0 + f1 > 0.08) and dist < 0.036 and grip_closed
            if bilateral or strong:
                if f0 + f1 > best_force:
                    holding_id = obj_id
                    best_force = f0 + f1

        drops = self._safety.unintended_drops
        if holding_id is not None:
            if holding_id == self._held_seal_id:
                self._hold_steps += 1
            else:
                self._held_seal_id = holding_id
                self._hold_steps = 1
            self._loss_streak = 0
            return drops

        if self._held_seal_id is not None:
            self._loss_streak += 1
            if self._loss_streak >= 2:
                if self._hold_steps >= 4:
                    rel_pos = next(pos for oid, _, pos in candidates if oid == self._held_seal_id)
                    ep = self._episode
                    if self._held_seal_id == "damaged_seal":
                        bx, by = ep.scrap_bin_xy
                        intended = math.hypot(rel_pos[0] - bx, rel_pos[1] - by) < 0.075
                    else:
                        px, py = ep.target_port.world_xy
                        tx, ty = ep.tray_xy
                        at_port = (
                            math.hypot(rel_pos[0] - px, rel_pos[1] - py) < 0.045
                            and rel_pos[2] < self._cfg.workcell.manifold_top_z + 0.022
                        )
                        at_tray = (
                            math.hypot(rel_pos[0] - tx, rel_pos[1] - ty) < 0.110
                            and rel_pos[2] < self._cfg.workcell.supply_tray_top_z + 0.022
                        )
                        intended = at_port or at_tray
                    if not intended:
                        drops += 1
                self._held_seal_id = None
                self._hold_steps = 0
                self._loss_streak = 0
        return drops

    def step(self, command: DualArmCommand | RobotCommand) -> SceneSnapshot:
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")
        self._apply_command(command)
        for _ in range(self._cfg.sim.substeps):
            self._substep()
            self._update_telemetry()

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt
        unintended_drops = self._update_drop_tracking()

        # Update modeled pressure test from live physics state
        snap_pre = self.snapshot()
        p_kpa, leak, active = compute_modeled_pressure_test(
            snapshot=snap_pre,
            episode=self._episode,
            rubric_cfg=self._cfg.rubric,
            valve_angle_rad=self._safety.valve_angle_rad,
            peak_compression_mm=self._safety.peak_seal_compression_mm,
            target_pressure_kpa=self._cfg.physics.test_pressure_target_kpa,
        )
        self._safety = SafetyTelemetry(
            peak_manifold_damage_force_n=self._safety.peak_manifold_damage_force_n,
            peak_seating_force_n=self._safety.peak_seating_force_n,
            peak_seal_compression_mm=self._safety.peak_seal_compression_mm,
            valve_angle_rad=self._safety.valve_angle_rad,
            peak_valve_angle_rad=self._safety.peak_valve_angle_rad,
            modeled_pressure_kpa=p_kpa,
            modeled_leak_rate_kpa_per_s=leak,
            pressure_test_active=active,
            unintended_drops=unintended_drops,
        )
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        assert (
            self._state_0 is not None
            and self._handles is not None
            and self._episode is not None
            and self._model is not None
        )
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()

        lh = self._handles.robots.left
        rh = self._handles.robots.right
        fresh_obs = tuple(
            SealObservation(
                seal_id=h.seal_id,
                spec=h.spec,
                pose=read_body_pose(bq, h.bot_body_idx),
                compression_mm=max(0.0, -float(jq[int(q_starts[h.comp_joint_idx])]) * 1000.0),
            )
            for h in self._handles.fresh_seals
        )
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            damaged_seal_pose=read_body_pose(bq, self._handles.damaged_seal_body_idx),
            fresh_seals=fresh_obs,
            left_arm_q=tuple(float(v) for v in jq[lh.q_start : lh.q_start + 7]),
            left_gripper_width=float(jq[lh.q_start + 7]),
            right_arm_q=tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7]),
            right_gripper_width=float(jq[rh.q_start + 7]),
            left_tcp_pos=tuple(float(v) for v in bq[lh.tcp_body_idx, :3]),  # type: ignore[arg-type]
            right_tcp_pos=tuple(float(v) for v in bq[rh.tcp_body_idx, :3]),  # type: ignore[arg-type]
            safety=self._safety,
        )

    def evaluate_rubric(self) -> RubricReport:
        snap = self.snapshot()
        return evaluate_rubric(snap, self.episode, self._cfg.rubric, snap.safety)
