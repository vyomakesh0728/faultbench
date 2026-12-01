"""Newton simulation environment for Cold Plate Unclogging (Task #14, Dual-arm FR3)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.liquid_cooling._common import create_mujoco_solver, read_body_pose
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.cfg import TaskCfg
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.domain import (
    EpisodeSpec,
    FlowTelemetry,
    SceneSnapshot,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.rubric import (
    compute_modeled_flow,
    evaluate_rubric,
)
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.scene import (
    ColdPlateSceneHandles,
    build_cold_plate_model,
)


class ColdPlateUncloggingEnv(NewtonTaskEnv):
    """Dual-arm FR3 GPU cold plate unclogging environment backed by Newton SolverMuJoCo."""

    task_id = "liquid_cooling/cold_plate_unclogging"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: ColdPlateSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._fin_sensor: SensorContact | None = None
        self._tool_debris_sensor: SensorContact | None = None
        self._telemetry = FlowTelemetry()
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
            self._handles.cover_body_idx,
            self._handles.debris_body_idx,
            self._handles.tool_body_idx,
            self._handles.valve_body_idx,
        )

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "lane": ep.clogged_lane.value,
            "debris": ep.debris_variant.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        t = snapshot.telemetry
        return {
            "flow_lpm": round(float(t.current_flow_lpm), 2),
            "dp_kpa": round(float(t.current_dp_kpa), 1),
            "fin_n": round(float(t.peak_fin_damage_force_n), 3),
            "diag": int(t.initial_diagnosis_done),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        cx, cy = ep.cold_plate_xy if ep is not None else self._cfg.workcell.cold_plate_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.0, -0.02, 0.25),
                distance=1.38,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(cx + 0.01, cy - 0.02, 0.052),
                distance=0.40,
                elevation_deg=-36.0,
                azimuth_deg=72.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(cx, cy - 0.02, 0.052),
                distance=0.36,
                elevation_deg=-34.0,
                azimuth_deg=68.0,
                fovy_deg=40.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        cx, cy = ep.cold_plate_xy
        if phase in (TaskPhase.DIAGNOSE_FLOW, TaskPhase.VERIFY_FLOW):
            vx, vy = ep.valve_world_xy
            return CameraSpec("phase_closeup", (vx - 0.02, vy, 0.055), 0.34, -32.0, 58.0, 40.0)
        return CameraSpec("phase_closeup", (cx, cy - 0.02, 0.052), 0.36, -34.0, 68.0, 40.0)

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        labels = {
            TaskPhase.DIAGNOSE_FLOW: "1/5 FLOW DIAGNOSTIC",
            TaskPhase.REMOVE_COVER: "2/5 REMOVE ACCESS COVER",
            TaskPhase.UNCLOG_CHANNEL: f"3/5 UNCLOG {ep.clogged_lane.value.upper()}",
            TaskPhase.RESEAT_COVER: "4/5 RESEAT ACCESS COVER",
            TaskPhase.VERIFY_FLOW: "5/5 VERIFY RESTORED FLOW",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric, self._cfg.physics, snapshot.telemetry)
            status = f"{'PASS' if rep.passed else 'FAIL'} {sum(c.passed for c in rep.criteria)}/{len(rep.criteria)}"
        return {
            "phase": labels[phase],
            "phase_key": phase.value,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.clogged_lane.value} | {ep.debris_variant.value}",
            "metrics": (
                f"Flow {snapshot.telemetry.current_flow_lpm:.2f}L/m | "
                f"dP {snapshot.telemetry.current_dp_kpa:4.1f}kPa | "
                f"Fin {snapshot.telemetry.peak_fin_damage_force_n:.2f}N"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_cold_plate_model(self._episode, self._cfg)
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
        self._fin_sensor = SensorContact(
            self._model,
            sensing_shapes=[self._handles.fin_bed_shape_label],
            request_contact_attributes=False,
        )
        self._tool_debris_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._handles.tool_body_idx],
            counterpart_bodies=[self._handles.debris_body_idx],
            measure_total=False,
            request_contact_attributes=False,
        )

        self._telemetry = FlowTelemetry()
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
        self._telemetry = FlowTelemetry()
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

    def _update_substep_sensors(self) -> None:
        assert (
            self._fin_sensor is not None
            and self._tool_debris_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._model is not None
        )
        self._fin_sensor.update(self._state_0, self._contacts, observables=self._observables)
        fin_f = float(np.linalg.norm(self._fin_sensor.total_force.numpy()[0]))

        self._tool_debris_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._tool_debris_sensor.force_matrix is not None
        td_f = float(np.linalg.norm(self._tool_debris_sensor.force_matrix.numpy()[0, 0]))
        tool_hit = self._telemetry.tool_contacted_debris or (td_f > 0.02)

        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()
        valve_q = float(jq[int(q_starts[self._handles.valve_joint_idx])])

        self._telemetry = FlowTelemetry(
            peak_fin_damage_force_n=max(self._telemetry.peak_fin_damage_force_n, fin_f),
            valve_angle_rad=valve_q,
            initial_diagnosis_done=self._telemetry.initial_diagnosis_done,
            initial_diagnosed_flow_lpm=self._telemetry.initial_diagnosed_flow_lpm,
            tool_contacted_debris=tool_hit,
            current_flow_lpm=self._telemetry.current_flow_lpm,
            current_dp_kpa=self._telemetry.current_dp_kpa,
        )

    def step(self, command: DualArmCommand | RobotCommand) -> SceneSnapshot:
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")
        self._apply_command(command)
        for _ in range(self._cfg.sim.substeps):
            self._substep()
            self._update_substep_sensors()

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt

        snap_pre = self.snapshot()
        flow_lpm, dp_kpa = compute_modeled_flow(
            snap_pre, self._episode, self._cfg.rubric, self._cfg.physics, self._telemetry.valve_angle_rad
        )
        deb_disp = math.hypot(
            snap_pre.debris_pose.pos[0] - self._episode.debris_init_world_xy[0],
            snap_pre.debris_pose.pos[1] - self._episode.debris_init_world_xy[1],
        )
        channel_still_clogged = (
            deb_disp < 0.5 * self._cfg.rubric.min_clog_clearance_m
            and not self._telemetry.tool_contacted_debris
            and flow_lpm < self._cfg.rubric.min_restored_flow_lpm
        )
        diag_done = self._telemetry.initial_diagnosis_done
        diag_flow = self._telemetry.initial_diagnosed_flow_lpm
        if (
            not diag_done
            and self._telemetry.valve_angle_rad >= self._cfg.rubric.min_valve_on_angle_rad
            and channel_still_clogged
        ):
            diag_done = True
            diag_flow = flow_lpm

        self._telemetry = FlowTelemetry(
            peak_fin_damage_force_n=self._telemetry.peak_fin_damage_force_n,
            valve_angle_rad=self._telemetry.valve_angle_rad,
            initial_diagnosis_done=diag_done,
            initial_diagnosed_flow_lpm=diag_flow,
            tool_contacted_debris=self._telemetry.tool_contacted_debris,
            current_flow_lpm=flow_lpm,
            current_dp_kpa=dp_kpa,
        )
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        assert (
            self._state_0 is not None
            and self._handles is not None
            and self._episode is not None
        )
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            cover_pose=read_body_pose(bq, self._handles.cover_body_idx),
            debris_pose=read_body_pose(bq, self._handles.debris_body_idx),
            tool_pose=read_body_pose(bq, self._handles.tool_body_idx),
            left_arm_q=tuple(float(v) for v in jq[lh.q_start : lh.q_start + 7]),
            left_gripper_width=float(jq[lh.q_start + 7]),
            right_arm_q=tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7]),
            right_gripper_width=float(jq[rh.q_start + 7]),
            left_tcp_pos=tuple(float(v) for v in bq[lh.tcp_body_idx, :3]),  # type: ignore[arg-type]
            right_tcp_pos=tuple(float(v) for v in bq[rh.tcp_body_idx, :3]),  # type: ignore[arg-type]
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        snap = self.snapshot()
        return evaluate_rubric(snap, self.episode, self._cfg.rubric, self._cfg.physics, snap.telemetry)
