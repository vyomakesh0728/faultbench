"""Newton simulation environment for Coolant Leak Detection & Isolation (Task #15, Single-arm FR3)."""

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
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.cfg import TaskCfg
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.domain import (
    CoolingBranch,
    EpisodeSpec,
    LeakTelemetry,
    SceneSnapshot,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.rubric import (
    compute_loop_hydraulics,
    evaluate_rubric,
)
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.scene import (
    LeakSceneHandles,
    build_leak_isolation_model,
)


class CoolantLeakDetectionIsolationEnv(NewtonTaskEnv):
    """Single-arm FR3 coolant leak detection & isolation environment backed by Newton SolverMuJoCo."""

    task_id = "liquid_cooling/coolant_leak_detection_isolation"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: LeakSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._elec_sensor: SensorContact | None = None
        self._telemetry = LeakTelemetry()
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
        return (self._handles.probe_body_idx, *self._handles.valve_body_indices)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "branch": ep.leaking_branch.value,
            "severity": ep.leak_severity.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        t = snapshot.telemetry
        return {
            "pressure_kpa": round(float(t.loop_pressure_kpa), 1),
            "leak_ml_s": round(float(t.active_leak_rate_ml_per_s), 2),
            "elec_n": round(float(t.peak_electronics_force_n), 3),
            "localized": int(t.detected_branch == snapshot.episode.leaking_branch.value),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        mx, my = ep.manifold_xy if ep is not None else self._cfg.workcell.manifold_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.08, -0.02, 0.24),
                distance=1.22,
                elevation_deg=-28.0,
                azimuth_deg=65.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(mx - 0.01, my, 0.055),
                distance=0.42,
                elevation_deg=-34.0,
                azimuth_deg=115.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(mx - 0.01, my, 0.055),
                distance=0.38,
                elevation_deg=-34.0,
                azimuth_deg=110.0,
                fovy_deg=40.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase in (TaskPhase.PICK_PROBE, TaskPhase.DOCK_PROBE):
            px, py = ep.probe_dock_xy
            return CameraSpec("phase_closeup", (px, py, 0.055), 0.34, -34.0, 60.0, 40.0)
        br = ep.branch_geom(ep.leaking_branch)
        if phase == TaskPhase.ISOLATE_VALVE:
            vx, vy = br.valve_world_xy
            return CameraSpec("phase_closeup", (vx, vy, 0.058), 0.32, -32.0, 118.0, 40.0)
        mx, my = ep.manifold_xy
        return CameraSpec("phase_closeup", (mx - 0.02, my, 0.058), 0.38, -34.0, 112.0, 40.0)

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        labels = {
            TaskPhase.PICK_PROBE: "1/4 PICK LEAK SENSOR PROBE",
            TaskPhase.SCAN_BRANCHES: "2/4 SCAN COOLING BRANCHES",
            TaskPhase.DOCK_PROBE: "3/4 DOCK SENSOR PROBE",
            TaskPhase.ISOLATE_VALVE: f"4/4 ISOLATE {ep.leaking_branch.value.upper()} VALVE",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric, self._cfg.hydraulics, snapshot.telemetry)
            status = f"{'PASS' if rep.passed else 'FAIL'} {sum(c.passed for c in rep.criteria)}/{len(rep.criteria)}"
        return {
            "phase": labels[phase],
            "phase_key": phase.value,
            "context": f"t={snapshot.sim_time_s:5.2f}s | leak={ep.leaking_branch.value} ({ep.leak_severity.value})",
            "metrics": (
                f"Sig {snapshot.telemetry.current_sensor_signal:.2f} | "
                f"Det {snapshot.telemetry.detected_branch or 'none'} | "
                f"P {snapshot.telemetry.loop_pressure_kpa:5.1f}kPa"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_leak_isolation_model(self._episode, self._cfg)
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
        self._elec_sensor = SensorContact(
            self._model,
            sensing_shapes=[self._handles.electronics_shape_label],
            request_contact_attributes=False,
        )

        p0, l0 = compute_loop_hydraulics(self._episode, (0.0, 0.0, 0.0), self._cfg.rubric, self._cfg.hydraulics)
        self._telemetry = LeakTelemetry(loop_pressure_kpa=p0, active_leak_rate_ml_per_s=l0)
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = RobotCommand.single_arm(
            joint_q=self._cfg.arm_mount.ready_arm_q,
            gripper_width=self._cfg.arm_mount.ready_gripper_width,
            robot_type="single_fr3",
            arm_id="fr3",
        )
        self._apply_command(ready_cmd)
        for _ in range(16):
            self._substep()
        self._telemetry = LeakTelemetry(loop_pressure_kpa=p0, active_leak_rate_ml_per_s=l0)
        return self.snapshot()

    def _apply_command(self, command: RobotCommand | DualArmCommand) -> None:
        assert self._control is not None and self._handles is not None
        if isinstance(command, DualArmCommand):
            q, g = command.left_arm_q, command.left_gripper_width
        else:
            arm = command.arms[0]
            q = arm.joint_q
            g = self._cfg.arm_mount.ready_gripper_width if arm.gripper_width is None else arm.gripper_width

        targets = self._control.joint_target_q.numpy()
        rh = self._handles.robot
        targets[rh.dof_start : rh.dof_start + 7] = q
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (g, g)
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
            self._elec_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._model is not None
        )
        self._elec_sensor.update(self._state_0, self._contacts, observables=self._observables)
        elec_f = float(np.linalg.norm(self._elec_sensor.total_force.numpy()[0]))

        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()
        v_angles = tuple(float(jq[int(q_starts[j])]) for j in self._handles.valve_joint_indices)

        self._telemetry = LeakTelemetry(
            peak_electronics_force_n=max(self._telemetry.peak_electronics_force_n, elec_f),
            valve_angles_rad=(v_angles[0], v_angles[1], v_angles[2]),
            branch_sensor_peaks=self._telemetry.branch_sensor_peaks,
            current_sensor_signal=self._telemetry.current_sensor_signal,
            detected_branch=self._telemetry.detected_branch,
            loop_pressure_kpa=self._telemetry.loop_pressure_kpa,
            active_leak_rate_ml_per_s=self._telemetry.active_leak_rate_ml_per_s,
        )

    def step(self, command: RobotCommand | DualArmCommand) -> SceneSnapshot:
        if self._state_0 is None or self._episode is None or self._handles is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")
        self._apply_command(command)
        for _ in range(self._cfg.sim.substeps):
            self._substep()
            self._update_substep_sensors()

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt

        # Evaluate physical moisture/acoustic sensor reading from live probe tip position
        bq = self._state_0.body_q.numpy()
        probe_pos = bq[self._handles.probe_body_idx, :3]
        tip_x, tip_y, tip_z = float(probe_pos[0]), float(probe_pos[1]), float(probe_pos[2]) - 0.024

        peaks = list(self._telemetry.branch_sensor_peaks)
        cur_sig = 0.02
        detected = self._telemetry.detected_branch
        for idx, br_geom in enumerate(self._episode.branches):
            fx, fy = br_geom.fitting_world_xy
            dist = math.sqrt((tip_x - fx) ** 2 + (tip_y - fy) ** 2 + (tip_z - br_geom.fitting_z) ** 2)
            if dist <= self._cfg.hydraulics.sensor_detect_radius_m:
                prox = max(0.0, 1.0 - dist / self._cfg.hydraulics.sensor_detect_radius_m)
                if br_geom.branch == self._episode.leaking_branch:
                    sig = 0.65 + 0.35 * prox
                else:
                    sig = 0.05 + 0.05 * prox
                cur_sig = max(cur_sig, sig)
                peaks[idx] = max(peaks[idx], sig)
                if sig >= self._cfg.hydraulics.sensor_detect_threshold:
                    detected = br_geom.branch.value

        p_kpa, leak_rate = compute_loop_hydraulics(
            self._episode,
            self._telemetry.valve_angles_rad,
            self._cfg.rubric,
            self._cfg.hydraulics,
        )
        self._telemetry = LeakTelemetry(
            peak_electronics_force_n=self._telemetry.peak_electronics_force_n,
            valve_angles_rad=self._telemetry.valve_angles_rad,
            branch_sensor_peaks=(peaks[0], peaks[1], peaks[2]),
            current_sensor_signal=cur_sig,
            detected_branch=detected,
            loop_pressure_kpa=p_kpa,
            active_leak_rate_ml_per_s=leak_rate,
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
        rh = self._handles.robot
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            probe_pose=read_body_pose(bq, self._handles.probe_body_idx),
            arm_q=tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7]),
            gripper_width=float(jq[rh.q_start + 7]),
            tcp_pos=tuple(float(v) for v in bq[rh.tcp_body_idx, :3]),  # type: ignore[arg-type]
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        snap = self.snapshot()
        return evaluate_rubric(snap, self.episode, self._cfg.rubric, self._cfg.hydraulics, snap.telemetry)
