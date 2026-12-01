"""Newton simulation environment for Task #11: Jammed Server Rail Recovery (UR10e 6-DOF)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench.sim.ur10e import make_ur10e_command
from faultbench_tasks.mechanical_repair._common import pose_from_body_q
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.domain import (
    EpisodeSpec,
    RailTelemetry,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.rubric import evaluate_rubric
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.scene import (
    JammedRailSceneHandles,
    build_jammed_rail_model,
)


class JammedServerRailRecoveryEnv(NewtonTaskEnv):
    """Single-arm 6-DOF UR10e jammed server rail recovery environment in Newton."""

    task_id = "mechanical_repair/jammed_server_rail_recovery"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: JammedRailSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._contact_sensor: SensorContact | None = None
        self._sensor_rows: dict[str, int] = {}
        self._rail_q_index: int = -1

        self._step_index: int = 0
        self._sim_time_s: float = 0.0
        self._last_tool_action: float = 0.0
        self._telemetry = RailTelemetry()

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
        return (self._handles.rail_sled_body_idx, self._handles.jam_latch_body_idx)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "jam_variant": ep.jam_variant.value,
            "rail_side": ep.rail_side.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        return {
            "span_mm": round(tel.travel_span_m * 1000.0, 1),
            "fric_n": round(tel.effective_friction_n, 2),
            "sled_f_n": round(tel.peak_sled_contact_force_n, 2),
            "cleared": int(tel.jam_cleared),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        rxy = ep.rack_xy if ep is not None else self._cfg.workcell.rack_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(-0.05, 0.02, 0.24),
                distance=1.55,
                elevation_deg=-26.0,
                azimuth_deg=118.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(rxy[0], rxy[1], 0.11),
                distance=0.68,
                elevation_deg=-32.0,
                azimuth_deg=110.0,
                fovy_deg=44.0,
            ),
        }

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        tel = snapshot.telemetry
        ep = snapshot.episode
        if not tel.jam_diagnosed:
            phase = "1/3 DIAGNOSE RAIL JAM"
            key = "remove_damaged_pad"
        elif not tel.jam_cleared:
            phase = "2/3 CLEAR JAM LATCH"
            key = "bimanual_peel"
        elif tel.travel_span_m < self._cfg.rubric.min_travel_span_m:
            phase = "3/3 FULL RAIL TRAVEL"
            key = "compliant_place"
        else:
            phase = "COMPLETE"
            key = "complete"
        return {
            "phase": phase,
            "phase_key": key,
            "context": f"t={snapshot.sim_time_s:5.2f}s | UR10e 6-DOF | {ep.jam_variant.value} ({ep.rail_side.value})",
            "metrics": (
                f"Travel {tel.travel_span_m * 1000.0:5.1f} mm  |  "
                f"Friction {tel.effective_friction_n:4.1f} N  |  "
                f"Sled Force {tel.peak_sled_contact_force_n:4.1f} N"
            ),
            "status": "",
        }

    def reset(self, seed: int) -> SceneSnapshot:
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_jammed_rail_model(self._episode, self._cfg)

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

        q_starts = self._model.joint_q_start.numpy()
        self._rail_q_index = int(q_starts[self._handles.rail_prismatic_joint_idx])

        pipe = newton.CollisionPipeline(self._model, rigid_contact_max=self._cfg.sim.nconmax)
        self._contacts = pipe.contacts()
        self._observables = self._solver.observables(
            kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F},
            contacts=self._contacts,
        )
        self._contact_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._handles.rail_sled_body_idx, self._handles.jam_latch_body_idx],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            str(int(b_idx)): row for row, b_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._step_index = 0
        self._sim_time_s = 0.0
        self._last_tool_action = 0.0
        init_q = self._cfg.rail.rail_init_q_m
        self._telemetry = RailTelemetry(
            jam_diagnosed=False,
            jam_cleared=False,
            current_rail_q_m=init_q,
            min_rail_q_m=init_q,
            max_rail_q_m=init_q,
            effective_friction_n=self._cfg.rail.jammed_friction_n,
            peak_sled_contact_force_n=0.0,
            structural_damage=False,
        )

        ready_cmd = make_ur10e_command(self._cfg.robot.mount.ready_arm_q, tool_action=0.0)
        self._apply_command_targets(ready_cmd)
        for _ in range(12):
            self._step_physics_substep(track_telemetry=False)
        cur_q = float(self._state_0.joint_q.numpy()[self._rail_q_index])
        self._telemetry = RailTelemetry(
            jam_diagnosed=False,
            jam_cleared=False,
            current_rail_q_m=cur_q,
            min_rail_q_m=cur_q,
            max_rail_q_m=cur_q,
            effective_friction_n=self._cfg.rail.jammed_friction_n,
            peak_sled_contact_force_n=0.0,
            structural_damage=False,
        )
        return self.snapshot()

    def _apply_command_targets(self, command: ActionCommand) -> None:
        if not isinstance(command, RobotCommand):
            raise TypeError(f"JammedServerRailRecoveryEnv expects RobotCommand, got {type(command).__name__}")
        arm = command.arms[0]
        if len(arm.joint_q) != 6:
            raise ValueError(f"UR10e expects 6 joints, got {len(arm.joint_q)}")
        self._last_tool_action = float(arm.tool_action)

        assert self._control is not None and self._handles is not None
        targets = self._control.joint_target_q.numpy()
        rh = self._handles.robot
        targets[rh.dof_start : rh.dof_start + 6] = arm.joint_q
        self._control.joint_target_q.assign(targets)

    def _compute_rail_wrenches(self) -> np.ndarray:
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        assert self._episode is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        if self._telemetry.jam_cleared:
            return body_f

        jq = self._state_0.joint_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        rail_q = float(jq[self._rail_q_index])
        vy = float(bqd[self._handles.rail_sled_body_idx, 1])

        # Hard mechanical jam stop blocking forward travel past jam_pos_m until cleared
        if rail_q > self._episode.jam_pos_m:
            pen = rail_q - self._episode.jam_pos_m
            fy = -(
                self._cfg.rail.jam_stop_stiffness_n_per_m * pen
                + self._cfg.rail.jam_stop_damping_ns_per_m * max(0.0, vy)
            )
            body_f[self._handles.rail_sled_body_idx, 1] = float(max(-160.0, fy))
        return body_f

    def _step_physics_substep(self, track_telemetry: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        self._state_0.body_f.assign(self._compute_rail_wrenches())
        self._solver.step(
            self._state_0,
            self._state_1,
            self._control,
            self._contacts,
            self._cfg.sim.sim_dt,
            observables=self._observables,
        )
        self._state_0, self._state_1 = self._state_1, self._state_0
        if track_telemetry:
            self._update_contact_telemetry()

    def _update_contact_telemetry(self) -> None:
        assert self._contact_sensor is not None and self._handles is not None
        assert self._state_0 is not None and self._episode is not None
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()

        sled_row = self._sensor_rows[str(self._handles.rail_sled_body_idx)]
        sled_f = float(np.linalg.norm(forces[sled_row]))
        if sled_f < 0.5:
            sled_f = 0.0

        jq = self._state_0.joint_q.numpy()
        rail_q = float(jq[self._rail_q_index])
        bq = self._state_0.body_q.numpy()
        latch_p = bq[self._handles.jam_latch_body_idx, :3].astype(np.float64)
        jx, jy = self._episode.jam_latch_init_xy
        latch_disp = math.hypot(float(latch_p[0]) - jx, float(latch_p[1]) - jy)

        diagnosed = self._telemetry.jam_diagnosed or (
            (not self._telemetry.jam_cleared)
            and (rail_q >= self._episode.jam_pos_m - 0.015)
            and (sled_f >= 1.5)
        )
        cleared = self._telemetry.jam_cleared or (latch_disp >= self._cfg.rail.clear_dist_m)
        friction_n = self._cfg.rail.nominal_friction_n if cleared else self._cfg.rail.jammed_friction_n
        peak_f = max(self._telemetry.peak_sled_contact_force_n, sled_f)
        dmg = self._telemetry.structural_damage or (
            peak_f > self._cfg.rubric.max_structural_force_n
        )

        self._telemetry = RailTelemetry(
            jam_diagnosed=diagnosed,
            jam_cleared=cleared,
            current_rail_q_m=rail_q,
            min_rail_q_m=min(self._telemetry.min_rail_q_m, rail_q),
            max_rail_q_m=max(self._telemetry.max_rail_q_m, rail_q),
            effective_friction_n=friction_n,
            peak_sled_contact_force_n=peak_f,
            structural_damage=dmg,
        )

    def step(self, command: ActionCommand) -> SceneSnapshot:
        self._apply_command_targets(command)
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(track_telemetry=True)
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        assert self._state_0 is not None and self._handles is not None and self._episode is not None
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        rh = self._handles.robot
        arm_q = tuple(float(v) for v in jq[rh.q_start : rh.q_start + 6])
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            tool_action=self._last_tool_action,
            wrist_pose=pose_from_body_q(bq[rh.wrist_body_idx]),
            sled_pose=pose_from_body_q(bq[self._handles.rail_sled_body_idx]),
            jam_latch_pose=pose_from_body_q(bq[self._handles.jam_latch_body_idx]),
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric)
