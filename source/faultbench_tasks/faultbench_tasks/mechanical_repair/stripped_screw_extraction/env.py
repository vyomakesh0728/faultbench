"""Newton simulation environment for Task #9: Stripped Screw Extraction (Single-arm FR3)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.mechanical_repair._common import (
    find_fr3_finger_bodies,
    make_single_fr3_command,
    pose_from_body_q,
)
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.domain import (
    EpisodeSpec,
    ExtractionTelemetry,
    SceneSnapshot,
    ToolKind,
    sample_episode_spec,
)
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.rubric import evaluate_rubric
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.scene import (
    StrippedScrewSceneHandles,
    build_stripped_screw_model,
)


class StrippedScrewExtractionEnv(NewtonTaskEnv):
    """Single-arm FR3 stripped screw extraction environment backed by Newton SolverMuJoCo."""

    task_id = "mechanical_repair/stripped_screw_extraction"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: StrippedScrewSceneHandles | None = None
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

        self._step_index: int = 0
        self._sim_time_s: float = 0.0
        self._last_tool_action: float = 0.0
        self._last_gripper_cmd: float = 0.035
        self._held_tool: ToolKind | None = None
        self._holding_screw: bool = False
        self._prev_extractor_yaw: float | None = None
        self._step_standoff_force_n: float = 0.0
        self._telemetry = ExtractionTelemetry()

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
            self._handles.screw_body_idx,
            self._handles.extractor_body_idx,
            self._handles.standard_driver_body_idx,
        )

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "site": ep.target_site.site_id,
            "strip_variant": ep.strip_variant.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        return {
            "extract_pct": round(tel.extraction_progress * 100.0, 1),
            "pcb_f_n": round(tel.peak_pcb_contact_force_n, 3),
            "standoff_f_n": round(tel.peak_standoff_force_n, 3),
            "eng_steps": tel.extractor_engaged_steps,
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        pcb_xy = ep.pcb_xy if ep is not None else self._cfg.workcell.pcb_xy
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.02, -0.04, 0.16),
                distance=1.18,
                elevation_deg=-28.0,
                azimuth_deg=118.0,
                fovy_deg=44.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(pcb_xy[0], pcb_xy[1] - 0.02, 0.045),
                distance=0.42,
                elevation_deg=-34.0,
                azimuth_deg=110.0,
                fovy_deg=42.0,
            ),
        }

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        tel = snapshot.telemetry
        ep = snapshot.episode
        if tel.extraction_progress < 0.99:
            phase = "1/2 EXTRACT STRIPPED SCREW"
            key = "bimanual_peel"
        elif snapshot.holding_screw or math.hypot(
            snapshot.screw_pose.pos[0] - ep.scrap_tray_xy[0],
            snapshot.screw_pose.pos[1] - ep.scrap_tray_xy[1],
        ) > self._cfg.rubric.max_scrap_tray_dist_m:
            phase = "2/2 REMOVE TO SCRAP TRAY"
            key = "compliant_place"
        else:
            phase = "COMPLETE"
            key = "complete"
        return {
            "phase": phase,
            "phase_key": key,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.target_site.site_id} | {ep.strip_variant.value}",
            "metrics": (
                f"Extract {tel.extraction_progress * 100:3.0f}%  |  "
                f"PCB {tel.peak_pcb_contact_force_n:.2f} N  |  "
                f"Standoff {tel.peak_standoff_force_n:.2f} N"
            ),
            "status": "",
        }

    def reset(self, seed: int) -> SceneSnapshot:
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_stripped_screw_model(self._episode, self._cfg)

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
        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=[
                self._handles.pcb_shape_label,
                self._handles.smd_keepout_shape_label,
                self._handles.standoff_shape_label,
            ],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._finger_bodies = find_fr3_finger_bodies(self._model, self._handles.robot.tcp_body_idx)
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[self._finger_bodies[0], self._finger_bodies[1]],
            counterpart_bodies=[
                self._handles.screw_body_idx,
                self._handles.extractor_body_idx,
                self._handles.standard_driver_body_idx,
            ],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._step_index = 0
        self._sim_time_s = 0.0
        self._last_tool_action = 0.0
        self._last_gripper_cmd = self._cfg.mount.ready_gripper_width
        self._held_tool = None
        self._holding_screw = False
        self._prev_extractor_yaw = None
        self._step_standoff_force_n = 0.0
        self._telemetry = ExtractionTelemetry()

        ready_cmd = make_single_fr3_command(
            self._cfg.mount.ready_arm_q,
            self._cfg.mount.ready_gripper_width,
        )
        self._apply_command_targets(ready_cmd)
        for _ in range(12):
            self._step_physics_substep(track_telemetry=False)
        self._telemetry = ExtractionTelemetry()
        return self.snapshot()

    def _apply_command_targets(self, command: ActionCommand) -> None:
        if not isinstance(command, RobotCommand):
            raise TypeError(f"StrippedScrewExtractionEnv expects RobotCommand, got {type(command).__name__}")
        arm = command.arms[0]
        if len(arm.joint_q) != 7:
            raise ValueError(f"Single-arm FR3 expects 7 joints, got {len(arm.joint_q)}")
        gw = self._last_gripper_cmd if arm.gripper_width is None else float(max(0.0, min(0.04, arm.gripper_width)))
        self._last_gripper_cmd = gw
        self._last_tool_action = float(arm.tool_action)

        assert self._control is not None and self._handles is not None
        targets = self._control.joint_target_q.numpy()
        rh = self._handles.robot
        targets[rh.dof_start : rh.dof_start + 7] = arm.joint_q
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (gw, gw)
        self._control.joint_target_q.assign(targets)

    def _compute_thread_wrenches(self) -> np.ndarray:
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        assert self._episode is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        if self._telemetry.extraction_progress >= 0.999:
            return body_f

        bq = self._state_0.body_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        sx, sy = self._episode.target_site.world_xy
        z_target = (
            self._episode.target_site.standoff_top_z
            + 0.009
            + self._telemetry.extraction_progress * self._cfg.extraction.thread_travel_m
        )
        screw_idx = self._handles.screw_body_idx
        p = bq[screw_idx, :3].astype(np.float64)
        v = bqd[screw_idx, :3].astype(np.float64)
        dp = p - np.array([sx, sy, z_target], dtype=np.float64)
        force = -(
            self._cfg.extraction.thread_stiffness_n_per_m * dp
            + self._cfg.extraction.thread_damping_ns_per_m * v
        )
        mag = float(np.linalg.norm(force))
        if mag > self._cfg.extraction.max_thread_wrench_n:
            force *= self._cfg.extraction.max_thread_wrench_n / mag
        body_f[screw_idx, :3] = force.astype(np.float32)
        return body_f

    def _step_physics_substep(self, track_telemetry: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        self._state_0.body_f.assign(self._compute_thread_wrenches())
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
        assert self._grasp_sensor is not None and self._state_0 is not None
        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()

        pcb_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.pcb_shape_label]]))
        smd_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.smd_keepout_shape_label]]))
        standoff_f = float(np.linalg.norm(forces[self._sensor_rows[self._handles.standoff_shape_label]]))

        # Subtract nominal resting weight of screw (~0.12 N) from standoff contact
        pcb_net = max(pcb_f, smd_f)
        if pcb_net < 0.25:
            pcb_net = 0.0
        standoff_net = max(0.0, standoff_f - 0.20)
        self._step_standoff_force_n = max(self._step_standoff_force_n, standoff_net)

        peak_pcb = max(self._telemetry.peak_pcb_contact_force_n, pcb_net)
        peak_standoff = max(self._telemetry.peak_standoff_force_n, standoff_net)
        damaged = self._telemetry.thread_damaged or (peak_standoff > self._cfg.rubric.max_thread_damage_force_n)

        # Update finger grasp tracking via SensorContact + gripper closure
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        gf = self._grasp_sensor.force_matrix.numpy()
        lf_row = self._grasp_sense_row[self._finger_bodies[0]]
        rf_row = self._grasp_sense_row[self._finger_bodies[1]]
        bq = self._state_0.body_q.numpy()
        tcp_p = bq[self._handles.robot.tcp_body_idx, :3].astype(np.float64)

        def _is_grasped(body_idx: int, dist_tol: float) -> bool:
            col = self._grasp_cp_col[body_idx]
            f_l = float(np.linalg.norm(gf[lf_row, col]))
            f_r = float(np.linalg.norm(gf[rf_row, col]))
            dist = float(np.linalg.norm(bq[body_idx, :3].astype(np.float64) - tcp_p))
            return self._last_gripper_cmd < 0.018 and ((f_l > 0.05 and f_r > 0.05) or dist < dist_tol)

        if _is_grasped(self._handles.extractor_body_idx, 0.032):
            self._held_tool = ToolKind.LEFT_HAND_EXTRACTOR
        elif _is_grasped(self._handles.standard_driver_body_idx, 0.032):
            self._held_tool = ToolKind.STANDARD_DRIVER
        else:
            self._held_tool = None

        self._holding_screw = _is_grasped(self._handles.screw_body_idx, 0.024)

        self._telemetry = ExtractionTelemetry(
            extraction_progress=self._telemetry.extraction_progress,
            extractor_engaged_steps=self._telemetry.extractor_engaged_steps,
            wrong_tool_attempts=self._telemetry.wrong_tool_attempts,
            correct_tool_used=self._telemetry.correct_tool_used,
            peak_pcb_contact_force_n=peak_pcb,
            peak_standoff_force_n=peak_standoff,
            thread_damaged=damaged,
        )

    def _update_extraction_progression(self) -> None:
        assert self._state_0 is not None and self._handles is not None and self._episode is not None
        bq = self._state_0.body_q.numpy()
        screw_p = bq[self._handles.screw_body_idx, :3].astype(np.float64)
        ext_cfg = self._cfg.extraction

        prog = self._telemetry.extraction_progress
        eng_steps = self._telemetry.extractor_engaged_steps
        wrong_attempts = self._telemetry.wrong_tool_attempts
        correct_used = self._telemetry.correct_tool_used

        if self._held_tool == ToolKind.LEFT_HAND_EXTRACTOR and self._last_tool_action > 0.2:
            tool_row = bq[self._handles.extractor_body_idx]
            tool_p = tool_row[:3].astype(np.float64)
            tool_yaw = pose_from_body_q(tool_row).yaw_rad
            delta_yaw = 0.0
            if self._prev_extractor_yaw is not None:
                delta_yaw = ((tool_yaw - self._prev_extractor_yaw + math.pi) % (2.0 * math.pi)) - math.pi
            self._prev_extractor_yaw = tool_yaw
            xy_err = float(np.linalg.norm(tool_p[:2] - screw_p[:2]))
            z_err = abs(float(tool_p[2] - (screw_p[2] + 0.036)))
            if (
                xy_err < ext_cfg.engage_xy_tol_m
                and z_err < ext_cfg.engage_z_tol_m
                and delta_yaw >= ext_cfg.min_ccw_step_yaw_rad
                and (self._step_standoff_force_n >= ext_cfg.min_engage_contact_force_n or prog > 0.15)
            ):
                correct_used = True
                eng_steps += 1
                if prog < 1.0:
                    prog = min(1.0, prog + ext_cfg.unthread_rate_per_s * self._cfg.sim.control_dt)
        elif self._held_tool == ToolKind.STANDARD_DRIVER and self._last_tool_action > 0.2:
            self._prev_extractor_yaw = None
            tool_p = bq[self._handles.standard_driver_body_idx, :3].astype(np.float64)
            xy_err = float(np.linalg.norm(tool_p[:2] - screw_p[:2]))
            if xy_err < ext_cfg.engage_xy_tol_m:
                wrong_attempts += 1
                prog = min(0.08, prog + 0.01)
        else:
            tool_row = bq[self._handles.extractor_body_idx]
            self._prev_extractor_yaw = pose_from_body_q(tool_row).yaw_rad

        self._telemetry = ExtractionTelemetry(
            extraction_progress=prog,
            extractor_engaged_steps=eng_steps,
            wrong_tool_attempts=wrong_attempts,
            correct_tool_used=correct_used,
            peak_pcb_contact_force_n=self._telemetry.peak_pcb_contact_force_n,
            peak_standoff_force_n=self._telemetry.peak_standoff_force_n,
            thread_damaged=self._telemetry.thread_damaged,
        )

    def step(self, command: ActionCommand) -> SceneSnapshot:
        self._apply_command_targets(command)
        self._step_standoff_force_n = 0.0
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(track_telemetry=True)
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        self._update_extraction_progression()
        return self.snapshot()

    def snapshot(self) -> SceneSnapshot:
        assert self._state_0 is not None and self._handles is not None and self._episode is not None
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        rh = self._handles.robot
        arm_q = tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7])
        gw = float(0.5 * (jq[rh.q_start + 7] + jq[rh.q_start + 8]))
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=gw,
            tcp_pose=pose_from_body_q(bq[rh.tcp_body_idx]),
            screw_pose=pose_from_body_q(bq[self._handles.screw_body_idx]),
            extractor_pose=pose_from_body_q(bq[self._handles.extractor_body_idx]),
            standard_driver_pose=pose_from_body_q(bq[self._handles.standard_driver_body_idx]),
            held_tool=self._held_tool,
            holding_screw=self._holding_screw,
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric)
