"""Newton simulation environment for Task #17: Damaged Cable Retermination & Crimping (Dual-arm FR3)."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import ActionCommand, DualArmCommand, RobotCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_tasks.networking.common import quat_rotate_vec, quat_to_yaw_and_tilt
from faultbench_tasks.networking.damaged_cable_retermination_crimping.cfg import TaskCfg
from faultbench_tasks.networking.damaged_cable_retermination_crimping.domain import (
    BodyPose,
    CableTelemetry,
    EpisodeSpec,
    PinoutStandard,
    SceneSnapshot,
    TaskPhase,
    compute_modeled_pull_strength_n,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.networking.damaged_cable_retermination_crimping.rubric import evaluate_rubric
from faultbench_tasks.networking.damaged_cable_retermination_crimping.scene import (
    CableCrimpSceneHandles,
    DAMAGED_END_HALF_EXTENTS,
    JACKET_HALF_EXTENTS,
    PLUG_HALF_EXTENTS,
    TRUNK_HALF_EXTENTS,
    build_cable_crimp_model,
)


class DamagedCableReterminationCrimpingEnv(NewtonTaskEnv):
    """Dual-arm FR3 cable cutting, stripping, and crimping environment backed by Newton SolverMuJoCo."""

    task_id = "networking/damaged_cable_retermination_crimping"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: CableCrimpSceneHandles | None = None
        self._solver: newton.solvers.SolverMuJoCo | None = None
        self._state_0: newton.State | None = None
        self._state_1: newton.State | None = None
        self._control: newton.Control | None = None
        self._contacts: newton.Contacts | None = None
        self._observables = None
        self._contact_sensor: SensorContact | None = None
        self._sensor_rows: dict[str, int] = {}
        self._telemetry = CableTelemetry()
        self._prev_right_grip_cmd: float = 0.035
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
        indices = [
            self._handles.cable_trunk_body_idx,
            self._handles.jacket_sleeve_body_idx,
            self._handles.damaged_end_body_idx,
            self._handles.crimper_head_body_idx,
        ]
        indices.extend(h.body_idx for h in self._handles.plugs)
        return tuple(indices)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "pinout": ep.required_pinout.value,
            "damage": ep.damage_variant.value,
            "cable_gauge": ep.cable_gauge.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        tel = snapshot.telemetry
        pull_n = compute_modeled_pull_strength_n(
            tel,
            snapshot.episode.required_pinout,
            self._cfg.rubric.min_crimp_force_n,
            self._cfg.rubric.max_safe_crimp_force_n,
            self._cfg.rubric.min_crimp_travel_mm,
        )
        return {
            "cut_n": round(float(tel.peak_cut_force_n), 3),
            "crimp_n": round(float(tel.peak_crimp_force_n), 3),
            "crimp_mm": round(float(tel.peak_crimp_travel_mm), 2),
            "pull_n": round(float(pull_n), 1),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        cx, cy = ep.clamp_xy if ep is not None else (-0.045, 0.0)
        return {
            "wide": CameraSpec("wide", (0.0, 0.0, 0.25), 1.40, -28.0, 90.0, 45.0),
            "closeup": CameraSpec("closeup", (cx + 0.04, cy + 0.02, 0.045), 0.48, -36.0, 80.0, 42.0),
            "phase_closeup": CameraSpec("phase_closeup", (cx, cy, 0.045), 0.38, -34.0, 74.0, 40.0),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        if phase in (TaskPhase.CUT_DAMAGED_END, TaskPhase.STRIP_JACKET):
            return CameraSpec("phase_closeup", (ep.clamp_xy[0], ep.clamp_xy[1], 0.048), 0.36, -34.0, 76.0, 40.0)
        if phase == TaskPhase.SEAT_PLUG:
            return CameraSpec(
                "phase_closeup",
                (0.5 * (ep.clamp_xy[0] + ep.plug_tray_xy[0]), 0.5 * (ep.clamp_xy[1] + ep.plug_tray_xy[1]), 0.05),
                0.46,
                -36.0,
                68.0,
                42.0,
            )
        return CameraSpec(
            "phase_closeup",
            (ep.crimper_nest_xy[0] + 0.02, ep.crimper_nest_xy[1], 0.050),
            0.36,
            -32.0,
            82.0,
            40.0,
        )

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        labels = {
            TaskPhase.CUT_DAMAGED_END: "1/4 CUT DAMAGED CABLE END",
            TaskPhase.STRIP_JACKET: "2/4 BIMANUAL JACKET STRIP",
            TaskPhase.SEAT_PLUG: f"3/4 SEAT {ep.required_pinout.value} PLUG",
            TaskPhase.CRIMP_CONNECTOR: "4/4 BIMANUAL CRIMP PRESS",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric)
            ok_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {ok_n}/{len(rep.criteria)}"
        tel = snapshot.telemetry
        pull_n = compute_modeled_pull_strength_n(
            tel,
            ep.required_pinout,
            self._cfg.rubric.min_crimp_force_n,
            self._cfg.rubric.max_safe_crimp_force_n,
            self._cfg.rubric.min_crimp_travel_mm,
        )
        return {
            "phase": labels[phase],
            "phase_key": phase.value,
            "context": f"t={snapshot.sim_time_s:5.2f}s | {ep.required_pinout.value} | {ep.damage_variant.value}",
            "metrics": (
                f"Cut={tel.peak_cut_force_n:4.1f}N  |  Strip={'OK' if tel.jacket_stripped else 'NO'}  |  "
                f"Crimp={tel.peak_crimp_force_n:4.1f}N ({tel.peak_crimp_travel_mm:4.1f}mm)  |  Pull={pull_n:4.1f}N"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Dual-FR3 Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_cable_crimp_model(self._episode, self._cfg)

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
        self._contact_sensor = SensorContact(
            self._model,
            sensing_shapes=[
                self._handles.cutter_anvil_shape_label,
                self._handles.crimper_anvil_shape_label,
            ],
            request_contact_attributes=False,
        )
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        self._telemetry = CableTelemetry()
        self._prev_right_grip_cmd = self._cfg.robot.right_arm.ready_gripper_width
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
            self._step_physics_substep(apply_couplings=False)
        self._telemetry = CableTelemetry()
        return self.snapshot()

    def _apply_command_targets(self, command: ActionCommand) -> None:
        assert self._control is not None and self._handles is not None
        if isinstance(command, DualArmCommand):
            lq, lg = command.left_arm_q, float(command.left_gripper_width)
            rq, rg = command.right_arm_q, float(command.right_gripper_width)
        elif isinstance(command, RobotCommand):
            la = command.arm("left")
            ra = command.arm("right")
            lq = la.joint_q
            lg = 0.035 if la.gripper_width is None else float(la.gripper_width)
            rq = ra.joint_q
            rg = 0.035 if ra.gripper_width is None else float(ra.gripper_width)
        else:
            raise TypeError(f"Unsupported command type: {type(command)}")

        targets = self._control.joint_target_q.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right
        targets[lh.dof_start : lh.dof_start + 7] = lq
        targets[lh.dof_start + 7 : lh.dof_start + 9] = (lg, lg)
        targets[rh.dof_start : rh.dof_start + 7] = rq
        targets[rh.dof_start + 7 : rh.dof_start + 9] = (rg, rg)
        self._control.joint_target_q.assign(targets)
        self._prev_right_grip_cmd = rg

    def _compute_coupling_wrenches(self) -> np.ndarray:
        """Compute cohesive cut-bond, strip-bond, and seated-plug coupling wrenches."""
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        bq = self._state_0.body_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        cp = self._cfg.cable_physics

        trunk_idx = self._handles.cable_trunk_body_idx
        jacket_idx = self._handles.jacket_sleeve_body_idx
        dmg_idx = self._handles.damaged_end_body_idx

        trunk_p = bq[trunk_idx, :3].astype(np.float64)
        trunk_q = bq[trunk_idx, 3:7].astype(np.float64)
        trunk_v = bqd[trunk_idx, :3].astype(np.float64)

        jacket_p = bq[jacket_idx, :3].astype(np.float64)
        jacket_v = bqd[jacket_idx, :3].astype(np.float64)

        # 1. Cohesive strip-bond holding outer jacket onto cable trunk tip until pulled off
        if not self._telemetry.jacket_stripped:
            nominal_jacket_p = trunk_p + quat_rotate_vec(
                trunk_q, np.array([TRUNK_HALF_EXTENTS[0] + JACKET_HALF_EXTENTS[0] + 0.003, 0.0, 0.0])
            )
            dp = jacket_p - nominal_jacket_p
            force = -(cp.strip_bond_kp * dp + cp.strip_bond_kd * (jacket_v - trunk_v))
            f_mag = float(np.linalg.norm(force))
            if f_mag > cp.strip_bond_max_force_n:
                force *= cp.strip_bond_max_force_n / f_mag
            body_f[jacket_idx, :3] += force.astype(np.float32)
            body_f[trunk_idx, :3] -= force.astype(np.float32)

        # 2. Cohesive cut-bond holding damaged end until cutter anvil force severs it
        if not self._telemetry.damaged_end_severed:
            dmg_p = bq[dmg_idx, :3].astype(np.float64)
            dmg_v = bqd[dmg_idx, :3].astype(np.float64)
            nominal_dmg_p = jacket_p + np.array([JACKET_HALF_EXTENTS[0] + DAMAGED_END_HALF_EXTENTS[0] + 0.004, 0.0, 0.0])
            dp = dmg_p - nominal_dmg_p
            force = -(cp.cut_bond_kp * dp + cp.cut_bond_kd * (dmg_v - jacket_v))
            f_mag = float(np.linalg.norm(force))
            if f_mag > cp.cut_bond_max_force_n:
                force *= cp.cut_bond_max_force_n / f_mag
            body_f[dmg_idx, :3] += force.astype(np.float32)
            body_f[jacket_idx, :3] -= force.astype(np.float32)

        # 3. Seated modular plug coupled to the stripped cable trunk tip (so they move together to crimper!)
        if self._telemetry.plug_seated and self._telemetry.installed_plug_id is not None:
            ph = next(h for h in self._handles.plugs if h.plug_id == self._telemetry.installed_plug_id)
            plug_p = bq[ph.body_idx, :3].astype(np.float64)
            plug_v = bqd[ph.body_idx, :3].astype(np.float64)
            nominal_plug_p = trunk_p + quat_rotate_vec(
                trunk_q, np.array([TRUNK_HALF_EXTENTS[0] + PLUG_HALF_EXTENTS[0] + 0.003, 0.0, 0.001])
            )
            dp = plug_p - nominal_plug_p
            force = -(cp.plug_bond_kp * dp + cp.plug_bond_kd * (plug_v - trunk_v))
            f_mag = float(np.linalg.norm(force))
            if f_mag > cp.plug_bond_max_force_n:
                force *= cp.plug_bond_max_force_n / f_mag
            body_f[ph.body_idx, :3] += force.astype(np.float32)
            body_f[trunk_idx, :3] -= force.astype(np.float32)

        return body_f

    def _step_physics_substep(self, apply_couplings: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        if apply_couplings:
            body_f = self._compute_coupling_wrenches()
            self._state_0.body_f.assign(body_f)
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

        cut_row = self._sensor_rows[self._handles.cutter_anvil_shape_label]
        crimp_row = self._sensor_rows[self._handles.crimper_anvil_shape_label]
        cut_f = float(np.linalg.norm(forces[cut_row]))
        crimp_f = float(np.linalg.norm(forces[crimp_row]))

        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()

        left_tcp = bq[self._handles.robots.left.tcp_body_idx, :3].astype(np.float64)
        right_tcp = bq[self._handles.robots.right.tcp_body_idx, :3].astype(np.float64)
        trunk_p = bq[self._handles.cable_trunk_body_idx, :3].astype(np.float64)
        trunk_q = bq[self._handles.cable_trunk_body_idx, 3:7].astype(np.float64)
        jacket_p = bq[self._handles.jacket_sleeve_body_idx, :3].astype(np.float64)

        tel = self._telemetry
        peak_cut = max(tel.peak_cut_force_n, cut_f)
        damaged_severed = tel.damaged_end_severed or (peak_cut >= self._cfg.rubric.min_cut_force_n)

        # Track jacket stripping separation
        nominal_jacket_p = trunk_p + quat_rotate_vec(
            trunk_q, np.array([TRUNK_HALF_EXTENTS[0] + JACKET_HALF_EXTENTS[0] + 0.003, 0.0, 0.0])
        )
        strip_sep = float(np.linalg.norm(jacket_p - nominal_jacket_p))
        peak_strip_sep = max(tel.peak_strip_sep_m, strip_sep)
        jacket_stripped = tel.jacket_stripped
        bimanual_strip = tel.bimanual_strip_verified
        if not jacket_stripped and strip_sep >= self._cfg.cable_physics.strip_release_sep_m:
            jacket_stripped = True
            left_holding_trunk = float(np.linalg.norm(left_tcp[:2] - trunk_p[:2])) < 0.045
            right_pulling_jacket = float(np.linalg.norm(right_tcp - jacket_p)) < 0.060
            if left_holding_trunk and right_pulling_jacket:
                bimanual_strip = True

        # Track modular plug seating onto stripped cable tip
        installed_plug_id = tel.installed_plug_id
        installed_pinout = tel.installed_pinout
        plug_seated = tel.plug_seated
        if not plug_seated and jacket_stripped:
            tip_target = trunk_p + quat_rotate_vec(
                trunk_q, np.array([TRUNK_HALF_EXTENTS[0] + PLUG_HALF_EXTENTS[0] + 0.003, 0.0, 0.0])
            )
            for ph in self._handles.plugs:
                pp = bq[ph.body_idx, :3].astype(np.float64)
                xy_err = math.hypot(pp[0] - tip_target[0], pp[1] - tip_target[1])
                z_err = abs(pp[2] - tip_target[2])
                if xy_err < self._cfg.rubric.max_plug_xy_error_m and z_err < 0.010 and self._prev_right_grip_cmd > 0.016:
                    installed_plug_id = ph.plug_id
                    installed_pinout = ph.pinout
                    plug_seated = True
                    break

        # Track crimper press die travel & force while cable/plug is in crimper nest
        crimp_q = float(jq[int(q_starts[self._handles.crimper_joint_idx])])
        crimp_travel_mm = max(0.0, -crimp_q * 1000.0)
        peak_crimp_f = max(tel.peak_crimp_force_n, crimp_f)
        peak_crimp_travel = max(tel.peak_crimp_travel_mm, crimp_travel_mm)

        plug_at_crimper = tel.plug_at_crimper_during_press
        if not plug_at_crimper and plug_seated and installed_plug_id is not None and crimp_travel_mm >= 3.0:
            ph = next(h for h in self._handles.plugs if h.plug_id == installed_plug_id)
            pp = bq[ph.body_idx, :3].astype(np.float64)
            cnx, cny = self._episode.crimper_nest_xy
            if math.hypot(pp[0] - cnx, pp[1] - cny) < 0.048:
                plug_at_crimper = True

        self._telemetry = CableTelemetry(
            damaged_end_severed=damaged_severed,
            peak_cut_force_n=peak_cut,
            jacket_stripped=jacket_stripped,
            bimanual_strip_verified=bimanual_strip,
            peak_strip_sep_m=peak_strip_sep,
            installed_plug_id=installed_plug_id,
            installed_pinout=installed_pinout,
            plug_seated=plug_seated,
            plug_at_crimper_during_press=plug_at_crimper,
            peak_crimp_force_n=peak_crimp_f,
            peak_crimp_travel_mm=peak_crimp_travel,
        )

    def step(self, command: ActionCommand) -> SceneSnapshot:
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")
        self._apply_command_targets(command)
        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(apply_couplings=True)
            self._update_telemetry()
        self._step_index += 1
        self._sim_time_s = self._step_index * self._cfg.sim.control_dt
        return self.snapshot()

    def _body_pose(self, bq: np.ndarray, body_idx: int) -> BodyPose:
        row = bq[body_idx]
        yaw, tilt = quat_to_yaw_and_tilt(row[3:7])
        return BodyPose(
            pos=(float(row[0]), float(row[1]), float(row[2])),
            quat_xyzw=(float(row[3]), float(row[4]), float(row[5]), float(row[6])),
            yaw_rad=yaw,
            tilt_rad=tilt,
        )

    def snapshot(self) -> SceneSnapshot:
        if self._state_0 is None or self._handles is None or self._episode is None or self._model is None:
            raise RuntimeError("Environment must be reset(seed) before calling snapshot()")
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()
        ltcp = bq[self._handles.robots.left.tcp_body_idx, :3]
        rtcp = bq[self._handles.robots.right.tcp_body_idx, :3]
        crimp_travel = max(0.0, -float(jq[int(q_starts[self._handles.crimper_joint_idx])]) * 1000.0)
        plug_poses = tuple(
            (ph.plug_id, ph.pinout, self._body_pose(bq, ph.body_idx)) for ph in self._handles.plugs
        )
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            left_tcp_pos=(float(ltcp[0]), float(ltcp[1]), float(ltcp[2])),
            right_tcp_pos=(float(rtcp[0]), float(rtcp[1]), float(rtcp[2])),
            cable_trunk_pose=self._body_pose(bq, self._handles.cable_trunk_body_idx),
            damaged_end_pose=self._body_pose(bq, self._handles.damaged_end_body_idx),
            jacket_sleeve_pose=self._body_pose(bq, self._handles.jacket_sleeve_body_idx),
            plug_poses=plug_poses,
            crimper_travel_mm=crimp_travel,
            telemetry=self._telemetry,
        )

    def evaluate_rubric(self) -> RubricReport:
        snap = self.snapshot()
        return evaluate_rubric(snap, snap.episode, self._cfg.rubric)
