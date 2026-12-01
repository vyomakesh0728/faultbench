"""Newton simulation environment for VRAM thermal pad replacement (Task #2, P1).

Single owner of live Newton simulation state, per-segment flexible release-liner
peel physics, 2-layer compliant pad compression telemetry, and label-verified
SensorContact telemetry. Exposes read-only ``SceneSnapshot`` objects and
delegates verification to pure ``evaluate_rubric``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand, RubricReport
from faultbench.core.video import CameraSpec
from faultbench_assets.consumables.thermal_pads import RELEASE_LINER_SPEC
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    BodyPose,
    DropEvent,
    EpisodeSpec,
    GraspState,
    LinerFilmState,
    PadObservation,
    SafetyTelemetry,
    SceneSnapshot,
    StageAudit,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.rubric import evaluate_rubric
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.scene import (
    LINER_SEGMENT_LOCAL_X,
    VramSceneHandles,
    build_vram_replacement_model,
)


@dataclass
class _PadPeelTracker:
    """Per-segment peel bond state for the 3 film segments (seg 0, 1, 2)."""

    seg_detached: list[bool] = field(default_factory=lambda: [False, False, False])
    seg_progress: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bimanual_peeled: bool = False

    @property
    def detached(self) -> bool:
        return all(self.seg_detached)

    @property
    def peel_progress(self) -> float:
        return float(sum(self.seg_progress) / len(self.seg_progress))


def _quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    # World-Z component of body local +Z axis = 1 - 2*(x^2 + y^2)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


def _quat_rotate_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q_xyzw[:3]
    qw = float(q_xyzw[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


class VramThermalPadReplacementEnv(NewtonTaskEnv):
    """Dual-arm FR3 VRAM thermal pad replacement environment backed by Newton SolverMuJoCo."""

    task_id = "gpu_thermal/vram_thermal_pad_replacement"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: VramSceneHandles | None = None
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
        self._left_finger_bodies: tuple[int, int] = (-1, -1)
        self._right_finger_bodies: tuple[int, int] = (-1, -1)
        self._grasp_state = GraspState()
        self._stage_audit = StageAudit()
        self._left_hold_steps: int = 0
        self._right_hold_steps: int = 0
        self._left_loss_streak: int = 0
        self._right_loss_streak: int = 0
        self._left_tracked_obj: str | None = None
        self._right_tracked_obj: str | None = None
        self._bimanual_contact_peel_seen: bool = False
        self._prev_left_grip_cmd: float = 0.035
        self._prev_right_grip_cmd: float = 0.035
        self._peel_trackers: dict[str, _PadPeelTracker] = {}
        self._safety = SafetyTelemetry()
        self._step_index = 0
        self._sim_time_s = 0.0
        self._last_cmd: DualArmCommand | None = None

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
        indices = [self._handles.damaged_pad_body_idx]
        for h in self._handles.fresh_pads:
            indices.extend([h.pad_body_idx, h.pad_top_body_idx, *h.liner_seg_body_indices])
        return tuple(indices)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        return {
            "site": ep.target_site.site_id,
            "thickness": ep.required_thickness.value,
            "damage": ep.damage_variant.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        audit = snapshot.stage_audit
        safety = snapshot.safety
        return {
            "drops": len(audit.unintended_drops),
            "curl_deg": round(float(audit.peak_liner_curl_deg), 2),
            "seat_n": round(float(safety.peak_seating_force_n), 3),
            "comp_mm": round(float(safety.peak_pad_compression_mm), 4),
        }

    def camera_presets(self) -> dict[str, CameraSpec]:
        ep = self._episode
        site_xy = ep.target_site.world_xy if ep is not None else (0.0, 0.06)
        tray_xy = ep.tray_xy if ep is not None else (-0.175, -0.155)
        anvil_xy = ep.peel_anvil_xy if ep is not None else (0.0, -0.145)
        scrap_xy = ep.scrap_bin_xy if ep is not None else (0.0, -0.275)
        pcb_xy = ep.pcb_xy if ep is not None else (0.0, 0.115)
        return {
            "wide": CameraSpec(
                name="wide",
                lookat=(0.0, -0.04, 0.28),
                distance=1.42,
                elevation_deg=-28.0,
                azimuth_deg=90.0,
                fovy_deg=45.0,
            ),
            "closeup": CameraSpec(
                name="closeup",
                lookat=(pcb_xy[0], pcb_xy[1] - 0.02, 0.045),
                distance=0.40,
                elevation_deg=-34.0,
                azimuth_deg=72.0,
                fovy_deg=42.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(site_xy[0], site_xy[1], 0.048),
                distance=0.34,
                elevation_deg=-36.0,
                azimuth_deg=65.0,
                fovy_deg=40.0,
            ),
            "tray_closeup": CameraSpec(
                name="tray_closeup",
                lookat=(tray_xy[0] + 0.02, tray_xy[1], 0.042),
                distance=0.34,
                elevation_deg=-42.0,
                azimuth_deg=55.0,
                fovy_deg=42.0,
            ),
            "peel_closeup": CameraSpec(
                name="peel_closeup",
                lookat=(anvil_xy[0] + 0.032, anvil_xy[1], 0.062),
                distance=0.30,
                elevation_deg=-24.0,
                azimuth_deg=42.0,
                fovy_deg=40.0,
            ),
            "scrap_closeup": CameraSpec(
                name="scrap_closeup",
                lookat=(scrap_xy[0], scrap_xy[1], 0.035),
                distance=0.36,
                elevation_deg=-40.0,
                azimuth_deg=60.0,
                fovy_deg=42.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        """Select an unobstructed station close-up camera driven by live physics state."""
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        sx, sy = ep.target_site.world_xy
        tx, ty = ep.tray_xy
        ax, ay = ep.peel_anvil_xy

        if phase == TaskPhase.REMOVE_DAMAGED_PAD:
            return CameraSpec(
                name="phase_closeup",
                lookat=(sx, sy, 0.052),
                distance=0.34,
                elevation_deg=-36.0,
                azimuth_deg=58.0,
                fovy_deg=40.0,
            )
        if phase == TaskPhase.SELECT_THICKNESS:
            return CameraSpec(
                name="phase_closeup",
                lookat=(tx + 0.025, ty, 0.048),
                distance=0.42,
                elevation_deg=-38.0,
                azimuth_deg=128.0,
                fovy_deg=42.0,
            )
        if phase == TaskPhase.BIMANUAL_PEEL:
            # Front-right oblique angle shows both hands & peeling PET film unobstructed
            return CameraSpec(
                name="phase_closeup",
                lookat=(ax + 0.045, ay, 0.072),
                distance=0.36,
                elevation_deg=-22.0,
                azimuth_deg=108.0,
                fovy_deg=42.0,
            )
        if phase == TaskPhase.COMPLIANT_PLACE:
            return CameraSpec(
                name="phase_closeup",
                lookat=(sx, sy, 0.052),
                distance=0.30,
                elevation_deg=-34.0,
                azimuth_deg=54.0,
                fovy_deg=38.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(ep.pcb_xy[0], ep.pcb_xy[1], 0.048),
            distance=0.32,
            elevation_deg=-42.0,
            azimuth_deg=70.0,
            fovy_deg=40.0,
        )

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        """Minimal simulation-state-driven HUD fields for video annotations."""
        ep = snapshot.episode
        phase = infer_task_phase(snapshot)
        req_pad = snapshot.pad_by_thickness(ep.required_thickness)
        phase_labels = {
            TaskPhase.REMOVE_DAMAGED_PAD: "1/4 REMOVE DAMAGED PAD",
            TaskPhase.SELECT_THICKNESS: f"2/4 SELECT {ep.required_thickness.value} PAD",
            TaskPhase.BIMANUAL_PEEL: "3/4 BIMANUAL FILM PEEL",
            TaskPhase.COMPLIANT_PLACE: "4/4 COMPLIANT SEAT",
            TaskPhase.COMPLETE: "COMPLETE",
        }
        status = ""
        if phase == TaskPhase.COMPLETE:
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric, snapshot.safety)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        return {
            "phase": phase_labels[phase],
            "phase_key": phase.value,
            "context": (
                f"t={snapshot.sim_time_s:5.2f}s | {ep.target_site.site_id} | "
                f"req={ep.required_thickness.value} | dmg={ep.damage_variant.value}"
            ),
            "metrics": (
                f"Peel {req_pad.peel_progress * 100:3.0f}% (curl {snapshot.stage_audit.peak_liner_curl_deg:4.1f} deg)  |  "
                f"Seat {snapshot.safety.peak_seating_force_n:4.2f} N (comp {snapshot.safety.peak_pad_compression_mm:.3f} mm)  |  "
                f"Die {snapshot.safety.peak_die_contact_force_n:.2f} N  |  Drops {len(snapshot.stage_audit.unintended_drops)}"
            ),
            "status": status,
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_vram_replacement_model(self._episode, self._cfg)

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
                self._handles.die_shape_label,
                self._handles.vrm_west_shape_label,
                self._handles.vrm_east_shape_label,
                self._handles.target_vram_shape_label,
            ],
            request_contact_attributes=False,
        )
        # Map SensorContact rows explicitly by shape label (SensorContact sorts by shape_index!)
        self._sensor_rows = {
            self._model.shape_label[int(shape_idx)]: row
            for row, shape_idx in enumerate(self._contact_sensor.sensing_indices)
        }

        # Contact-aware grasp sensor: resolve FR3 finger bodies by label (no hardcoded index offsets)
        body_labels = [str(lbl) for lbl in self._model.body_label]
        lh_tcp = self._handles.robots.left.tcp_body_idx
        rh_tcp = self._handles.robots.right.tcp_body_idx

        def _find_arm_fingers(tcp_idx: int) -> tuple[int, int]:
            lo = max(0, tcp_idx - 4)
            hi = min(len(body_labels), tcp_idx + 8)
            lf = next(i for i in range(lo, hi) if "leftfinger" in body_labels[i].lower())
            rf = next(i for i in range(lo, hi) if "rightfinger" in body_labels[i].lower())
            return (lf, rf)

        self._left_finger_bodies = _find_arm_fingers(lh_tcp)
        self._right_finger_bodies = _find_arm_fingers(rh_tcp)
        grasp_counterparts: list[int] = [self._handles.damaged_pad_body_idx]
        for h in self._handles.fresh_pads:
            grasp_counterparts.extend([h.pad_body_idx, h.pad_top_body_idx, h.liner_seg_body_indices[-1]])
        self._grasp_sensor = SensorContact(
            self._model,
            sensing_bodies=[
                self._left_finger_bodies[0],
                self._left_finger_bodies[1],
                self._right_finger_bodies[0],
                self._right_finger_bodies[1],
            ],
            counterpart_bodies=grasp_counterparts,
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        self._peel_trackers = {h.pad_id: _PadPeelTracker() for h in self._handles.fresh_pads}
        self._safety = SafetyTelemetry()
        self._grasp_state = GraspState()
        self._stage_audit = StageAudit()
        self._left_hold_steps = 0
        self._right_hold_steps = 0
        self._left_loss_streak = 0
        self._right_loss_streak = 0
        self._left_tracked_obj = None
        self._right_tracked_obj = None
        self._bimanual_contact_peel_seen = False
        self._prev_left_grip_cmd = self._cfg.robot.left_arm.ready_gripper_width
        self._prev_right_grip_cmd = self._cfg.robot.right_arm.ready_gripper_width
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = DualArmCommand(
            left_arm_q=self._cfg.robot.left_arm.ready_arm_q,
            left_gripper_width=self._cfg.robot.left_arm.ready_gripper_width,
            right_arm_q=self._cfg.robot.right_arm.ready_arm_q,
            right_gripper_width=self._cfg.robot.right_arm.ready_gripper_width,
        )
        self._last_cmd = ready_cmd

        # Brief deterministic settling under gravity so all pads & flexible liners sit flush
        self._apply_command_targets(ready_cmd)
        for _ in range(16):
            self._step_physics_substep(track_peel=False)
        self._safety = SafetyTelemetry()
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

    def _compute_peel_wrenches(self, track_peel: bool) -> np.ndarray:
        """Compute per-segment cohesive peel wrenches for the 4-segment flexible liners."""
        assert self._model is not None and self._state_0 is not None and self._handles is not None
        assert self._episode is not None
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        body_q = self._state_0.body_q.numpy()
        body_qd = self._state_0.body_qd.numpy()
        peel_cfg = self._cfg.peel
        anvil_x, anvil_y = self._episode.peel_anvil_xy
        left_tcp = body_q[self._handles.robots.left.tcp_body_idx, :3].astype(np.float64)
        right_tcp = body_q[self._handles.robots.right.tcp_body_idx, :3].astype(np.float64)

        for handle in self._handles.fresh_pads:
            tracker = self._peel_trackers[handle.pad_id]
            if tracker.detached:
                continue

            pad_tf = body_q[handle.pad_top_body_idx]
            pad_p = pad_tf[:3].astype(np.float64)
            pad_q = pad_tf[3:7].astype(np.float64)
            pad_v = body_qd[handle.pad_top_body_idx, :3].astype(np.float64)
            pad_w = body_qd[handle.pad_top_body_idx, 3:6].astype(np.float64)

            z_offset = 0.25 * handle.thickness.thickness_m + 0.5 * RELEASE_LINER_SPEC.film_thickness_z + 0.0002

            # Check if both arms are actively engaged at the peel station during peeling
            pad_held_by_left = float(np.linalg.norm(left_tcp[:2] - pad_p[:2])) < 0.035 and (
                math.hypot(pad_p[0] - anvil_x, pad_p[1] - anvil_y) < 0.045
            )
            tab_p = body_q[handle.liner_seg_body_indices[-1], :3].astype(np.float64)
            tab_held_by_right = float(np.linalg.norm(right_tcp - tab_p)) < 0.065

            # Apply cohesive bond independently to the 3 film segments (seg 0, 1, 2)
            for seg_idx in range(3):
                if tracker.seg_detached[seg_idx]:
                    continue

                seg_body = handle.liner_seg_body_indices[seg_idx]
                seg_tf = body_q[seg_body]
                seg_p = seg_tf[:3].astype(np.float64)
                seg_q = seg_tf[3:7].astype(np.float64)
                seg_v = body_qd[seg_body, :3].astype(np.float64)
                seg_w = body_qd[seg_body, 3:6].astype(np.float64)

                local_anchor = np.array([LINER_SEGMENT_LOCAL_X[seg_idx], 0.0, z_offset], dtype=np.float64)
                nominal_p = pad_p + _quat_rotate_vec(pad_q, local_anchor)
                dp = seg_p - nominal_p
                sep = float(np.linalg.norm(dp))

                if track_peel and sep > peel_cfg.peel_start_sep_m:
                    denom = max(1e-6, peel_cfg.peel_release_sep_m - peel_cfg.peel_start_sep_m)
                    prog = min(1.0, (sep - peel_cfg.peel_start_sep_m) / denom)
                    if prog >= 1.0:
                        tracker.seg_detached[seg_idx] = True
                        tracker.seg_progress[seg_idx] = 1.0
                        if pad_held_by_left and tab_held_by_right:
                            tracker.bimanual_peeled = True
                        continue
                    # Elastic-reversible sub-threshold peel progress (does not permanently erase bond on bump)
                    tracker.seg_progress[seg_idx] = prog
                else:
                    tracker.seg_progress[seg_idx] = 0.0

                bond_strength = max(0.15, 1.0 - 0.85 * tracker.seg_progress[seg_idx])
                raw_force = -bond_strength * (
                    peel_cfg.adhesion_stiffness_n_per_m * dp
                    + peel_cfg.adhesion_damping_ns_per_m * (seg_v - pad_v)
                )
                f_mag = float(np.linalg.norm(raw_force))
                if f_mag > peel_cfg.max_segment_adhesion_force_n:
                    raw_force *= peel_cfg.max_segment_adhesion_force_n / f_mag

                q_err = _quat_mul(seg_q, _quat_conj(pad_q))
                if q_err[3] < 0.0:
                    q_err = -q_err
                torque = -bond_strength * (
                    peel_cfg.adhesion_rot_stiffness * (2.0 * q_err[:3])
                    + peel_cfg.adhesion_rot_damping * (seg_w - pad_w)
                )

                body_f[seg_body, :3] += raw_force.astype(np.float32)
                body_f[seg_body, 3:6] += torque.astype(np.float32)
                body_f[handle.pad_top_body_idx, :3] -= raw_force.astype(np.float32)
                body_f[handle.pad_top_body_idx, 3:6] -= torque.astype(np.float32)

        return body_f

    def _step_physics_substep(self, track_peel: bool) -> None:
        assert self._solver is not None and self._state_0 is not None and self._state_1 is not None
        assert self._control is not None and self._contacts is not None
        self._state_0.clear_forces()
        body_f = self._compute_peel_wrenches(track_peel=track_peel)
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

    def _update_safety_telemetry(self) -> None:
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

        die_row = self._sensor_rows[self._handles.die_shape_label]
        vrm_w_row = self._sensor_rows[self._handles.vrm_west_shape_label]
        vrm_e_row = self._sensor_rows[self._handles.vrm_east_shape_label]
        vram_row = self._sensor_rows[self._handles.target_vram_shape_label]

        die_f = float(np.linalg.norm(forces[die_row]))
        vrm_f = float(max(np.linalg.norm(forces[vrm_w_row]), np.linalg.norm(forces[vrm_e_row])))
        vram_f = float(np.linalg.norm(forces[vram_row]))

        # Only record seating force & compression when a fresh replacement pad is actually over target_site
        tx, ty = self._episode.target_site.world_xy
        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()
        seating_f = 0.0
        comp_mm = 0.0
        for h in self._handles.fresh_pads:
            px, py = float(bq[h.pad_body_idx, 0]), float(bq[h.pad_body_idx, 1])
            if math.hypot(px - tx, py - ty) < 0.030:
                seating_f = vram_f
                q_comp = float(jq[int(q_starts[h.pad_comp_joint_idx])])
                comp_mm = max(comp_mm, max(0.0, -q_comp * 1000.0))

        self._safety = SafetyTelemetry(
            peak_die_contact_force_n=max(self._safety.peak_die_contact_force_n, die_f),
            peak_vrm_contact_force_n=max(self._safety.peak_vrm_contact_force_n, vrm_f),
            peak_seating_force_n=max(self._safety.peak_seating_force_n, seating_f),
            peak_pad_compression_mm=max(self._safety.peak_pad_compression_mm, comp_mm),
        )

    def step(self, command: DualArmCommand) -> SceneSnapshot:
        """Advance Newton simulation by one control step under ``command``."""
        if self._state_0 is None or self._episode is None:
            raise RuntimeError("Environment must be reset(seed) before calling step()")

        self._last_cmd = command
        self._apply_command_targets(command)

        for _ in range(self._cfg.sim.substeps):
            self._step_physics_substep(track_peel=True)
            self._update_safety_telemetry()

        self._step_index += 1
        self._sim_time_s += self._cfg.sim.control_dt
        self._update_grasp_and_stage_audit(command)
        return self.snapshot()

    def _finger_pair_force(self, net_f: np.ndarray, finger_bodies: tuple[int, int], target_bodies: tuple[int, ...]) -> tuple[float, float]:
        """Return (left_finger_force_n, right_finger_force_n) on ``target_bodies``."""
        r0 = self._grasp_sense_row[finger_bodies[0]]
        r1 = self._grasp_sense_row[finger_bodies[1]]
        f0 = 0.0
        f1 = 0.0
        for b in target_bodies:
            col = self._grasp_cp_col[b]
            f0 += float(np.linalg.norm(net_f[r0, col]))
            f1 += float(np.linalg.norm(net_f[r1, col]))
        return f0, f1

    def _update_grasp_and_stage_audit(self, command: DualArmCommand) -> None:
        """Evaluate bilateral finger contact forces, detect unintended drops, and audit every stage."""
        assert (
            self._grasp_sensor is not None
            and self._state_0 is not None
            and self._contacts is not None
            and self._handles is not None
            and self._episode is not None
            and self._model is not None
        )
        self._grasp_sensor.update(self._state_0, self._contacts, observables=self._observables)
        assert self._grasp_sensor.force_matrix is not None
        net_f = self._grasp_sensor.force_matrix.numpy()
        bq = self._state_0.body_q.numpy()
        bqd = self._state_0.body_qd.numpy()
        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()

        lh = self._handles.robots.left
        rh = self._handles.robots.right
        left_tcp = bq[lh.tcp_body_idx, :3].astype(np.float64)
        right_tcp = bq[rh.tcp_body_idx, :3].astype(np.float64)

        # Build object table for left arm (damaged pad + 3 fresh pads) and right arm (3 liner pull-tabs)
        left_objects: list[tuple[str, tuple[int, ...], np.ndarray, np.ndarray]] = [
            (
                "damaged_pad",
                (self._handles.damaged_pad_body_idx,),
                bq[self._handles.damaged_pad_body_idx, :3].astype(np.float64),
                bqd[self._handles.damaged_pad_body_idx, :3].astype(np.float64),
            )
        ]
        right_objects: list[tuple[str, tuple[int, ...], np.ndarray, np.ndarray]] = []
        for h in self._handles.fresh_pads:
            pad_pos = 0.5 * (bq[h.pad_body_idx, :3] + bq[h.pad_top_body_idx, :3]).astype(np.float64)
            pad_vel = bqd[h.pad_body_idx, :3].astype(np.float64)
            left_objects.append((h.pad_id, (h.pad_body_idx, h.pad_top_body_idx), pad_pos, pad_vel))
            tab_b = h.liner_seg_body_indices[-1]
            right_objects.append(
                (
                    f"{h.pad_id}_liner",
                    (tab_b,),
                    bq[tab_b, :3].astype(np.float64),
                    bqd[tab_b, :3].astype(np.float64),
                )
            )

        # Evaluate contact-verified holding for left arm
        left_holding: str | None = None
        left_force = 0.0
        left_closed_cmd = command.left_gripper_width < 0.018
        for obj_id, bodies, obj_pos, _ in left_objects:
            f0, f1 = self._finger_pair_force(net_f, self._left_finger_bodies, bodies)
            dist = float(np.linalg.norm(left_tcp - obj_pos))
            bilateral = (f0 > 0.02 and f1 > 0.02)
            strong_contact = (f0 + f1 > 0.08) and dist < 0.032 and left_closed_cmd
            if bilateral or strong_contact:
                if f0 + f1 > left_force:
                    left_holding = obj_id
                    left_force = f0 + f1

        # Evaluate contact-verified holding for right arm
        right_holding: str | None = None
        right_force = 0.0
        right_closed_cmd = command.right_gripper_width < 0.018
        for obj_id, bodies, obj_pos, _ in right_objects:
            f0, f1 = self._finger_pair_force(net_f, self._right_finger_bodies, bodies)
            dist = float(np.linalg.norm(right_tcp - obj_pos))
            bilateral = (f0 > 0.01 and f1 > 0.01)
            strong_contact = (f0 + f1 > 0.04) and dist < 0.042 and right_closed_cmd
            if bilateral or strong_contact:
                if f0 + f1 > right_force:
                    right_holding = obj_id
                    right_force = f0 + f1

        self._grasp_state = GraspState(
            left_holding=left_holding,
            left_finger_force_n=left_force,
            right_holding=right_holding,
            right_finger_force_n=right_force,
        )

        # Unintended drop detection for both arms
        drops = list(self._stage_audit.unintended_drops)
        left_obj_map = {oid: (pos, vel) for oid, _, pos, vel in left_objects}
        right_obj_map = {oid: (pos, vel) for oid, _, pos, vel in right_objects}

        # Left arm tracking (arms immediately after >=2 confirmed closed-jaw contact steps; no height blind spot)
        left_intentionally_opening = (
            not left_closed_cmd or command.left_gripper_width > self._prev_left_grip_cmd + 1e-4
        )
        if left_holding is not None:
            if self._left_tracked_obj != left_holding:
                self._left_tracked_obj = left_holding
                self._left_hold_steps = 1
            else:
                self._left_hold_steps += 1
            self._left_loss_streak = 0
        elif self._left_tracked_obj is not None:
            if left_intentionally_opening:
                self._left_tracked_obj = None
                self._left_hold_steps = 0
                self._left_loss_streak = 0
            else:
                pos_l, vel_l = left_obj_map[self._left_tracked_obj]
                dist_l = float(np.linalg.norm(left_tcp - pos_l))
                if dist_l > 0.032 or float(vel_l[2]) < -0.15:
                    self._left_loss_streak += 1
                    if self._left_hold_steps >= 2 and self._left_loss_streak >= 2:
                        drops.append(
                            DropEvent(
                                step_index=self._step_index,
                                arm="left",
                                object_id=self._left_tracked_obj,
                                drop_pos=(float(pos_l[0]), float(pos_l[1]), float(pos_l[2])),
                                reason="lost_finger_contact_while_closed",
                            )
                        )
                        self._left_tracked_obj = None
                        self._left_hold_steps = 0
                        self._left_loss_streak = 0
                else:
                    self._left_loss_streak = 0

        # Right arm tracking (arms immediately after >=2 confirmed closed-jaw contact steps; no height blind spot)
        right_intentionally_opening = (
            not right_closed_cmd or command.right_gripper_width > self._prev_right_grip_cmd + 1e-4
        )
        if right_holding is not None:
            if self._right_tracked_obj != right_holding:
                self._right_tracked_obj = right_holding
                self._right_hold_steps = 1
            else:
                self._right_hold_steps += 1
            self._right_loss_streak = 0
        elif self._right_tracked_obj is not None:
            if right_intentionally_opening:
                self._right_tracked_obj = None
                self._right_hold_steps = 0
                self._right_loss_streak = 0
            else:
                pos_r, vel_r = right_obj_map[self._right_tracked_obj]
                dist_r = float(np.linalg.norm(right_tcp - pos_r))
                if dist_r > 0.044 or float(vel_r[2]) < -0.15:
                    self._right_loss_streak += 1
                    if self._right_hold_steps >= 2 and self._right_loss_streak >= 2:
                        drops.append(
                            DropEvent(
                                step_index=self._step_index,
                                arm="right",
                                object_id=self._right_tracked_obj,
                                drop_pos=(float(pos_r[0]), float(pos_r[1]), float(pos_r[2])),
                                reason="lost_finger_contact_while_closed",
                            )
                        )
                        self._right_tracked_obj = None
                        self._right_hold_steps = 0
                        self._right_loss_streak = 0
                else:
                    self._right_loss_streak = 0

        self._prev_left_grip_cmd = command.left_gripper_width
        self._prev_right_grip_cmd = command.right_gripper_width

        # Per-stage milestone updates
        req_handle = next(h for h in self._handles.fresh_pads if h.thickness == self._episode.required_thickness)
        req_tracker = self._peel_trackers[req_handle.pad_id]
        dmg_pos = bq[self._handles.damaged_pad_body_idx, :3]
        req_lin_seg1 = bq[req_handle.liner_seg_body_indices[1], :3]
        req_lin_tab = bq[req_handle.liner_seg_body_indices[-1], :3]
        req_curl = float(
            sum(abs(math.degrees(float(jq[int(q_starts[j])]))) for j in req_handle.liner_hinge_joint_indices)
        )

        dmg_grasped = self._stage_audit.damaged_pad_grasped or (
            left_holding == "damaged_pad" and float(dmg_pos[2]) > 0.068
        )
        fresh_grasped = self._stage_audit.fresh_pad_grasped or (
            left_holding is not None and left_holding != "damaged_pad" and float(left_obj_map[left_holding][0][2]) > 0.068
        )
        # Contact-verified bimanual peel: both hands simultaneously in finger contact during active peel
        if (
            left_holding == req_handle.pad_id
            and right_holding == f"{req_handle.pad_id}_liner"
            and (req_tracker.peel_progress > 0.0 or req_tracker.detached)
        ):
            self._bimanual_contact_peel_seen = True

        liner_grasped = self._stage_audit.liner_grasped_by_right or (right_holding is not None)
        bimanual_ok = self._stage_audit.bimanual_peel_verified or (
            req_tracker.detached and self._bimanual_contact_peel_seen
        )
        dmg_in_bin = self._is_in_scrap_bin(dmg_pos)
        # Require the ENTIRE 4-segment flexible liner (FilmSeg_0..2 + PullTab) to rest inside the bin cavity
        liner_in_bin = req_tracker.detached and all(
            self._is_in_scrap_bin(bq[b, :3]) for b in req_handle.liner_seg_body_indices
        )

        self._stage_audit = StageAudit(
            damaged_pad_grasped=dmg_grasped,
            damaged_pad_disposed_in_bin=dmg_in_bin,
            fresh_pad_grasped=fresh_grasped,
            liner_grasped_by_right=liner_grasped,
            bimanual_peel_verified=bimanual_ok,
            liner_disposed_in_bin=liner_in_bin,
            peak_liner_curl_deg=max(self._stage_audit.peak_liner_curl_deg, req_curl),
            unintended_drops=tuple(drops),
        )

    def _is_in_scrap_bin(self, pos_xyz: np.ndarray) -> bool:
        assert self._episode is not None
        bx, by = self._episode.scrap_bin_xy
        sx, sy = self._episode.scrap_bin_size_xy
        # Interior cavity bounds (outer size minus 6 mm wall thickness)
        inner_hx = max(0.01, 0.5 * sx - 0.006)
        inner_hy = max(0.01, 0.5 * sy - 0.006)
        return (
            abs(float(pos_xyz[0]) - bx) <= inner_hx
            and abs(float(pos_xyz[1]) - by) <= inner_hy
            and 0.012 <= float(pos_xyz[2]) <= 0.044
        )

    def snapshot(self) -> SceneSnapshot:
        """Build a read-only canonical snapshot from live Newton state buffers."""
        if self._state_0 is None or self._episode is None or self._handles is None or self._model is None:
            raise RuntimeError("Environment must be reset(seed) before snapshot()")

        bq = self._state_0.body_q.numpy()
        jq = self._state_0.joint_q.numpy()
        q_starts = self._model.joint_q_start.numpy()
        lh = self._handles.robots.left
        rh = self._handles.robots.right

        dmg_tf = bq[self._handles.damaged_pad_body_idx]
        dmg_yaw, dmg_tilt = _quat_to_yaw_and_tilt(dmg_tf[3:7])
        dmg_pose = BodyPose(
            pos=(float(dmg_tf[0]), float(dmg_tf[1]), float(dmg_tf[2])),
            yaw_rad=dmg_yaw,
            tilt_rad=dmg_tilt,
        )

        fresh_obs: list[PadObservation] = []
        for h in self._handles.fresh_pads:
            bot_tf = bq[h.pad_body_idx]
            top_tf = bq[h.pad_top_body_idx]
            # Midpoint of bottom and top compliant layers = physical pad center
            pad_pos = 0.5 * (bot_tf[:3] + top_tf[:3])
            pad_yaw, pad_tilt = _quat_to_yaw_and_tilt(bot_tf[3:7])

            # Center film segment (seg 1) represents liner position
            lin_tf = bq[h.liner_seg_body_indices[1]]
            lin_yaw, lin_tilt = _quat_to_yaw_and_tilt(lin_tf[3:7])
            tracker = self._peel_trackers[h.pad_id]

            q_comp = float(jq[int(q_starts[h.pad_comp_joint_idx])])
            comp_mm = max(0.0, -q_comp * 1000.0)
            curl_deg = float(
                sum(abs(math.degrees(float(jq[int(q_starts[j])]))) for j in h.liner_hinge_joint_indices)
            )

            if tracker.detached:
                liner_state = (
                    LinerFilmState.DISCARDED if self._is_in_scrap_bin(lin_tf[:3]) else LinerFilmState.DETACHED
                )
            elif tracker.peel_progress > 0.0:
                liner_state = LinerFilmState.PEELING
            else:
                liner_state = LinerFilmState.ATTACHED

            fresh_obs.append(
                PadObservation(
                    pad_id=h.pad_id,
                    thickness=h.thickness,
                    pose=BodyPose(
                        pos=(float(pad_pos[0]), float(pad_pos[1]), float(pad_pos[2])),
                        yaw_rad=pad_yaw,
                        tilt_rad=pad_tilt,
                    ),
                    liner_pose=BodyPose(
                        pos=(float(lin_tf[0]), float(lin_tf[1]), float(lin_tf[2])),
                        yaw_rad=lin_yaw,
                        tilt_rad=lin_tilt,
                    ),
                    liner_state=liner_state,
                    peel_progress=tracker.peel_progress,
                    compression_mm=comp_mm,
                    liner_curl_deg=curl_deg,
                    bimanual_peeled=tracker.bimanual_peeled,
                )
            )

        left_tcp = bq[lh.tcp_body_idx, :3]
        right_tcp = bq[rh.tcp_body_idx, :3]

        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            left_arm_q=tuple(float(v) for v in jq[lh.q_start : lh.q_start + 7]),
            left_gripper_width=float(0.5 * (jq[lh.q_start + 7] + jq[lh.q_start + 8])),
            right_arm_q=tuple(float(v) for v in jq[rh.q_start : rh.q_start + 7]),
            right_gripper_width=float(0.5 * (jq[rh.q_start + 7] + jq[rh.q_start + 8])),
            left_tcp_pos=(float(left_tcp[0]), float(left_tcp[1]), float(left_tcp[2])),
            right_tcp_pos=(float(right_tcp[0]), float(right_tcp[1]), float(right_tcp[2])),
            damaged_pad_pose=dmg_pose,
            fresh_pads=tuple(fresh_obs),
            safety=self._safety,
            grasp=self._grasp_state,
            stage_audit=self._stage_audit,
        )

    def evaluate_rubric(self) -> RubricReport:
        """Evaluate the pure deterministic rubric against live physics state."""
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric, self._safety)
