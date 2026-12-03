"""Newton simulation environment for Task #8: GPU PCB warpage inspection."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorContact

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.seeding import SeededRNG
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
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.cfg import TaskCfg
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.domain import (
    EpisodeSpec,
    MetrologyTelemetry,
    SceneSnapshot,
    classify_deformation_map,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.rubric import evaluate_rubric
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.scene import (
    WarpageSceneHandles,
    build_warpage_inspection_model,
)


class GpuPcbWarpageInspectionEnv(NewtonTaskEnv):
    """Single-arm FR3 GPU PCB warpage inspection environment backed by Newton SolverMuJoCo."""

    task_id = "pcb_repair/gpu_pcb_warpage_inspection"

    def __init__(self, cfg: TaskCfg | None = None) -> None:
        self._cfg = cfg if cfg is not None else TaskCfg()
        self._episode: EpisodeSpec | None = None
        self._model: newton.Model | None = None
        self._handles: WarpageSceneHandles | None = None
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
        self._measured_dz_mm: list[float | None] = []
        self._sensor_noise_mm: list[float] = []
        self._peak_pcb_force_n = 0.0
        self._scanner_grasped = False
        self._marker_grasped = False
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
        return (self._handles.scanner_body_idx, self._handles.marker_body_idx)

    def domain_coverage_tags(self, snapshot: SceneSnapshot) -> dict[str, str]:
        return {
            "defect_label": snapshot.episode.true_label.value,
        }

    def verification_metrics(self, snapshot: SceneSnapshot) -> dict[str, float | int]:
        return {
            "scanned": snapshot.metrology.scanned_count,
            "pcb_f_n": round(snapshot.metrology.peak_pcb_contact_force_n, 3),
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
                lookat=(px, py, 0.036),
                distance=0.30,
                elevation_deg=-25.0,
                azimuth_deg=120.0,
                fovy_deg=38.0,
            ),
            "phase_closeup": CameraSpec(
                name="phase_closeup",
                lookat=(px, py, 0.036),
                distance=0.28,
                elevation_deg=-24.0,
                azimuth_deg=122.0,
                fovy_deg=38.0,
            ),
        }

    def phase_camera_for_snapshot(self, snapshot: SceneSnapshot) -> CameraSpec:
        ep = snapshot.episode
        px, py = ep.pcb_xy
        cx, cy = self._cfg.workcell.class_station_xy
        sx, sy = ep.scanner_dock_xy
        tcp = snapshot.tcp_pos
        if snapshot.metrology.scanned_count >= 9 or snapshot.marker_grasped:
            return CameraSpec(
                name="phase_closeup",
                lookat=(cx, cy, 0.035),
                distance=0.34,
                elevation_deg=-28.0,
                azimuth_deg=114.0,
                fovy_deg=40.0,
            )
        if not snapshot.scanner_grasped and math.hypot(tcp[0] - sx, tcp[1] - sy) < 0.14:
            return CameraSpec(
                name="phase_closeup",
                lookat=(sx, sy, 0.055),
                distance=0.30,
                elevation_deg=-26.0,
                azimuth_deg=60.0,
                fovy_deg=40.0,
            )
        return CameraSpec(
            name="phase_closeup",
            lookat=(px, py, 0.036),
            distance=0.28,
            elevation_deg=-24.0,
            azimuth_deg=122.0,
            fovy_deg=38.0,
        )

    def hud_telemetry(self, snapshot: SceneSnapshot) -> dict[str, str]:
        ep = snapshot.episode
        m = snapshot.metrology
        vals = [v for v in m.measured_dz_mm if v is not None]
        span = (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
        pred = classify_deformation_map(m.measured_dz_mm).value.upper() if m.scanned_count == 9 else "SCANNING"
        if m.scanned_count == 9 and snapshot.marker_grasped and snapshot.tcp_pos[2] > 0.18:
            phase = "VERIFIED COMPLETE"
            rep = evaluate_rubric(snapshot, ep, self._cfg.rubric)
            passed_n = sum(1 for c in rep.criteria if c.passed)
            status = f"{'PASS' if rep.passed else 'FAIL'} {passed_n}/{len(rep.criteria)}"
        elif m.scanned_count == 9:
            phase = "CLASSIFY DEFECT PAD"
            status = ""
        elif snapshot.scanner_grasped:
            phase = "SCAN 3x3 WARPAGE GRID"
            status = ""
        else:
            phase = "PICK LASER SCANNER"
            status = ""
        return {
            "phase": phase,
            "phase_key": phase,
            "context": f"t={snapshot.sim_time_s:5.2f}s | Pads: GRN=FLAT ORG=BOW RED=TWIST PRP=SADDLE",
            "metrics": (
                f"Scanned {m.scanned_count}/9  |  Span {span:.2f} mm (tol 0.80)  |  "
                f"Class {pred}  |  Contact {m.peak_pcb_contact_force_n:.2f} N"
            ),
            "status": status,
        }

    def hud_inset(self, snapshot: SceneSnapshot) -> dict[str, object]:
        """Return live 3x3 laser-profilometer height map for the instrument inset."""
        m = snapshot.metrology
        cells = [
            {"probed": v is not None, "z_mm": 0.0 if v is None else float(v)}
            for v in m.measured_dz_mm
        ]
        vals = [v for v in m.measured_dz_mm if v is not None]
        span = (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
        pred = classify_deformation_map(m.measured_dz_mm).value.upper() if m.scanned_count == 9 else f"{m.scanned_count}/9 PROBED"
        return {
            "kind": "grid_heatmap",
            "title": "LASER PROFILOMETER (dz mm)",
            "rows": 3,
            "cols": 3,
            "tol_mm": 0.80,
            "cells": cells,
            "footer": f"Span {span:.2f}mm | {pred}",
        }

    def reset(self, seed: int) -> SceneSnapshot:
        """Deterministically construct and settle the Newton simulation for ``seed``."""
        self._episode = sample_episode_spec(seed, self._cfg)
        self._model, self._handles = build_warpage_inspection_model(self._episode, self._cfg)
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
            sensing_shapes=list(self._handles.tile_shape_labels),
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
            counterpart_bodies=[self._handles.scanner_body_idx, self._handles.marker_body_idx],
            measure_total=False,
            request_contact_attributes=False,
        )
        self._grasp_sense_row = {int(b): r for r, b in enumerate(self._grasp_sensor.sensing_indices)}
        self._grasp_cp_col = {int(b): c for c, b in enumerate(self._grasp_sensor.counterpart_indices[0])}

        rng = SeededRNG(seed).generator("laser_noise")
        self._measured_dz_mm = [None for _ in self._episode.tiles]
        self._sensor_noise_mm = [float(rng.uniform(-0.025, 0.025)) for _ in self._episode.tiles]
        self._peak_pcb_force_n = 0.0
        self._scanner_grasped = False
        self._marker_grasped = False
        self._tracked_obj = None
        self._unintended_drops = 0
        self._step_index = 0
        self._sim_time_s = 0.0

        ready_cmd = make_single_fr3_ready_command(self._cfg.mount)
        apply_single_fr3_targets(self._control, self._handles.arm, extract_single_arm_command(ready_cmd))
        for _ in range(12):
            self._step_physics_substep(tool_action=0.0, track_scan=False)
        self._peak_pcb_force_n = 0.0
        return self.snapshot()

    def _scanner_tip_world_pos(self, bq: np.ndarray) -> np.ndarray:
        assert self._handles is not None
        row = bq[self._handles.scanner_body_idx]
        p = row[:3].astype(np.float64)
        q = row[3:7].astype(np.float64)
        v = np.array([0.0, 0.0, -0.046], dtype=np.float64)
        qv = q[:3]
        qw = float(q[3])
        t = 2.0 * np.cross(qv, v)
        return p + v + qw * t + np.cross(qv, t)

    def _step_physics_substep(self, tool_action: float, track_scan: bool) -> None:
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

        if not track_scan:
            return

        self._contact_sensor.update(self._state_0, self._contacts, observables=self._observables)
        forces = self._contact_sensor.total_force.numpy()
        tile_f = max(
            float(np.linalg.norm(forces[self._sensor_rows[lbl]]))
            for lbl in self._handles.tile_shape_labels
        )
        self._peak_pcb_force_n = max(self._peak_pcb_force_n, tile_f)

        # Active optical laser-profilometer reading when scanner is held over a tile at standoff
        if tool_action >= 0.5 and self._scanner_grasped:
            bq = self._state_0.body_q.numpy()
            tip = self._scanner_tip_world_pos(bq)
            for tile in self._episode.tiles:
                standoff = tip[2] - tile.surface_z_m
                if (
                    0.010 <= standoff <= 0.055
                    and math.hypot(tip[0] - tile.world_xy[0], tip[1] - tile.world_xy[1]) <= 0.012
                ):
                    self._measured_dz_mm[tile.tile_idx] = (
                        tile.true_dz_m * 1000.0 + self._sensor_noise_mm[tile.tile_idx]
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

        objs = [
            ("scanner", self._handles.scanner_body_idx),
            ("marker", self._handles.marker_body_idx),
        ]
        held: str | None = None
        for name, b_idx in objs:
            col = self._grasp_cp_col[b_idx]
            f0 = float(np.linalg.norm(net_f[r0, col]))
            f1 = float(np.linalg.norm(net_f[r1, col]))
            dist = float(np.linalg.norm(bq[b_idx, :3] - tcp))
            if (f0 > 0.05 and f1 > 0.05) or (grip_cmd < 0.015 and dist < 0.025):
                held = name
                if name == "scanner":
                    self._scanner_grasped = True
                else:
                    self._marker_grasped = True
                break

        if held is not None:
            self._tracked_obj = held
        elif self._tracked_obj is not None:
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
            self._step_physics_substep(tool_action=arm_cmd.tool_action, track_scan=True)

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
        met = MetrologyTelemetry(
            measured_dz_mm=tuple(self._measured_dz_mm),
            peak_pcb_contact_force_n=self._peak_pcb_force_n,
        )
        return SceneSnapshot(
            step_index=self._step_index,
            sim_time_s=self._sim_time_s,
            episode=self._episode,
            arm_q=arm_q,
            gripper_width=grip_w,
            tcp_pos=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            scanner_pose=body_pose_from_state(bq, self._handles.scanner_body_idx),
            marker_pose=body_pose_from_state(bq, self._handles.marker_body_idx),
            scanner_grasped=self._scanner_grasped,
            marker_grasped=self._marker_grasped,
            unintended_drops=self._unintended_drops,
            metrology=met,
        )

    def evaluate_rubric(self) -> RubricReport:
        return evaluate_rubric(self.snapshot(), self.episode, self._cfg.rubric)
