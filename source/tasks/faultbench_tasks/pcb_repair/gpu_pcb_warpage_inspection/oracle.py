"""Scripted single-FR3 oracle and physics failure-mode policies for GPU PCB warpage inspection."""

from __future__ import annotations

from enum import Enum

import numpy as np

from faultbench.core.types import RobotCommand
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.pcb_repair._common import (
    SINGLE_FR3_MOUNT,
    SingleFR3Waypoint,
    SingleFR3WaypointPolicy,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.domain import (
    SceneSnapshot,
    WarpageDefectLabel,
    classify_deformation_map,
)


class FailureMode(str, Enum):
    """Supported execution modes for validation and regression testing."""

    NONE = "oracle"
    WRONG_DEFECT_LABEL = "fail_wrong_defect_label"
    INCOMPLETE_SCAN = "fail_incomplete_scan"
    PCB_COLLISION = "fail_pcb_collision"


_GRIP_OPEN = 0.032
_GRIP_TOOL = 0.0072
_GRIP_MARKER = 0.0068


class WarpageInspectionOraclePolicy(SingleFR3WaypointPolicy):
    """Two-stage single-FR3 metrology controller: scan 3x3 PCB grid, infer defect label, place marker."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT,
        robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        super().__init__(
            name=failure_mode.value,
            mount=mount,
            robot_cfg=robot_cfg,
            kinematics=kinematics,
        )
        self._failure_mode = failure_mode
        self._stage2_built = False

    def reset(self, env: object) -> None:
        super().reset(env)
        self._stage2_built = False

    def _build_plan(self, snapshot: SceneSnapshot) -> list[SingleFR3Waypoint]:
        """Stage 1: Pick up optical scanner, scan PCB grid, and return scanner to dock."""
        ep = snapshot.episode
        dx, dy = ep.scanner_dock_xy
        pyaw = ep.pcb_yaw_rad

        grasp_z = 0.062
        lift_z = 0.140
        # Scanner tip bottom is ~0.046 m below handle center -> TCP z=0.095 gives ~0.025 m optical standoff
        scan_z = 0.095

        plan: list[SingleFR3Waypoint] = [
            SingleFR3Waypoint("OVER_SCANNER", (dx, dy, lift_z), 0.0, _GRIP_OPEN, 24),
            SingleFR3Waypoint("DESCEND_SCANNER", (dx, dy, grasp_z), 0.0, _GRIP_OPEN, 20),
            SingleFR3Waypoint("GRASP_SCANNER", (dx, dy, grasp_z), 0.0, _GRIP_TOOL, 14),
            SingleFR3Waypoint("LIFT_SCANNER", (dx, dy, lift_z), 0.0, _GRIP_TOOL, 20),
        ]

        if self._failure_mode == FailureMode.PCB_COLLISION:
            # Plunge scanner directly into the center GPU PCB tile
            cx, cy = ep.tiles[4].world_xy
            plan.extend(
                [
                    SingleFR3Waypoint("OVER_CENTER", (cx, cy, lift_z), pyaw, _GRIP_TOOL, 22),
                    SingleFR3Waypoint("CRASH_PCB", (cx, cy, 0.056), pyaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("LIFT_CRASH", (cx, cy, lift_z), pyaw, _GRIP_TOOL, 20),
                ]
            )
        else:
            # Serpentine raster order over the 3x3 tiles
            order = (0, 1, 2, 5, 4, 3, 6, 7, 8)
            if self._failure_mode == FailureMode.INCOMPLETE_SCAN:
                order = (0, 1, 2)
            t0 = ep.tiles[order[0]].world_xy
            plan.append(SingleFR3Waypoint("OVER_TILE_0", (t0[0], t0[1], lift_z), pyaw, _GRIP_TOOL, 22))
            for step_i, tidx in enumerate(order):
                tx, ty = ep.tiles[tidx].world_xy
                dur = 16 if step_i == 0 else 14
                plan.append(SingleFR3Waypoint(f"SCAN_TILE_{tidx}", (tx, ty, scan_z), pyaw, _GRIP_TOOL, dur, tool_action=1.0))
            last_xy = ep.tiles[order[-1]].world_xy
            plan.append(SingleFR3Waypoint("LIFT_SCAN", (last_xy[0], last_xy[1], lift_z), pyaw, _GRIP_TOOL, 18))

        # Return scanner to dock
        plan.extend(
            [
                SingleFR3Waypoint("RETURN_SCANNER", (dx, dy, lift_z), 0.0, _GRIP_TOOL, 24),
                SingleFR3Waypoint("DOCK_SCANNER", (dx, dy, grasp_z + 0.008), 0.0, _GRIP_TOOL, 20),
                SingleFR3Waypoint("RELEASE_SCANNER", (dx, dy, grasp_z + 0.008), 0.0, _GRIP_OPEN, 14),
                SingleFR3Waypoint("CLEAR_SCANNER", (dx, dy, lift_z), 0.0, _GRIP_OPEN, 18),
            ]
        )
        return plan

    def _build_stage2_plan(self, snapshot: SceneSnapshot) -> list[SingleFR3Waypoint]:
        """Stage 2: Classify measured deformation map and place marker token on the defect pad."""
        ep = snapshot.episode
        inferred = classify_deformation_map(snapshot.metrology.measured_dz_mm)
        if self._failure_mode == FailureMode.WRONG_DEFECT_LABEL:
            inferred = next(lbl for lbl in WarpageDefectLabel if lbl != ep.true_label)

        mx, my = ep.marker_start_xy
        px, py = ep.pad_xy_for_label(inferred)
        lift_z = 0.135
        marker_z = 0.022

        return [
            SingleFR3Waypoint("OVER_MARKER", (mx, my, lift_z), 0.0, _GRIP_OPEN, 24),
            SingleFR3Waypoint("DESCEND_MARKER", (mx, my, marker_z), 0.0, _GRIP_OPEN, 18),
            SingleFR3Waypoint("GRASP_MARKER", (mx, my, marker_z), 0.0, _GRIP_MARKER, 14),
            SingleFR3Waypoint("LIFT_MARKER", (mx, my, lift_z), 0.0, _GRIP_MARKER, 18),
            SingleFR3Waypoint("OVER_LABEL_PAD", (px, py, lift_z), 0.0, _GRIP_MARKER, 24),
            SingleFR3Waypoint("PLACE_MARKER", (px, py, marker_z + 0.002), 0.0, _GRIP_MARKER, 18),
            SingleFR3Waypoint("RELEASE_MARKER", (px, py, marker_z + 0.002), 0.0, _GRIP_OPEN, 14),
            SingleFR3Waypoint("RETRACT_READY", None, 0.0, _GRIP_OPEN, 22),
        ]

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        cmd = super().act(snapshot)
        if self._done and not self._stage2_built:
            # Transition seamlessly into Stage 2 using the live measured deformation map!
            self._stage2_built = True
            self._done = False
            stage2 = self._build_stage2_plan(snapshot)
            self._waypoints.extend(stage2)
            cur_q = np.array(snapshot.arm_q, dtype=np.float64)
            cur_g = float(snapshot.gripper_width)
            self._load_waypoint(self._wp_idx + 1, cur_q, cur_g)
        return cmd


def make_policy(
    name: str,
    kinematics: FR3Kinematics | None = None,
) -> WarpageInspectionOraclePolicy:
    """Instantiate an oracle or scripted failure-mode policy by name."""
    mode = FailureMode(name)
    return WarpageInspectionOraclePolicy(failure_mode=mode, kinematics=kinematics)
