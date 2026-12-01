"""Scripted single-FR3 oracle and physics failure-mode policies for PCB contamination & corrosion removal."""

from __future__ import annotations

import math
from enum import Enum

from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.pcb_repair._common import (
    SINGLE_FR3_MOUNT,
    SingleFR3Waypoint,
    SingleFR3WaypointPolicy,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.domain import SceneSnapshot


class FailureMode(str, Enum):
    """Supported execution modes for validation and regression testing."""

    NONE = "oracle"
    INCOMPLETE_WIPE = "fail_incomplete_wipe"
    AIR_WIPE = "fail_air_wipe"
    SMD_DAMAGE = "fail_smd_damage"


_GRIP_OPEN = 0.032
_GRIP_TOOL = 0.0072


class CorrosionRemovalOraclePolicy(SingleFR3WaypointPolicy):
    """Deterministic single-FR3 controller for PCB contamination & corrosion removal."""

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

    def _build_plan(self, snapshot: SceneSnapshot) -> list[SingleFR3Waypoint]:
        ep = snapshot.episode
        dx, dy = ep.tool_dock_xy
        zx, zy = ep.zone_center_xy
        pyaw = ep.pcb_yaw_rad
        c, s = math.cos(pyaw), math.sin(pyaw)

        def _zone_pt(lx: float, ly: float, z: float) -> tuple[float, float, float]:
            return (zx + c * lx - s * ly, zy + s * lx + c * ly, z)

        grasp_z = 0.062
        lift_z = 0.140
        grip_yaw = 0.0
        work_yaw = pyaw
        # At TCP z=0.0665, swab tip bottom touches pcb_top (0.017 m) with gentle wiping force
        wipe_z = 0.088 if self._failure_mode == FailureMode.AIR_WIPE else 0.0665

        plan: list[SingleFR3Waypoint] = [
            SingleFR3Waypoint("OVER_SWAB", (dx, dy, lift_z), grip_yaw, _GRIP_OPEN, 24),
            SingleFR3Waypoint("DESCEND_SWAB", (dx, dy, grasp_z), grip_yaw, _GRIP_OPEN, 20),
            SingleFR3Waypoint("GRASP_SWAB", (dx, dy, grasp_z), grip_yaw, _GRIP_TOOL, 14),
            SingleFR3Waypoint("LIFT_SWAB", (dx, dy, lift_z), grip_yaw, _GRIP_TOOL, 20),
        ]

        if self._failure_mode == FailureMode.SMD_DAMAGE:
            # Ram into the flanking SMD IC keep-out package
            px, py = ep.pcb_xy
            smd_x = px + c * (-0.056)
            smd_y = py + s * (-0.056)
            plan.extend(
                [
                    SingleFR3Waypoint("OVER_SMD", (smd_x, smd_y, lift_z), work_yaw, _GRIP_TOOL, 22),
                    SingleFR3Waypoint("HIT_SMD", (smd_x, smd_y, 0.054), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("LIFT_SMD", (smd_x, smd_y, lift_z), work_yaw, _GRIP_TOOL, 20),
                ]
            )
        elif self._failure_mode == FailureMode.INCOMPLETE_WIPE:
            # Wipe only one edge and stop early
            plan.extend(
                [
                    SingleFR3Waypoint("OVER_ZONE", _zone_pt(-0.018, -0.012, lift_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("TOUCH_ZONE", _zone_pt(-0.018, -0.012, wipe_z), work_yaw, _GRIP_TOOL, 18),
                    SingleFR3Waypoint("SHORT_WIPE", _zone_pt(-0.012, -0.012, wipe_z), work_yaw, _GRIP_TOOL, 18),
                    SingleFR3Waypoint("LIFT_ZONE", _zone_pt(-0.012, -0.012, lift_z), work_yaw, _GRIP_TOOL, 18),
                ]
            )
        else:
            # Full serpentine raster wipe covering all 3x3 contamination cells
            plan.extend(
                [
                    SingleFR3Waypoint("OVER_ZONE", _zone_pt(-0.018, -0.013, lift_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("TOUCH_ZONE", _zone_pt(-0.018, -0.013, wipe_z), work_yaw, _GRIP_TOOL, 18),
                    SingleFR3Waypoint("WIPE_ROW_1", _zone_pt(0.018, -0.013, wipe_z), work_yaw, _GRIP_TOOL, 30),
                    SingleFR3Waypoint("SHIFT_ROW_2", _zone_pt(0.018, 0.000, wipe_z), work_yaw, _GRIP_TOOL, 14),
                    SingleFR3Waypoint("WIPE_ROW_2", _zone_pt(-0.018, 0.000, wipe_z), work_yaw, _GRIP_TOOL, 30),
                    SingleFR3Waypoint("SHIFT_ROW_3", _zone_pt(-0.018, 0.013, wipe_z), work_yaw, _GRIP_TOOL, 14),
                    SingleFR3Waypoint("WIPE_ROW_3", _zone_pt(0.018, 0.013, wipe_z), work_yaw, _GRIP_TOOL, 30),
                    SingleFR3Waypoint("LIFT_ZONE", _zone_pt(0.018, 0.013, lift_z), work_yaw, _GRIP_TOOL, 20),
                ]
            )

        plan.extend(
            [
                SingleFR3Waypoint("RETURN_SWAB", (dx, dy, lift_z), grip_yaw, _GRIP_TOOL, 26),
                SingleFR3Waypoint("DOCK_SWAB", (dx, dy, grasp_z + 0.008), grip_yaw, _GRIP_TOOL, 20),
                SingleFR3Waypoint("RELEASE_SWAB", (dx, dy, grasp_z + 0.008), grip_yaw, _GRIP_OPEN, 14),
                SingleFR3Waypoint("CLEAR_SWAB", (dx, dy, lift_z), grip_yaw, _GRIP_OPEN, 16),
                SingleFR3Waypoint("RETRACT_READY", None, 0.0, _GRIP_OPEN, 22),
            ]
        )
        return plan


def make_policy(
    name: str,
    kinematics: FR3Kinematics | None = None,
) -> CorrosionRemovalOraclePolicy:
    """Instantiate an oracle or scripted failure-mode policy by name."""
    mode = FailureMode(name)
    return CorrosionRemovalOraclePolicy(failure_mode=mode, kinematics=kinematics)
