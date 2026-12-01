"""Scripted single-FR3 oracle and physics failure-mode policies for motherboard trace damage repair."""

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
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.domain import SceneSnapshot


class FailureMode(str, Enum):
    """Supported execution modes for validation and regression testing."""

    NONE = "oracle"
    BROKEN_CONTINUITY = "fail_broken_continuity"
    SHORT_CIRCUIT = "fail_short_circuit"
    AIR_TRACE = "fail_air_trace"


_GRIP_OPEN = 0.032
_GRIP_TOOL = 0.0072


class TraceRepairOraclePolicy(SingleFR3WaypointPolicy):
    """Deterministic single-FR3 controller for motherboard trace damage repair."""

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
        pyaw = ep.pcb_yaw_rad

        grasp_z = 0.062
        lift_z = 0.140
        grip_yaw = 0.0
        work_yaw = pyaw
        trace_z = 0.088 if self._failure_mode == FailureMode.AIR_TRACE else 0.0680

        nodes = ep.trace_nodes_xy
        n0 = nodes[0]
        n_mid = nodes[len(nodes) // 2]
        n_end = nodes[-1]

        plan: list[SingleFR3Waypoint] = [
            SingleFR3Waypoint("OVER_PEN", (dx, dy, lift_z), grip_yaw, _GRIP_OPEN, 24),
            SingleFR3Waypoint("DESCEND_PEN", (dx, dy, grasp_z), grip_yaw, _GRIP_OPEN, 20),
            SingleFR3Waypoint("GRASP_PEN", (dx, dy, grasp_z), grip_yaw, _GRIP_TOOL, 14),
            SingleFR3Waypoint("LIFT_PEN", (dx, dy, lift_z), grip_yaw, _GRIP_TOOL, 20),
        ]

        if self._failure_mode == FailureMode.BROKEN_CONTINUITY:
            # Stop halfway across the broken trace
            plan.extend(
                [
                    SingleFR3Waypoint("OVER_START", (n0[0], n0[1], lift_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("TOUCH_START", (n0[0], n0[1], trace_z), work_yaw, _GRIP_TOOL, 18, tool_action=1.0),
                    SingleFR3Waypoint("HALF_TRACE", (n_mid[0], n_mid[1], trace_z), work_yaw, _GRIP_TOOL, 24, tool_action=1.0),
                    SingleFR3Waypoint("LIFT_EARLY", (n_mid[0], n_mid[1], lift_z), work_yaw, _GRIP_TOOL, 18, tool_action=0.0),
                ]
            )
        elif self._failure_mode == FailureMode.SHORT_CIRCUIT:
            # Drift laterally onto the adjacent ground rail while dispensing
            rx, ry = ep.adjacent_rail_world_xy
            plan.extend(
                [
                    SingleFR3Waypoint("OVER_START", (n0[0], n0[1], lift_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("TOUCH_START", (n0[0], n0[1], trace_z), work_yaw, _GRIP_TOOL, 18, tool_action=1.0),
                    SingleFR3Waypoint("DRIFT_TO_RAIL", (rx, ry, trace_z - 0.001), work_yaw, _GRIP_TOOL, 26, tool_action=1.0),
                    SingleFR3Waypoint("TRACE_TO_END", (n_end[0], n_end[1], trace_z), work_yaw, _GRIP_TOOL, 26, tool_action=1.0),
                    SingleFR3Waypoint("LIFT_END", (n_end[0], n_end[1], lift_z), work_yaw, _GRIP_TOOL, 18, tool_action=0.0),
                ]
            )
        else:
            # Precision trace across all 8 damaged copper nodes
            plan.extend(
                [
                    SingleFR3Waypoint("OVER_START", (n0[0], n0[1], lift_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("TOUCH_START", (n0[0], n0[1], trace_z), work_yaw, _GRIP_TOOL, 18, tool_action=1.0),
                    SingleFR3Waypoint("TRACE_SEG_1", (nodes[2][0], nodes[2][1], trace_z), work_yaw, _GRIP_TOOL, 20, tool_action=1.0),
                    SingleFR3Waypoint("TRACE_SEG_2", (nodes[4][0], nodes[4][1], trace_z), work_yaw, _GRIP_TOOL, 20, tool_action=1.0),
                    SingleFR3Waypoint("TRACE_SEG_3", (nodes[6][0], nodes[6][1], trace_z), work_yaw, _GRIP_TOOL, 20, tool_action=1.0),
                    SingleFR3Waypoint("TRACE_END", (n_end[0], n_end[1], trace_z), work_yaw, _GRIP_TOOL, 20, tool_action=1.0),
                    SingleFR3Waypoint("LIFT_END", (n_end[0], n_end[1], lift_z), work_yaw, _GRIP_TOOL, 18, tool_action=0.0),
                ]
            )

        plan.extend(
            [
                SingleFR3Waypoint("RETURN_PEN", (dx, dy, lift_z), grip_yaw, _GRIP_TOOL, 26),
                SingleFR3Waypoint("DOCK_PEN", (dx, dy, grasp_z + 0.008), grip_yaw, _GRIP_TOOL, 20),
                SingleFR3Waypoint("RELEASE_PEN", (dx, dy, grasp_z + 0.008), grip_yaw, _GRIP_OPEN, 14),
                SingleFR3Waypoint("CLEAR_PEN", (dx, dy, lift_z), grip_yaw, _GRIP_OPEN, 16),
                SingleFR3Waypoint("RETRACT_READY", None, 0.0, _GRIP_OPEN, 22),
            ]
        )
        return plan


def make_policy(
    name: str,
    kinematics: FR3Kinematics | None = None,
) -> TraceRepairOraclePolicy:
    """Instantiate an oracle or scripted failure-mode policy by name."""
    mode = FailureMode(name)
    return TraceRepairOraclePolicy(failure_mode=mode, kinematics=kinematics)
