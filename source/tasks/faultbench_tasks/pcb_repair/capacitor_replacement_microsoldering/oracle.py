"""Scripted single-FR3 oracle and physics failure-mode policies for capacitor replacement & microsoldering."""

from __future__ import annotations

from enum import Enum

from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.pcb_repair._common import (
    SINGLE_FR3_MOUNT,
    SingleFR3Waypoint,
    SingleFR3WaypointPolicy,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.domain import (
    CapacitorRating,
    SceneSnapshot,
)


class FailureMode(str, Enum):
    """Supported execution modes for validation and regression testing."""

    NONE = "oracle"
    WRONG_RATING = "fail_wrong_rating"
    SOLDER_BRIDGE = "fail_solder_bridge"
    MISALIGNED_PLACEMENT = "fail_misaligned_placement"


_GRIP_OPEN = 0.032
_GRIP_CAP = 0.0052
_GRIP_IRON = 0.0072


class CapacitorRepairOraclePolicy(SingleFR3WaypointPolicy):
    """Deterministic single-FR3 controller for capacitor replacement and microsoldering."""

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
        sx, sy = ep.target_site_xy
        pyaw = ep.pcb_yaw_rad
        bx, by = ep.scrap_bin_xy
        ix, iy = ep.iron_dock_xy

        chosen_rating = (
            next(r for r in CapacitorRating if r != ep.required_rating)
            if self._failure_mode == FailureMode.WRONG_RATING
            else ep.required_rating
        )
        slot = next(s for s in ep.tray_slots if s.rating == chosen_rating)
        fx, fy = slot.world_xy

        place_x = sx + (0.012 if self._failure_mode == FailureMode.MISALIGNED_PLACEMENT else 0.0)
        place_y = sy + (0.010 if self._failure_mode == FailureMode.MISALIGNED_PLACEMENT else 0.0)

        lift_z = 0.140
        cap_pcb_z = 0.028
        cap_tray_z = 0.021
        iron_grasp_z = 0.062

        # Soldering tip bottom is ~0.046 m below iron handle center (~0.050 m below TCP when held at z=0.062)
        # Touching anode/cathode pads (top at z=0.017) cleanly: TCP z = 0.068 -> tip at z ~ 0.018..0.020
        solder_touch_z = 0.067
        solder_hover_z = 0.115

        ax, ay = ep.anode_pad_xy
        cx, cy = ep.cathode_pad_xy

        plan: list[SingleFR3Waypoint] = [
            # 1. Remove damaged capacitor to scrap bin
            SingleFR3Waypoint("OVER_DAMAGED", (sx, sy, lift_z), pyaw, _GRIP_OPEN, 22),
            SingleFR3Waypoint("DESCEND_DAMAGED", (sx, sy, cap_pcb_z), pyaw, _GRIP_OPEN, 18),
            SingleFR3Waypoint("GRASP_DAMAGED", (sx, sy, cap_pcb_z), pyaw, _GRIP_CAP, 14),
            SingleFR3Waypoint("LIFT_DAMAGED", (sx, sy, lift_z), pyaw, _GRIP_CAP, 18),
            SingleFR3Waypoint("OVER_SCRAP", (bx, by, lift_z), 0.0, _GRIP_CAP, 24),
            SingleFR3Waypoint("DROP_SCRAP", (bx, by, 0.055), 0.0, _GRIP_CAP, 16),
            SingleFR3Waypoint("RELEASE_SCRAP", (bx, by, 0.055), 0.0, _GRIP_OPEN, 12),
            SingleFR3Waypoint("CLEAR_SCRAP", (bx, by, lift_z), 0.0, _GRIP_OPEN, 16),
            # 2. Pick fresh replacement capacitor and place on target site
            SingleFR3Waypoint("OVER_FRESH", (fx, fy, lift_z), 0.0, _GRIP_OPEN, 24),
            SingleFR3Waypoint("DESCEND_FRESH", (fx, fy, cap_tray_z), 0.0, _GRIP_OPEN, 18),
            SingleFR3Waypoint("GRASP_FRESH", (fx, fy, cap_tray_z), 0.0, _GRIP_CAP, 14),
            SingleFR3Waypoint("LIFT_FRESH", (fx, fy, lift_z), 0.0, _GRIP_CAP, 18),
            SingleFR3Waypoint("OVER_SITE", (place_x, place_y, lift_z), pyaw, _GRIP_CAP, 24),
            SingleFR3Waypoint("PLACE_FRESH", (place_x, place_y, cap_pcb_z + 0.001), pyaw, _GRIP_CAP, 20),
            SingleFR3Waypoint("RELEASE_FRESH", (place_x, place_y, cap_pcb_z + 0.001), pyaw, _GRIP_OPEN, 14),
            SingleFR3Waypoint("CLEAR_SITE", (place_x, place_y, lift_z), pyaw, _GRIP_OPEN, 16),
            # 3. Pick micro-soldering iron from dock
            SingleFR3Waypoint("OVER_IRON", (ix, iy, lift_z), 0.0, _GRIP_OPEN, 24),
            SingleFR3Waypoint("DESCEND_IRON", (ix, iy, iron_grasp_z), 0.0, _GRIP_OPEN, 18),
            SingleFR3Waypoint("GRASP_IRON", (ix, iy, iron_grasp_z), 0.0, _GRIP_IRON, 14),
            SingleFR3Waypoint("LIFT_IRON", (ix, iy, lift_z), 0.0, _GRIP_IRON, 18),
            # 4. Reflow anode terminal
            SingleFR3Waypoint("OVER_ANODE", (ax, ay, solder_hover_z), pyaw, _GRIP_IRON, 22, tool_action=1.0),
            SingleFR3Waypoint("TOUCH_ANODE", (ax, ay, solder_touch_z), pyaw, _GRIP_IRON, 20, tool_action=1.0),
        ]

        if self._failure_mode == FailureMode.SOLDER_BRIDGE:
            # Drag heated tip straight across the inter-pad gap over the capacitor -> solder bridge!
            plan.append(
                SingleFR3Waypoint("DRAG_BRIDGE", (sx, sy, solder_touch_z + 0.007), pyaw, _GRIP_IRON, 22, tool_action=1.0)
            )
            plan.append(
                SingleFR3Waypoint("TOUCH_CATHODE", (cx, cy, solder_touch_z), pyaw, _GRIP_IRON, 20, tool_action=1.0)
            )
        else:
            # Lift cleanly over the capacitor before touching the cathode terminal (no bridge!)
            plan.extend(
                [
                    SingleFR3Waypoint("LIFT_ANODE", (ax, ay, solder_hover_z), pyaw, _GRIP_IRON, 16, tool_action=1.0),
                    SingleFR3Waypoint("OVER_CATHODE", (cx, cy, solder_hover_z), pyaw, _GRIP_IRON, 16, tool_action=1.0),
                    SingleFR3Waypoint("TOUCH_CATHODE", (cx, cy, solder_touch_z), pyaw, _GRIP_IRON, 20, tool_action=1.0),
                ]
            )

        plan.extend(
            [
                SingleFR3Waypoint("LIFT_CATHODE", (cx, cy, lift_z), pyaw, _GRIP_IRON, 18, tool_action=0.0),
                # 5. Return soldering iron to dock
                SingleFR3Waypoint("RETURN_IRON", (ix, iy, lift_z), 0.0, _GRIP_IRON, 24),
                SingleFR3Waypoint("DOCK_IRON", (ix, iy, iron_grasp_z + 0.008), 0.0, _GRIP_IRON, 20),
                SingleFR3Waypoint("RELEASE_IRON", (ix, iy, iron_grasp_z + 0.008), 0.0, _GRIP_OPEN, 14),
                SingleFR3Waypoint("CLEAR_IRON", (ix, iy, lift_z), 0.0, _GRIP_OPEN, 16),
                SingleFR3Waypoint("RETRACT_READY", None, 0.0, _GRIP_OPEN, 22),
            ]
        )
        return plan


def make_policy(
    name: str,
    kinematics: FR3Kinematics | None = None,
) -> CapacitorRepairOraclePolicy:
    """Instantiate an oracle or scripted failure-mode policy by name."""
    mode = FailureMode(name)
    return CapacitorRepairOraclePolicy(failure_mode=mode, kinematics=kinematics)
