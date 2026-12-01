"""Scripted single-FR3 oracle and physics failure-mode policies for bent CPU socket pin restoration."""

from __future__ import annotations

import math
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
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.domain import SceneSnapshot


class FailureMode(str, Enum):
    """Supported execution modes for validation and regression testing."""

    NONE = "oracle"
    UNRESTORED_PIN = "fail_unrestored_pin"
    EXCESSIVE_FORCE = "fail_excessive_force"
    NEIGHBOR_COLLISION = "fail_neighbor_collision"


_GRIP_OPEN = 0.032
_GRIP_TOOL = 0.0072


class BentPinOraclePolicy(SingleFR3WaypointPolicy):
    """Deterministic single-FR3 controller for bent CPU socket pin restoration."""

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
        bx, by = ep.bent_pin_base_xy
        syaw = ep.socket_yaw_rad
        c, s = math.cos(syaw), math.sin(syaw)

        # Tool handle center is at z=0.0565; TCP at z=0.062 grips upper handle cleanly.
        # Tip center is 0.037 m below handle center -> at TCP z=0.075, tip spans z=[0.025..0.043] m.
        grasp_z = 0.062
        lift_z = 0.145
        work_z = 0.076

        # Grip tool with yaw=pi/2 so FR3 fingers clamp along X (zero X-Z tilt when pushing in X)
        grip_yaw = math.pi * 0.5
        work_yaw = syaw + math.pi * 0.5

        # Approach cleanly outside the bent pin tip (at ±10 mm) and push back to vertical (0 rad)
        # Closed-loop check in act() terminates STRAIGHTEN_PUSH as soon as pin reaches <= 0.015 rad.
        bend_sign = 1.0 if ep.initial_bend_rad >= 0.0 else -1.0
        start_local_x = bend_sign * 0.016
        push_local_x = bend_sign * 0.0035

        def _world_pt(lx: float, ly: float, z: float) -> tuple[float, float, float]:
            return (bx + c * lx - s * ly, by + s * lx + c * ly, z)

        plan: list[SingleFR3Waypoint] = [
            SingleFR3Waypoint("APPROACH_TOOL", (dx, dy, lift_z), grip_yaw, _GRIP_OPEN, 26),
            SingleFR3Waypoint("DESCEND_TOOL", (dx, dy, grasp_z), grip_yaw, _GRIP_OPEN, 22),
            SingleFR3Waypoint("GRASP_TOOL", (dx, dy, grasp_z), grip_yaw, _GRIP_TOOL, 16),
            SingleFR3Waypoint("LIFT_TOOL", (dx, dy, lift_z), grip_yaw, _GRIP_TOOL, 22),
        ]

        if self._failure_mode == FailureMode.UNRESTORED_PIN:
            # Hover over socket without making contact with the bent pin
            plan.append(SingleFR3Waypoint("HOVER_ONLY", _world_pt(0.0, 0.0, lift_z), work_yaw, _GRIP_TOOL, 25))
        elif self._failure_mode == FailureMode.EXCESSIVE_FORCE:
            # Slam probe straight down through the bent pin into the socket base
            plan.extend(
                [
                    SingleFR3Waypoint("ALIGN_SLAM", _world_pt(bend_sign * 0.005, 0.0, lift_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("SLAM_PIN", _world_pt(bend_sign * 0.005, 0.0, 0.044), work_yaw, _GRIP_TOOL, 20),
                    SingleFR3Waypoint("RETRACT_SLAM", _world_pt(bend_sign * 0.005, 0.0, lift_z), work_yaw, _GRIP_TOOL, 20),
                ]
            )
        elif self._failure_mode == FailureMode.NEIGHBOR_COLLISION:
            # Collide directly into an adjacent intact neighbor pin
            nx, ny = ep.neighbor_pin_xys[0]
            plan.extend(
                [
                    SingleFR3Waypoint("ALIGN_NEIGHBOR", (nx, ny, lift_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("HIT_NEIGHBOR", (nx, ny, 0.056), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("RETRACT_NEIGHBOR", (nx, ny, lift_z), work_yaw, _GRIP_TOOL, 20),
                ]
            )
        else:
            # Controlled microscale straightening sweep, then lift straight UP to avoid dragging pin back
            plan.extend(
                [
                    SingleFR3Waypoint("MOVE_OVER_PIN", _world_pt(start_local_x, 0.0, lift_z), work_yaw, _GRIP_TOOL, 30),
                    SingleFR3Waypoint("DESCEND_SIDE", _world_pt(start_local_x, 0.0, work_z), work_yaw, _GRIP_TOOL, 24),
                    SingleFR3Waypoint("STRAIGHTEN_PUSH", _world_pt(push_local_x, 0.0, work_z), work_yaw, _GRIP_TOOL, 44),
                    SingleFR3Waypoint("HOLD_SETTLE", _world_pt(push_local_x, 0.0, work_z), work_yaw, _GRIP_TOOL, 14),
                    SingleFR3Waypoint("LIFT_CLEAR", _world_pt(push_local_x, 0.0, lift_z), work_yaw, _GRIP_TOOL, 24),
                ]
            )

        # Return tool to dock and release
        plan.extend(
            [
                SingleFR3Waypoint("RETURN_OVER_DOCK", (dx, dy, lift_z), grip_yaw, _GRIP_TOOL, 28),
                SingleFR3Waypoint("PLACE_ON_DOCK", (dx, dy, grasp_z + 0.008), grip_yaw, _GRIP_TOOL, 24),
                SingleFR3Waypoint("RELEASE_TOOL", (dx, dy, grasp_z + 0.008), grip_yaw, _GRIP_OPEN, 16),
                SingleFR3Waypoint("CLEAR_DOCK", (dx, dy, lift_z), grip_yaw, _GRIP_OPEN, 16),
                SingleFR3Waypoint("RETRACT_READY", None, 0.0, _GRIP_OPEN, 26),
            ]
        )
        return plan

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        if (
            self._failure_mode == FailureMode.NONE
            and self._waypoints
            and not self._done
            and self._waypoints[self._wp_idx].name == "STRAIGHTEN_PUSH"
        ):
            bend_sign = 1.0 if snapshot.episode.initial_bend_rad >= 0.0 else -1.0
            if bend_sign * snapshot.bent_pin_angle_rad <= 0.015:
                # Pin reached vertical: freeze push position, update HOLD_SETTLE & LIFT_CLEAR to lift straight up
                cur_q = np.array(snapshot.arm_q, dtype=np.float64)
                cur_g = float(snapshot.gripper_width)
                tcp_x, tcp_y, tcp_z = snapshot.tcp_pos
                work_yaw = snapshot.episode.socket_yaw_rad + math.pi * 0.5
                for j in range(self._wp_idx + 1, min(len(self._waypoints), self._wp_idx + 3)):
                    w = self._waypoints[j]
                    if w.name == "HOLD_SETTLE":
                        self._waypoints[j] = SingleFR3Waypoint(
                            "HOLD_SETTLE", (tcp_x, tcp_y, tcp_z), work_yaw, _GRIP_TOOL, 12
                        )
                    elif w.name == "LIFT_CLEAR":
                        self._waypoints[j] = SingleFR3Waypoint(
                            "LIFT_CLEAR", (tcp_x, tcp_y, 0.145), work_yaw, _GRIP_TOOL, 24
                        )
                self._load_waypoint(self._wp_idx + 1, cur_q, cur_g)
        return super().act(snapshot)


def make_policy(
    name: str,
    kinematics: FR3Kinematics | None = None,
) -> BentPinOraclePolicy:
    """Instantiate an oracle or scripted failure-mode policy by name."""
    mode = FailureMode(name)
    return BentPinOraclePolicy(failure_mode=mode, kinematics=kinematics)
