"""Scripted dual-arm FR3 long-horizon recovery oracle and failure-mode policies for Task #20."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.domain import (
    BAY_SURFACE_Z,
    BREAKER_TRAVEL_M,
    DIAG_BTN_TOP_Z,
    DIMM_SIZE_XYZ,
    FAN_SIZE_XYZ,
    SPARE_TRAY_TOP_Z,
    SceneSnapshot,
)


class FailureMode(str, Enum):
    """Supported execution modes for Task #20 validation and regression testing."""

    NONE = "oracle"
    PARTIAL_RECOVERY = "fail_partial_recovery"
    SKIP_DIAGNOSTICS = "fail_skip_diagnostics"
    CHASSIS_COLLISION = "fail_chassis_collision"


@dataclass(frozen=True)
class _ArmWaypoint:
    name: str
    left_pos: tuple[float, float, float] | None
    left_yaw: float
    left_grip: float
    right_pos: tuple[float, float, float] | None
    right_yaw: float
    right_grip: float
    duration_steps: int


_GRIP_OPEN = 0.032
_GRIP_MODULE = 0.0065  # Firm bilateral grip on 20mm-wide DIMM / Fan / Breaker handle
_GRIP_CLOSED = 0.004   # Closed fingers for pressing POST diagnostic button
_TCP_Z_OFFSET_MODULE = 0.009  # FR3 finger tips extend 9.25 mm below TCP


class ServerRestorationOraclePolicy:
    """Long-horizon bimanual FR3 server fault-recovery and POST verification controller."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self._failure_mode = failure_mode
        self._robot_cfg = robot_cfg
        self._kin = kinematics if kinematics is not None else FR3Kinematics(robot_cfg)
        self.name = failure_mode.value

        self._waypoints: list[_ArmWaypoint] = []
        self._wp_idx = 0
        self._wp_step = 0
        self._start_left_q = np.array(robot_cfg.left_arm.ready_arm_q, dtype=np.float64)
        self._start_right_q = np.array(robot_cfg.right_arm.ready_arm_q, dtype=np.float64)
        self._start_left_g = robot_cfg.left_arm.ready_gripper_width
        self._start_right_g = robot_cfg.right_arm.ready_gripper_width
        self._target_left_q = self._start_left_q.copy()
        self._target_right_q = self._start_right_q.copy()
        self._target_left_g = self._start_left_g
        self._target_right_g = self._start_right_g
        self._done = False
        self._phase_name = "INIT"

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def phase_name(self) -> str:
        return self._phase_name

    def _build_plan(self, snapshot: SceneSnapshot) -> list[_ArmWaypoint]:
        ep = snapshot.episode
        yaw = ep.chassis_yaw_rad
        qx, qy = ep.quarantine_bin_xy
        plan: list[_ArmWaypoint] = []

        if self._failure_mode == FailureMode.CHASSIS_COLLISION:
            cx, cy = ep.cpu_keepout_xy
            plan.extend(
                [
                    _ArmWaypoint("CPU_APPROACH", (cx, cy, 0.105), 0.0, _GRIP_CLOSED, None, math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("CPU_STRIKE", (cx, cy, 0.025), 0.0, _GRIP_CLOSED, None, math.pi, _GRIP_OPEN, 18),
                    _ArmWaypoint("CPU_RETRACT", (cx, cy, 0.115), 0.0, _GRIP_CLOSED, None, math.pi, _GRIP_OPEN, 14),
                ]
            )
            return plan

        # Determine which injected faults to resolve (PARTIAL_RECOVERY intentionally skips the second fault)
        do_dimm = ep.dimm_fault
        do_fan = ep.fan_fault
        do_breaker = ep.breaker_fault
        if self._failure_mode == FailureMode.PARTIAL_RECOVERY:
            # Resolve only one of the two injected faults
            if do_breaker:
                do_breaker = False
            elif do_fan:
                do_fan = False

        # Stage 0: Initial POST check to surface live server fault symptoms before repairs
        if self._failure_mode != FailureMode.SKIP_DIAGNOSTICS:
            px, py = ep.diag_btn_xy
            press_z = DIAG_BTN_TOP_Z + 0.008
            plan.extend(
                [
                    _ArmWaypoint("INIT_POST_APPROACH", None, 0.0, _GRIP_OPEN, (px, py, press_z + 0.080), math.pi, _GRIP_CLOSED, 18),
                    _ArmWaypoint("INIT_POST_PRESS", None, 0.0, _GRIP_OPEN, (px, py, press_z), math.pi, _GRIP_CLOSED, 14),
                    _ArmWaypoint("INIT_POST_HOLD", None, 0.0, _GRIP_OPEN, (px, py, press_z), math.pi, _GRIP_CLOSED, 6),
                    _ArmWaypoint("INIT_POST_RETRACT", None, 0.0, _GRIP_OPEN, (px, py, press_z + 0.085), math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("RIGHT_HOME_0", None, 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                ]
            )

        # Stage 1: Left FR3 swaps faulty DIMM with spare DIMM
        if do_dimm:
            dx, dy = ep.dimm_bay_xy
            dimm_bay_z = BAY_SURFACE_Z + 0.5 * DIMM_SIZE_XYZ[2] + _TCP_Z_OFFSET_MODULE
            stx, sty = ep.left_spare_tray_xy
            spare_dimm_z = SPARE_TRAY_TOP_Z + 0.5 * DIMM_SIZE_XYZ[2] + _TCP_Z_OFFSET_MODULE
            plan.extend(
                [
                    _ArmWaypoint("DIMM_REM_APPROACH", (dx, dy, dimm_bay_z + 0.085), yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 18),
                    _ArmWaypoint("DIMM_REM_DESCEND", (dx, dy, dimm_bay_z), yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("DIMM_REM_GRASP", (dx, dy, dimm_bay_z), yaw, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("DIMM_REM_LIFT", (dx, dy, dimm_bay_z + 0.090), yaw, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("DIMM_TO_BIN", (qx - 0.025, qy, 0.125), 0.0, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 22),
                    _ArmWaypoint("DIMM_DROP_BIN", (qx - 0.025, qy, 0.060), 0.0, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("DIMM_RELEASE_BIN", (qx - 0.025, qy, 0.060), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 10),
                    _ArmWaypoint("DIMM_BIN_RETRACT", (qx - 0.025, qy, 0.125), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("SPARE_DIMM_APPROACH", (stx, sty, spare_dimm_z + 0.085), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("SPARE_DIMM_DESCEND", (stx, sty, spare_dimm_z), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("SPARE_DIMM_GRASP", (stx, sty, spare_dimm_z), 0.0, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("SPARE_DIMM_LIFT", (stx, sty, spare_dimm_z + 0.090), 0.0, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("SPARE_DIMM_TO_BAY", (dx, dy, dimm_bay_z + 0.085), yaw, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 22),
                    _ArmWaypoint("SPARE_DIMM_SEAT", (dx, dy, dimm_bay_z - 0.001), yaw, _GRIP_MODULE, None, math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("SPARE_DIMM_RELEASE", (dx, dy, dimm_bay_z + 0.001), yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("SPARE_DIMM_RETRACT", (dx, dy, dimm_bay_z + 0.090), yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("LEFT_HOME_1", None, 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 14),
                ]
            )

        # Stage 2: Right FR3 swaps faulty Fan with spare Fan
        if do_fan:
            fx, fy = ep.fan_bay_xy
            fan_bay_z = BAY_SURFACE_Z + 0.5 * FAN_SIZE_XYZ[2] + _TCP_Z_OFFSET_MODULE
            rtx, rty = ep.right_spare_tray_xy
            spare_fan_z = SPARE_TRAY_TOP_Z + 0.5 * FAN_SIZE_XYZ[2] + _TCP_Z_OFFSET_MODULE
            r_yaw = math.pi + yaw
            plan.extend(
                [
                    _ArmWaypoint("FAN_REM_APPROACH", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z + 0.085), r_yaw, _GRIP_OPEN, 18),
                    _ArmWaypoint("FAN_REM_DESCEND", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z), r_yaw, _GRIP_OPEN, 14),
                    _ArmWaypoint("FAN_REM_GRASP", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z), r_yaw, _GRIP_MODULE, 12),
                    _ArmWaypoint("FAN_REM_LIFT", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z + 0.090), r_yaw, _GRIP_MODULE, 14),
                    _ArmWaypoint("FAN_TO_BIN", None, 0.0, _GRIP_OPEN, (qx + 0.025, qy, 0.125), math.pi, _GRIP_MODULE, 22),
                    _ArmWaypoint("FAN_DROP_BIN", None, 0.0, _GRIP_OPEN, (qx + 0.025, qy, 0.062), math.pi, _GRIP_MODULE, 12),
                    _ArmWaypoint("FAN_RELEASE_BIN", None, 0.0, _GRIP_OPEN, (qx + 0.025, qy, 0.062), math.pi, _GRIP_OPEN, 10),
                    _ArmWaypoint("FAN_BIN_RETRACT", None, 0.0, _GRIP_OPEN, (qx + 0.025, qy, 0.125), math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("SPARE_FAN_APPROACH", None, 0.0, _GRIP_OPEN, (rtx, rty, spare_fan_z + 0.085), math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("SPARE_FAN_DESCEND", None, 0.0, _GRIP_OPEN, (rtx, rty, spare_fan_z), math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("SPARE_FAN_GRASP", None, 0.0, _GRIP_OPEN, (rtx, rty, spare_fan_z), math.pi, _GRIP_MODULE, 12),
                    _ArmWaypoint("SPARE_FAN_LIFT", None, 0.0, _GRIP_OPEN, (rtx, rty, spare_fan_z + 0.090), math.pi, _GRIP_MODULE, 14),
                    _ArmWaypoint("SPARE_FAN_TO_BAY", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z + 0.085), r_yaw, _GRIP_MODULE, 22),
                    _ArmWaypoint("SPARE_FAN_SEAT", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z - 0.001), r_yaw, _GRIP_MODULE, 16),
                    _ArmWaypoint("SPARE_FAN_RELEASE", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z + 0.001), r_yaw, _GRIP_OPEN, 12),
                    _ArmWaypoint("SPARE_FAN_RETRACT", None, 0.0, _GRIP_OPEN, (fx, fy, fan_bay_z + 0.090), r_yaw, _GRIP_OPEN, 14),
                ]
            )

        # Stage 3: Left FR3 slides prismatic power breaker from TRIPPED (q=0) to ENGAGED (q=0.034)
        # Rotate gripper yaw by +90 deg so fingers pinch along chassis X for positive form-closure pushing.
        if do_breaker:
            bx0, by0 = ep.breaker_origin_xy
            bx1 = bx0 + math.cos(yaw) * BREAKER_TRAVEL_M
            by1 = by0 + math.sin(yaw) * BREAKER_TRAVEL_M
            brk_z = 0.0345 + _TCP_Z_OFFSET_MODULE
            brk_yaw = yaw + 0.5 * math.pi
            plan.extend(
                [
                    _ArmWaypoint("BREAKER_APPROACH", (bx0, by0, brk_z + 0.080), brk_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("BREAKER_DESCEND", (bx0, by0, brk_z), brk_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("BREAKER_GRASP", (bx0, by0, brk_z), brk_yaw, 0.0050, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("BREAKER_HOLD", (bx0, by0, brk_z), brk_yaw, 0.0050, None, math.pi, _GRIP_OPEN, 6),
                    _ArmWaypoint("BREAKER_SLIDE", (bx1, by1, brk_z), brk_yaw, 0.0050, None, math.pi, _GRIP_OPEN, 22),
                    _ArmWaypoint("BREAKER_RELEASE", (bx1, by1, brk_z), brk_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 10),
                    _ArmWaypoint("BREAKER_RETRACT", (bx1, by1, brk_z + 0.085), brk_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("LEFT_HOME_2", None, 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                ]
            )

        # Stage 4: Right FR3 presses physical POST diagnostic button
        if self._failure_mode != FailureMode.SKIP_DIAGNOSTICS:
            px, py = ep.diag_btn_xy
            press_z = DIAG_BTN_TOP_Z + 0.008  # Finger tips extend 9.25mm below TCP -> 1.25mm press
            plan.extend(
                [
                    _ArmWaypoint("POST_APPROACH", None, 0.0, _GRIP_OPEN, (px, py, press_z + 0.080), math.pi, _GRIP_CLOSED, 18),
                    _ArmWaypoint("POST_PRESS", None, 0.0, _GRIP_OPEN, (px, py, press_z), math.pi, _GRIP_CLOSED, 14),
                    _ArmWaypoint("POST_HOLD", None, 0.0, _GRIP_OPEN, (px, py, press_z), math.pi, _GRIP_CLOSED, 6),
                    _ArmWaypoint("POST_RETRACT", None, 0.0, _GRIP_OPEN, (px, py, press_z + 0.085), math.pi, _GRIP_OPEN, 14),
                ]
            )

        plan.append(_ArmWaypoint("HOME", None, 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 14))
        return plan

    def _solve_waypoint_targets(self, wp_item: _ArmWaypoint) -> None:
        if wp_item.left_pos is None:
            self._target_left_q = np.array(self._robot_cfg.left_arm.ready_arm_q, dtype=np.float64)
        else:
            res_l = self._kin.solve_world_ik(
                wp_item.left_pos,
                quat_from_z_down_yaw(wp_item.left_yaw),
                self._robot_cfg.left_arm,
                seed_q=tuple(float(v) for v in self._start_left_q),
            )
            self._target_left_q = np.array(res_l.arm_q, dtype=np.float64)

        if wp_item.right_pos is None:
            self._target_right_q = np.array(self._robot_cfg.right_arm.ready_arm_q, dtype=np.float64)
        else:
            res_r = self._kin.solve_world_ik(
                wp_item.right_pos,
                quat_from_z_down_yaw(wp_item.right_yaw),
                self._robot_cfg.right_arm,
                seed_q=tuple(float(v) for v in self._start_right_q),
            )
            self._target_right_q = np.array(res_r.arm_q, dtype=np.float64)

        self._target_left_g = wp_item.left_grip
        self._target_right_g = wp_item.right_grip
        self._phase_name = wp_item.name

    def reset(self, env: NewtonTaskEnv) -> None:
        snap = env.snapshot()
        self._waypoints = self._build_plan(snap)
        self._wp_idx = 0
        self._wp_step = 0
        self._done = False
        self._start_left_q = np.array(snap.left_arm_q, dtype=np.float64)
        self._start_right_q = np.array(snap.right_arm_q, dtype=np.float64)
        self._start_left_g = snap.left_gripper_width
        self._start_right_g = snap.right_gripper_width
        self._solve_waypoint_targets(self._waypoints[0])

    def act(self, snapshot: SceneSnapshot) -> DualArmCommand:
        if self._done:
            return DualArmCommand(
                left_arm_q=tuple(float(v) for v in self._target_left_q),  # type: ignore[arg-type]
                left_gripper_width=self._target_left_g,
                right_arm_q=tuple(float(v) for v in self._target_right_q),  # type: ignore[arg-type]
                right_gripper_width=self._target_right_g,
            )

        wp_item = self._waypoints[self._wp_idx]
        self._wp_step += 1
        u = min(1.0, self._wp_step / float(max(1, wp_item.duration_steps)))
        alpha = u * u * (3.0 - 2.0 * u)

        cmd_left_q = (1.0 - alpha) * self._start_left_q + alpha * self._target_left_q
        cmd_right_q = (1.0 - alpha) * self._start_right_q + alpha * self._target_right_q
        cmd_left_g = (1.0 - alpha) * self._start_left_g + alpha * self._target_left_g
        cmd_right_g = (1.0 - alpha) * self._start_right_g + alpha * self._target_right_g

        if self._wp_step >= wp_item.duration_steps:
            self._wp_idx += 1
            self._wp_step = 0
            if self._wp_idx >= len(self._waypoints):
                self._done = True
                self._phase_name = "DONE"
            else:
                self._start_left_q = self._target_left_q.copy()
                self._start_right_q = self._target_right_q.copy()
                self._start_left_g = self._target_left_g
                self._start_right_g = self._target_right_g
                self._solve_waypoint_targets(self._waypoints[self._wp_idx])

        return DualArmCommand(
            left_arm_q=tuple(float(v) for v in cmd_left_q),  # type: ignore[arg-type]
            left_gripper_width=float(np.clip(cmd_left_g, 0.0, 0.04)),
            right_arm_q=tuple(float(v) for v in cmd_right_q),  # type: ignore[arg-type]
            right_gripper_width=float(np.clip(cmd_right_g, 0.0, 0.04)),
        )


def make_policy(
    policy_name: str,
    robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
    kinematics: FR3Kinematics | None = None,
) -> ServerRestorationOraclePolicy:
    """Factory resolving canonical policy names into Task #20 scripted policies."""
    for mode in FailureMode:
        if mode.value == policy_name:
            return ServerRestorationOraclePolicy(
                failure_mode=mode, robot_cfg=robot_cfg, kinematics=kinematics
            )
    available = ", ".join(m.value for m in FailureMode)
    raise ValueError(f"Unknown policy {policy_name!r}. Available: {available}")
