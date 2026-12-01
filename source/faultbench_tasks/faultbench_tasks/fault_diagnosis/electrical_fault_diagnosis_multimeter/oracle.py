"""Scripted dual-arm FR3 diagnostic oracle and physics failure-mode policies for Task #19.

Drives both FR3 arms purely via ``DualArmCommand`` joint targets computed from
``FR3Kinematics`` analytic IK and live ``SceneSnapshot`` voltage measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.domain import (
    DIAG_PAD_TOP_Z,
    TEST_PAD_TOP_Z,
    SceneSnapshot,
    VoltageRail,
)
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.scene import (
    PROBE_INIT_Z,
    PROBE_TIP_BOTTOM_LOCAL_Z,
)


class FailureMode(str, Enum):
    """Supported execution modes for Task #19 validation and regression testing."""

    NONE = "oracle"
    WRONG_LOCALIZATION = "fail_wrong_localization"
    SHORT_CIRCUIT = "fail_short_circuit"
    NO_GND_REFERENCE = "fail_no_gnd_reference"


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
_GRIP_PROBE = 0.0065  # Firm bilateral grip on 20mm wide probe handle
# TCP sits 0.008m above probe body origin when grasping handle center
_TCP_ABOVE_PROBE_ORIGIN = 0.008
_PROBE_GRASP_Z = PROBE_INIT_Z + _TCP_ABOVE_PROBE_ORIGIN
# Tip bottom is 0.066m below probe origin -> TCP height for gentle tip contact on pad_z:
# pad_z + 0.066 + 0.008 = pad_z + 0.074 (0.6mm gentle contact for realistic ~2-5N SensorContact force)
_TCP_Z_FOR_PAD_CONTACT = -PROBE_TIP_BOTTOM_LOCAL_Z + _TCP_ABOVE_PROBE_ORIGIN - 0.0006


class MultimeterDiagnosisOraclePolicy:
    """Closed-loop bimanual FR3 multimeter diagnosis policy."""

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
        self._confirm_appended = False

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def phase_name(self) -> str:
        return self._phase_name

    def _build_initial_plan(self, snapshot: SceneSnapshot) -> list[_ArmWaypoint]:
        ep = snapshot.episode
        ldx, ldy = ep.left_dock_xy
        rdx, rdy = ep.right_dock_xy
        gx, gy = ep.gnd_pad_xy
        gnd_tcp_z = TEST_PAD_TOP_Z + _TCP_Z_FOR_PAD_CONTACT

        plan: list[_ArmWaypoint] = []

        # Stage 1: Bimanual probe pickup (in NO_GND_REFERENCE, left arm stays idle)
        if self._failure_mode == FailureMode.NO_GND_REFERENCE:
            plan.extend(
                [
                    _ArmWaypoint("PICK_RIGHT_APPROACH", None, 0.0, _GRIP_OPEN, (rdx, rdy, _PROBE_GRASP_Z + 0.085), math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("PICK_RIGHT_DESCEND", None, 0.0, _GRIP_OPEN, (rdx, rdy, _PROBE_GRASP_Z), math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("PICK_RIGHT_GRASP", None, 0.0, _GRIP_OPEN, (rdx, rdy, _PROBE_GRASP_Z), math.pi, _GRIP_PROBE, 12),
                    _ArmWaypoint("PICK_RIGHT_LIFT", None, 0.0, _GRIP_OPEN, (rdx, rdy, _PROBE_GRASP_Z + 0.095), math.pi, _GRIP_PROBE, 14),
                ]
            )
            left_hold_pos: tuple[float, float, float] | None = None
            left_hold_grip = _GRIP_OPEN
        else:
            plan.extend(
                [
                    _ArmWaypoint("PICK_APPROACH", (ldx, ldy, _PROBE_GRASP_Z + 0.085), 0.0, _GRIP_OPEN, (rdx, rdy, _PROBE_GRASP_Z + 0.085), math.pi, _GRIP_OPEN, 18),
                    _ArmWaypoint("PICK_DESCEND", (ldx, ldy, _PROBE_GRASP_Z), 0.0, _GRIP_OPEN, (rdx, rdy, _PROBE_GRASP_Z), math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("PICK_GRASP", (ldx, ldy, _PROBE_GRASP_Z), 0.0, _GRIP_PROBE, (rdx, rdy, _PROBE_GRASP_Z), math.pi, _GRIP_PROBE, 12),
                    _ArmWaypoint("PICK_HOLD", (ldx, ldy, _PROBE_GRASP_Z), 0.0, _GRIP_PROBE, (rdx, rdy, _PROBE_GRASP_Z), math.pi, _GRIP_PROBE, 6),
                    _ArmWaypoint("PICK_LIFT", (ldx, ldy, _PROBE_GRASP_Z + 0.095), 0.0, _GRIP_PROBE, (rdx, rdy, _PROBE_GRASP_Z + 0.095), math.pi, _GRIP_PROBE, 16),
                    # Stage 2: Left arm places black COM probe onto TP_GND
                    _ArmWaypoint("GND_APPROACH", (gx, gy, gnd_tcp_z + 0.080), 0.0, _GRIP_PROBE, (rdx, rdy, _PROBE_GRASP_Z + 0.095), math.pi, _GRIP_PROBE, 20),
                    _ArmWaypoint("GND_CONTACT", (gx, gy, gnd_tcp_z), 0.0, _GRIP_PROBE, (rdx, rdy, _PROBE_GRASP_Z + 0.095), math.pi, _GRIP_PROBE, 14),
                ]
            )
            left_hold_pos = (gx, gy, gnd_tcp_z)
            left_hold_grip = _GRIP_PROBE

        # Optional SHORT_CIRCUIT failure mode: strike the exposed live copper busbar
        if self._failure_mode == FailureMode.SHORT_CIRCUIT:
            c = math.cos(ep.pcb_yaw_rad)
            s = math.sin(ep.pcb_yaw_rad)
            bx = ep.pcb_xy[0] + c * 0.054
            by = ep.pcb_xy[1] + s * 0.054
            bus_z = TEST_PAD_TOP_Z + _TCP_Z_FOR_PAD_CONTACT
            plan.extend(
                [
                    _ArmWaypoint("SHORT_APPROACH", left_hold_pos, 0.0, left_hold_grip, (bx, by, bus_z + 0.070), math.pi, _GRIP_PROBE, 18),
                    _ArmWaypoint("SHORT_STRIKE", left_hold_pos, 0.0, left_hold_grip, (bx, by, bus_z - 0.002), math.pi, _GRIP_PROBE, 16),
                    _ArmWaypoint("SHORT_RETRACT", left_hold_pos, 0.0, left_hold_grip, (bx, by, bus_z + 0.080), math.pi, _GRIP_PROBE, 14),
                ]
            )
            return plan

        # Stage 3: Right arm sequentially probes the 4 voltage rails
        rail_tcp_z = TEST_PAD_TOP_Z + _TCP_Z_FOR_PAD_CONTACT
        for rail in VoltageRail:
            tp = ep.rail_spec(rail)
            rx, ry = tp.world_xy
            plan.extend(
                [
                    _ArmWaypoint(f"PROBE_{rail.value}_ABOVE", left_hold_pos, 0.0, left_hold_grip, (rx, ry, rail_tcp_z + 0.065), math.pi, _GRIP_PROBE, 16),
                    _ArmWaypoint(f"PROBE_{rail.value}_TOUCH", left_hold_pos, 0.0, left_hold_grip, (rx, ry, rail_tcp_z), math.pi, _GRIP_PROBE, 14),
                    _ArmWaypoint(f"PROBE_{rail.value}_HOLD", left_hold_pos, 0.0, left_hold_grip, (rx, ry, rail_tcp_z), math.pi, _GRIP_PROBE, 8),
                    _ArmWaypoint(f"PROBE_{rail.value}_LIFT", left_hold_pos, 0.0, left_hold_grip, (rx, ry, rail_tcp_z + 0.065), math.pi, _GRIP_PROBE, 12),
                ]
            )

        return plan

    def _detect_faulty_rail_from_readings(self, snapshot: SceneSnapshot) -> VoltageRail | None:
        readings = snapshot.electrical.probed_readings_v or {}
        for rail in VoltageRail:
            if rail.value in readings:
                measured = readings[rail.value]
                if abs(measured - rail.nominal_volts) > 0.10 * rail.nominal_volts:
                    return rail
        return None

    def _append_confirm_and_finish(self, snapshot: SceneSnapshot, target_rail: VoltageRail) -> None:
        ep = snapshot.episode
        if self._failure_mode == FailureMode.WRONG_LOCALIZATION:
            target_rail = next(r for r in VoltageRail if r != target_rail)

        dx, dy = ep.diag_pads[target_rail]
        diag_tcp_z = DIAG_PAD_TOP_Z + _TCP_Z_FOR_PAD_CONTACT
        gx, gy = ep.gnd_pad_xy
        gnd_tcp_z = TEST_PAD_TOP_Z + _TCP_Z_FOR_PAD_CONTACT
        left_hold_pos = None if self._failure_mode == FailureMode.NO_GND_REFERENCE else (gx, gy, gnd_tcp_z)
        left_hold_grip = _GRIP_OPEN if self._failure_mode == FailureMode.NO_GND_REFERENCE else _GRIP_PROBE

        self._waypoints.extend(
            [
                _ArmWaypoint("DIAG_APPROACH", left_hold_pos, 0.0, left_hold_grip, (dx, dy, diag_tcp_z + 0.075), math.pi, _GRIP_PROBE, 20),
                _ArmWaypoint("DIAG_PRESS", left_hold_pos, 0.0, left_hold_grip, (dx, dy, diag_tcp_z), math.pi, _GRIP_PROBE, 14),
                _ArmWaypoint("DIAG_HOLD", left_hold_pos, 0.0, left_hold_grip, (dx, dy, diag_tcp_z), math.pi, _GRIP_PROBE, 8),
                _ArmWaypoint("DIAG_RETRACT", (gx, gy, gnd_tcp_z + 0.085) if left_hold_pos else None, 0.0, left_hold_grip, (dx, dy, diag_tcp_z + 0.085), math.pi, _GRIP_PROBE, 16),
            ]
        )
        self._confirm_appended = True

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
        self._waypoints = self._build_initial_plan(snap)
        self._wp_idx = 0
        self._wp_step = 0
        self._done = False
        self._confirm_appended = False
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
            # Closed-loop diagnostic decision right after lifting off any probed rail
            if (
                not self._confirm_appended
                and wp_item.name.endswith("_LIFT")
                and wp_item.name.startswith("PROBE_")
            ):
                detected = self._detect_faulty_rail_from_readings(snapshot)
                if detected is not None:
                    # Truncate remaining unneeded rail probes and move straight to confirmation
                    self._waypoints = self._waypoints[: self._wp_idx + 1]
                    self._append_confirm_and_finish(snapshot, detected)

            self._wp_idx += 1
            self._wp_step = 0
            if self._wp_idx >= len(self._waypoints):
                if not self._confirm_appended and self._failure_mode != FailureMode.SHORT_CIRCUIT:
                    detected = self._detect_faulty_rail_from_readings(snapshot)
                    if detected is not None:
                        self._append_confirm_and_finish(snapshot, detected)
                if self._wp_idx >= len(self._waypoints):
                    self._done = True
                    self._phase_name = "DONE"
                else:
                    self._start_left_q = self._target_left_q.copy()
                    self._start_right_q = self._target_right_q.copy()
                    self._start_left_g = self._target_left_g
                    self._start_right_g = self._target_right_g
                    self._solve_waypoint_targets(self._waypoints[self._wp_idx])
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
) -> MultimeterDiagnosisOraclePolicy:
    """Factory resolving canonical policy names into Task #19 scripted policies."""
    for mode in FailureMode:
        if mode.value == policy_name:
            return MultimeterDiagnosisOraclePolicy(
                failure_mode=mode, robot_cfg=robot_cfg, kinematics=kinematics
            )
    available = ", ".join(m.value for m in FailureMode)
    raise ValueError(f"Unknown policy {policy_name!r}. Available: {available}")
