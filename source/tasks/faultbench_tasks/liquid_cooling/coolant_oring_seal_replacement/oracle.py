"""Scripted dual-FR3 oracle and physics failure-mode policies for Task #13."""

from __future__ import annotations

import math
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg
from faultbench_tasks.liquid_cooling._common import DualArmWaypoint, DualArmWaypointRunner
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.domain import (
    SceneSnapshot,
    SealSpec,
)


class FailureMode(str, Enum):
    """Supported execution modes for Task #13 validation and regression testing."""

    NONE = "oracle"
    WRONG_SEAL_SIZE = "fail_wrong_seal_size"
    UNSEATED_SEAL = "fail_unseated_seal"
    SKIP_PRESSURE_TEST = "fail_skip_pressure_test"


_GRIP_OPEN = 0.032
_TCP_Z_CLEARANCE_ABOVE_SURFACE = 0.0098  # FR3 fingertips extend 9.25 mm below TCP -> 0.55 mm clear of surface


class DualFR3OringOraclePolicy:
    """Deterministic dual-arm FR3 controller for coolant O-ring seal replacement."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self._failure_mode = failure_mode
        self._robot_cfg = robot_cfg
        self._kin = kinematics if kinematics is not None else FR3Kinematics(robot_cfg)
        self._runner = DualArmWaypointRunner(robot_cfg, self._kin)
        self.name = failure_mode.value
        self._planned = False

    @property
    def is_done(self) -> bool:
        return self._planned and self._runner.is_done

    @property
    def phase_name(self) -> str:
        return self._runner.phase_name if self._planned else "INIT"

    def reset(self, env: NewtonTaskEnv) -> None:
        self._planned = False

    def _choose_seal_spec(self, snapshot: SceneSnapshot) -> SealSpec:
        req = snapshot.episode.required_seal
        if self._failure_mode == FailureMode.WRONG_SEAL_SIZE:
            return next(s for s in SealSpec if s != req)
        return req

    def _build_plan(self, snapshot: SceneSnapshot) -> list[DualArmWaypoint]:
        ep = snapshot.episode
        px, py = ep.target_port.world_xy
        pz = ep.target_port.surface_z
        bx, by = ep.scrap_bin_xy
        vx, vy = ep.valve_world_xy
        vz = ep.valve_z

        dmg_x, dmg_y, _ = snapshot.damaged_seal_pose.pos
        dmg_od = ep.required_seal.outer_diameter_m
        dmg_grip = max(0.004, 0.5 * dmg_od - 0.0048)
        dmg_tcp_z = pz + _TCP_Z_CLEARANCE_ABOVE_SURFACE

        chosen_spec = self._choose_seal_spec(snapshot)
        chosen_obs = snapshot.seal_by_spec(chosen_spec)
        sx, sy, _ = chosen_obs.pose.pos
        fresh_grip = max(0.004, 0.5 * chosen_spec.outer_diameter_m - 0.0048)
        tray_tcp_z = ep.tray_slots[0].surface_z + _TCP_Z_CLEARANCE_ABOVE_SURFACE

        place_x = px + (0.026 if self._failure_mode == FailureMode.UNSEATED_SEAL else 0.0)
        place_y = py
        place_z = pz + _TCP_Z_CLEARANCE_ABOVE_SURFACE + 0.0015

        wps: list[DualArmWaypoint] = [
            # 1. Remove damaged O-ring from coolant port to scrap bin (left arm)
            DualArmWaypoint("APPROACH_DAMAGED", (dmg_x, dmg_y, pz + 0.095), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 30),
            DualArmWaypoint("DESCEND_DAMAGED", (dmg_x, dmg_y, dmg_tcp_z), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 22),
            DualArmWaypoint("GRASP_DAMAGED", (dmg_x, dmg_y, dmg_tcp_z), 0.0, dmg_grip, None, 0.0, _GRIP_OPEN, 16),
            DualArmWaypoint("LIFT_DAMAGED", (dmg_x, dmg_y, pz + 0.110), 0.0, dmg_grip, None, 0.0, _GRIP_OPEN, 22),
            DualArmWaypoint("CARRY_SCRAP", (bx, by, 0.120), 0.0, dmg_grip, None, 0.0, _GRIP_OPEN, 32),
            DualArmWaypoint("DROP_SCRAP", (bx, by, 0.075), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 16),
            # 2. Pick fresh O-ring of required spec from supply tray (left arm)
            DualArmWaypoint("APPROACH_FRESH", (sx, sy, 0.110), 0.0, 0.022, None, 0.0, _GRIP_OPEN, 28),
            DualArmWaypoint("DESCEND_FRESH", (sx, sy, tray_tcp_z), 0.0, 0.022, None, 0.0, _GRIP_OPEN, 22),
            DualArmWaypoint("GRASP_FRESH", (sx, sy, tray_tcp_z), 0.0, fresh_grip, None, 0.0, _GRIP_OPEN, 16),
            DualArmWaypoint("LIFT_FRESH", (sx, sy, 0.125), 0.0, fresh_grip, None, 0.0, _GRIP_OPEN, 22),
            # 3. Place fresh O-ring concentrically onto target coolant port gland
            DualArmWaypoint("CARRY_PORT", (place_x, place_y, pz + 0.105), 0.0, fresh_grip, None, 0.0, _GRIP_OPEN, 34),
            DualArmWaypoint("LOWER_PORT", (place_x, place_y, place_z), 0.0, fresh_grip, None, 0.0, _GRIP_OPEN, 22),
            DualArmWaypoint("RELEASE_PORT", (place_x, place_y, place_z), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 14),
            DualArmWaypoint("RETREAT_LEFT", (place_x - 0.06, place_y - 0.04, pz + 0.125), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 22),
        ]

        # 4. Right arm compliant seating press on the fresh O-ring (skipped in UNSEATED_SEAL)
        if self._failure_mode != FailureMode.UNSEATED_SEAL:
            press_z = pz + chosen_spec.cross_section_m + 0.0082
            wps.extend(
                [
                    DualArmWaypoint("APPROACH_PRESS", None, 0.0, _GRIP_OPEN, (px, py, pz + 0.095), math.pi, 0.002, 30),
                    DualArmWaypoint("SEAT_PRESS_DOWN", None, 0.0, _GRIP_OPEN, (px, py, press_z), math.pi, 0.002, 22),
                    DualArmWaypoint("SEAT_PRESS_HOLD", None, 0.0, _GRIP_OPEN, (px, py, press_z - 0.0018), math.pi, 0.002, 16),
                    DualArmWaypoint("RETRACT_PRESS", None, 0.0, _GRIP_OPEN, (px, py, pz + 0.105), math.pi, _GRIP_OPEN, 22),
                ]
            )

        # 5. Right arm actuates quarter-turn pressure-test valve to PRESSURIZE (skipped in SKIP_PRESSURE_TEST)
        # Using yaw in [pi, 1.5*pi] keeps right FR3 joint 7 centered away from its +-2.9 rad limit.
        if self._failure_mode != FailureMode.SKIP_PRESSURE_TEST:
            v_yaw0 = ep.manifold_yaw_rad + math.pi
            v_yaw1 = ep.manifold_yaw_rad + 1.5 * math.pi
            wps.extend(
                [
                    DualArmWaypoint("APPROACH_VALVE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.090), v_yaw0, _GRIP_OPEN, 26),
                    DualArmWaypoint("DESCEND_VALVE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, _GRIP_OPEN, 20),
                    DualArmWaypoint("GRASP_VALVE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, 0.004, 14),
                    DualArmWaypoint("TURN_VALVE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw1, 0.004, 28),
                    DualArmWaypoint("RELEASE_VALVE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw1, _GRIP_OPEN, 12),
                    DualArmWaypoint("RETREAT_VALVE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.105), v_yaw1, _GRIP_OPEN, 20),
                ]
            )

        wps.append(DualArmWaypoint("SETTLE_HOLD", None, 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 24))
        return wps

    def act(self, snapshot: SceneSnapshot) -> DualArmCommand:
        if not self._planned:
            wps = self._build_plan(snapshot)
            self._runner.load(
                wps,
                snapshot.left_arm_q,
                snapshot.left_gripper_width,
                snapshot.right_arm_q,
                snapshot.right_gripper_width,
            )
            self._planned = True
        return self._runner.next_command()


def make_policy(name: str = "oracle", kinematics: FR3Kinematics | None = None) -> DualFR3OringOraclePolicy:
    """Factory matching ``verify_task`` policy_factory signature."""
    return DualFR3OringOraclePolicy(failure_mode=FailureMode(name), kinematics=kinematics)
