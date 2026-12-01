"""Scripted single-arm FR3 oracle and physics failure-mode policies for Task #15."""

from __future__ import annotations

import math
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.liquid_cooling._common import (
    SINGLE_FR3_DEFAULT_MOUNT,
    SingleArmWaypoint,
    SingleArmWaypointRunner,
)
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.domain import (
    CoolingBranch,
    SceneSnapshot,
)


class FailureMode(str, Enum):
    """Supported execution modes for Task #15 validation and regression testing."""

    NONE = "oracle"
    ISOLATE_WRONG_BRANCH = "fail_isolate_wrong_branch"
    SKIP_LOCALIZATION = "fail_skip_localization"
    PARTIAL_VALVE_CLOSE = "fail_partial_valve_close"


_GRIP_OPEN = 0.032


class SingleFR3LeakOraclePolicy:
    """Deterministic single-arm FR3 controller for coolant leak detection & isolation."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        arm_mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT,
        robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self._failure_mode = failure_mode
        self._mount = arm_mount
        self._kin = kinematics if kinematics is not None else FR3Kinematics(robot_cfg)
        self._runner = SingleArmWaypointRunner(arm_mount, self._kin)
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

    def _build_plan(self, snapshot: SceneSnapshot) -> list[SingleArmWaypoint]:
        ep = snapshot.episode
        px, py, pz = snapshot.probe_pose.pos
        probe_grip_z = pz + 0.014
        dock_x, dock_y = ep.probe_dock_xy

        wps: list[SingleArmWaypoint] = []

        # 1. Pick leak-detection probe wand and scan all 3 cooling branches (skipped in SKIP_LOCALIZATION)
        if self._failure_mode != FailureMode.SKIP_LOCALIZATION:
            wps.extend(
                [
                    SingleArmWaypoint("PROBE_APPROACH", (px, py, probe_grip_z + 0.085), 0.0, _GRIP_OPEN, 26),
                    SingleArmWaypoint("PROBE_DESCEND", (px, py, probe_grip_z), 0.0, _GRIP_OPEN, 20),
                    SingleArmWaypoint("PROBE_GRASP", (px, py, probe_grip_z), 0.0, 0.0050, 14),
                    SingleArmWaypoint("PROBE_LIFT", (px, py, probe_grip_z + 0.095), 0.0, 0.0050, 20),
                ]
            )
            # Scan branch A, B, C fittings with probe tip (~40 mm below TCP -> TCP at fitting_z + 0.048)
            for br_geom in ep.branches:
                fx, fy = br_geom.fitting_world_xy
                scan_z = br_geom.fitting_z + 0.048
                wps.extend(
                    [
                        SingleArmWaypoint(f"SCAN_ABOVE_{br_geom.branch.value}", (fx, fy, scan_z + 0.045), 0.0, 0.0050, 20),
                        SingleArmWaypoint(f"SCAN_{br_geom.branch.value}", (fx, fy, scan_z), 0.0, 0.0050, 16),
                    ]
                )
            # Return probe to dock
            wps.extend(
                [
                    SingleArmWaypoint("DOCK_APPROACH", (dock_x, dock_y, probe_grip_z + 0.095), 0.0, 0.0050, 26),
                    SingleArmWaypoint("DOCK_LOWER", (dock_x, dock_y, probe_grip_z + 0.002), 0.0, 0.0050, 20),
                    SingleArmWaypoint("DOCK_RELEASE", (dock_x, dock_y, probe_grip_z + 0.002), 0.0, _GRIP_OPEN, 12),
                    SingleArmWaypoint("DOCK_RETREAT", (dock_x, dock_y, probe_grip_z + 0.095), 0.0, _GRIP_OPEN, 18),
                ]
            )

        # 2. Actuate quarter-turn isolation ball valve on target branch
        target_branch = ep.leaking_branch
        if self._failure_mode == FailureMode.ISOLATE_WRONG_BRANCH:
            target_branch = next(b for b in CoolingBranch if b != ep.leaking_branch)

        br_geom = ep.branch_geom(target_branch)
        vx, vy = br_geom.valve_world_xy
        vz = br_geom.valve_z
        v_yaw0 = ep.manifold_yaw_rad
        turn_delta = 0.40 if self._failure_mode == FailureMode.PARTIAL_VALVE_CLOSE else 0.5 * math.pi
        v_yaw1 = v_yaw0 + turn_delta

        wps.extend(
            [
                SingleArmWaypoint("VALVE_APPROACH", (vx, vy, vz + 0.090), v_yaw0, _GRIP_OPEN, 28),
                SingleArmWaypoint("VALVE_DESCEND", (vx, vy, vz + 0.008), v_yaw0, _GRIP_OPEN, 20),
                SingleArmWaypoint("VALVE_GRASP", (vx, vy, vz + 0.008), v_yaw0, 0.004, 14),
                SingleArmWaypoint("VALVE_TURN", (vx, vy, vz + 0.008), v_yaw1, 0.004, 28),
                SingleArmWaypoint("VALVE_RELEASE", (vx, vy, vz + 0.008), v_yaw1, _GRIP_OPEN, 12),
                SingleArmWaypoint("VALVE_RETREAT", (vx, vy, vz + 0.095), v_yaw1, _GRIP_OPEN, 20),
                SingleArmWaypoint("SETTLE_HOLD", None, 0.0, _GRIP_OPEN, 20),
            ]
        )
        return wps

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        if not self._planned:
            wps = self._build_plan(snapshot)
            self._runner.load(wps, snapshot.arm_q, snapshot.gripper_width)
            self._planned = True
        return self._runner.next_command()


def make_policy(name: str = "oracle", kinematics: FR3Kinematics | None = None) -> SingleFR3LeakOraclePolicy:
    """Factory matching ``verify_task`` policy_factory signature."""
    return SingleFR3LeakOraclePolicy(failure_mode=FailureMode(name), kinematics=kinematics)
