"""Scripted dual-FR3 oracle and physics failure-mode policies for Task #14."""

from __future__ import annotations

import math
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg
from faultbench_tasks.liquid_cooling._common import (
    DualArmWaypoint,
    DualArmWaypointRunner,
    local_to_world_xy,
)
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.domain import (
    ChannelLane,
    SceneSnapshot,
)


class FailureMode(str, Enum):
    """Supported execution modes for Task #14 validation and regression testing."""

    NONE = "oracle"
    WRONG_CHANNEL = "fail_wrong_channel"
    EXCESSIVE_FIN_FORCE = "fail_excessive_fin_force"
    COVER_NOT_RESEATED = "fail_cover_not_reseated"


_GRIP_OPEN = 0.032


class DualFR3ColdPlateOraclePolicy:
    """Deterministic dual-arm FR3 controller for GPU cold plate unclogging."""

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

    def _build_plan(self, snapshot: SceneSnapshot) -> list[DualArmWaypoint]:
        ep = snapshot.episode
        cx, cy = ep.cold_plate_xy
        cyaw = ep.cold_plate_yaw_rad
        stx, sty = ep.cover_stage_xy
        tcx, tcy = ep.tool_cradle_xy
        vx, vy = ep.valve_world_xy
        vz = ep.valve_z

        # Cover handle is at cover_z + 0.0105; TCP +Z down -> grasp at handle center + 0.008
        cov_x, cov_y, cov_z = snapshot.cover_pose.pos
        cov_handle_z = cov_z + 0.014
        stage_cov_z = 0.014 + 0.0025 + 0.014 + 0.001

        # Tool handle center is at tool_z + 0.012; scraper bottom tip is at tool_z - 0.026
        # When TCP holds handle at tool_z + 0.014, scraper tip is ~0.040 m below TCP
        tx, ty, tz = snapshot.tool_pose.pos
        tool_grip_z = tz + 0.014

        target_lane = ep.clogged_lane
        if self._failure_mode == FailureMode.WRONG_CHANNEL:
            target_lane = next(l for l in ChannelLane if l != ep.clogged_lane)

        sweep_start_xy = local_to_world_xy((cx, cy), cyaw, target_lane.local_x_m, 0.024)
        sweep_mid_xy = local_to_world_xy((cx, cy), cyaw, target_lane.local_x_m, -0.025)
        sweep_end_xy = local_to_world_xy((cx, cy), cyaw, target_lane.local_x_m, -0.072)

        # Normal sweep height keeps scraper tip ~3 mm above fin bed (z=0.024) while hitting 9.5 mm debris plug
        # Excessive fin force failure plunges 10 mm lower into the copper microchannel fin bed!
        sweep_tcp_z = 0.067 if self._failure_mode != FailureMode.EXCESSIVE_FIN_FORCE else 0.056

        # Using yaw in [pi, 1.5*pi] keeps right FR3 joint 7 centered away from its +-2.9 rad limit.
        v_yaw0 = cyaw + math.pi
        v_yaw1 = cyaw + 1.5 * math.pi

        wps: list[DualArmWaypoint] = [
            # 1. Right arm toggles flow-test valve ON to diagnose clogged lane, then OFF
            DualArmWaypoint("DIAG_APPROACH", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.085), v_yaw0, _GRIP_OPEN, 26),
            DualArmWaypoint("DIAG_DESCEND", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, _GRIP_OPEN, 18),
            DualArmWaypoint("DIAG_GRASP", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, 0.004, 12),
            DualArmWaypoint("DIAG_ON", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw1, 0.004, 24),
            DualArmWaypoint("DIAG_OFF", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, 0.004, 24),
            DualArmWaypoint("DIAG_RELEASE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, _GRIP_OPEN, 10),
            DualArmWaypoint("DIAG_RETREAT", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.095), v_yaw0, _GRIP_OPEN, 18),
            # 2. Left arm removes inspection cover and places it on staging pad
            DualArmWaypoint("COVER_APPROACH", (cov_x, cov_y, cov_handle_z + 0.085), cyaw, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 28),
            DualArmWaypoint("COVER_DESCEND", (cov_x, cov_y, cov_handle_z), cyaw, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 20),
            DualArmWaypoint("COVER_GRASP", (cov_x, cov_y, cov_handle_z), cyaw, 0.0055, None, 0.0, _GRIP_OPEN, 14),
            DualArmWaypoint("COVER_LIFT", (cov_x, cov_y, cov_handle_z + 0.090), cyaw, 0.0055, None, 0.0, _GRIP_OPEN, 20),
            DualArmWaypoint("COVER_MOVE_STAGE", (stx, sty, stage_cov_z + 0.085), 0.0, 0.0055, None, 0.0, _GRIP_OPEN, 30),
            DualArmWaypoint("COVER_PLACE_STAGE", (stx, sty, stage_cov_z), 0.0, 0.0055, None, 0.0, _GRIP_OPEN, 20),
            DualArmWaypoint("COVER_RELEASE_STAGE", (stx, sty, stage_cov_z), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 12),
            DualArmWaypoint("COVER_RETREAT", (stx, sty, stage_cov_z + 0.095), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 20),
            # 3. Right arm picks unclogging scraper tool and sweeps clogged channel
            DualArmWaypoint("TOOL_APPROACH", None, 0.0, _GRIP_OPEN, (tx, ty, tool_grip_z + 0.090), 0.0, _GRIP_OPEN, 28),
            DualArmWaypoint("TOOL_DESCEND", None, 0.0, _GRIP_OPEN, (tx, ty, tool_grip_z), 0.0, _GRIP_OPEN, 20),
            DualArmWaypoint("TOOL_GRASP", None, 0.0, _GRIP_OPEN, (tx, ty, tool_grip_z), 0.0, 0.0050, 14),
            DualArmWaypoint("TOOL_LIFT", None, 0.0, _GRIP_OPEN, (tx, ty, tool_grip_z + 0.100), 0.0, 0.0050, 22),
            DualArmWaypoint("SWEEP_APPROACH", None, 0.0, _GRIP_OPEN, (sweep_start_xy[0], sweep_start_xy[1], sweep_tcp_z + 0.075), cyaw, 0.0050, 28),
            DualArmWaypoint("SWEEP_ENTER", None, 0.0, _GRIP_OPEN, (sweep_start_xy[0], sweep_start_xy[1], sweep_tcp_z), cyaw, 0.0050, 22),
            DualArmWaypoint("SWEEP_MID", None, 0.0, _GRIP_OPEN, (sweep_mid_xy[0], sweep_mid_xy[1], sweep_tcp_z), cyaw, 0.0050, 26),
            DualArmWaypoint("SWEEP_OUT", None, 0.0, _GRIP_OPEN, (sweep_end_xy[0], sweep_end_xy[1], sweep_tcp_z), cyaw, 0.0050, 26),
            DualArmWaypoint("SWEEP_LIFT", None, 0.0, _GRIP_OPEN, (sweep_end_xy[0], sweep_end_xy[1], sweep_tcp_z + 0.095), cyaw, 0.0050, 20),
            # Return tool to cradle
            DualArmWaypoint("TOOL_RETURN_ABOVE", None, 0.0, _GRIP_OPEN, (tcx, tcy, tool_grip_z + 0.095), 0.0, 0.0050, 28),
            DualArmWaypoint("TOOL_RETURN_DOWN", None, 0.0, _GRIP_OPEN, (tcx, tcy, tool_grip_z + 0.002), 0.0, 0.0050, 20),
            DualArmWaypoint("TOOL_RELEASE", None, 0.0, _GRIP_OPEN, (tcx, tcy, tool_grip_z + 0.002), 0.0, _GRIP_OPEN, 12),
            DualArmWaypoint("TOOL_RETREAT", None, 0.0, _GRIP_OPEN, (tcx, tcy, tool_grip_z + 0.100), 0.0, _GRIP_OPEN, 20),
        ]

        # 4. Left arm reseats inspection cover (skipped in COVER_NOT_RESEATED)
        if self._failure_mode != FailureMode.COVER_NOT_RESEATED:
            wps.extend(
                [
                    DualArmWaypoint("RESEAT_APPROACH", (stx, sty, stage_cov_z + 0.085), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 26),
                    DualArmWaypoint("RESEAT_DESCEND", (stx, sty, stage_cov_z - 0.001), 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 18),
                    DualArmWaypoint("RESEAT_GRASP", (stx, sty, stage_cov_z - 0.001), 0.0, 0.0055, None, 0.0, _GRIP_OPEN, 14),
                    DualArmWaypoint("RESEAT_LIFT", (stx, sty, stage_cov_z + 0.095), 0.0, 0.0055, None, 0.0, _GRIP_OPEN, 20),
                    DualArmWaypoint("RESEAT_MOVE_CP", (cx, cy, cov_handle_z + 0.085), cyaw, 0.0055, None, 0.0, _GRIP_OPEN, 30),
                    DualArmWaypoint("RESEAT_PLACE", (cx, cy, cov_handle_z + 0.002), cyaw, 0.0055, None, 0.0, _GRIP_OPEN, 22),
                    DualArmWaypoint("RESEAT_RELEASE", (cx, cy, cov_handle_z + 0.002), cyaw, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 12),
                    DualArmWaypoint("RESEAT_RETREAT", (cx - 0.06, cy - 0.04, cov_handle_z + 0.100), cyaw, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 20),
                ]
            )

        # 5. Right arm toggles flow-test valve ON to verify restored flow
        wps.extend(
            [
                DualArmWaypoint("VERIFY_APPROACH", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.085), v_yaw0, _GRIP_OPEN, 26),
                DualArmWaypoint("VERIFY_DESCEND", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, _GRIP_OPEN, 18),
                DualArmWaypoint("VERIFY_GRASP", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw0, 0.004, 12),
                DualArmWaypoint("VERIFY_ON", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw1, 0.004, 24),
                DualArmWaypoint("VERIFY_RELEASE", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.008), v_yaw1, _GRIP_OPEN, 12),
                DualArmWaypoint("VERIFY_RETREAT", None, 0.0, _GRIP_OPEN, (vx, vy, vz + 0.095), v_yaw1, _GRIP_OPEN, 20),
                DualArmWaypoint("SETTLE_HOLD", None, 0.0, _GRIP_OPEN, None, 0.0, _GRIP_OPEN, 20),
            ]
        )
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


def make_policy(name: str = "oracle", kinematics: FR3Kinematics | None = None) -> DualFR3ColdPlateOraclePolicy:
    """Factory matching ``verify_task`` policy_factory signature."""
    return DualFR3ColdPlateOraclePolicy(failure_mode=FailureMode(name), kinematics=kinematics)
