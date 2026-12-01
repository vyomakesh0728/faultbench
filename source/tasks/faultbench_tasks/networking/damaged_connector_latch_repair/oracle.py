"""Scripted single-arm FR3 oracle and physics failure modes for Task #16."""

from __future__ import annotations

from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench_tasks.networking.common import FR3Kinematics, SingleArmTrajectoryBuilder
from faultbench_tasks.networking.damaged_connector_latch_repair.domain import SceneSnapshot
from faultbench_tasks.networking.damaged_connector_latch_repair.env import (
    DamagedConnectorLatchRepairEnv,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.scene import (
    CONNECTOR_HALF_EXTENTS,
    LATCH_HALF_EXTENTS,
)


class FailureMode(str, Enum):
    NONE = "oracle"
    SKIP_LATCH_REPAIR = "skip_latch_repair"
    WRONG_LATCH = "wrong_latch"
    UNMATED_CONNECTOR = "unmated_connector"
    PORT_COLLISION = "port_collision"


class SingleFR3LatchRepairOracle:
    """Deterministic IK-backed single-arm FR3 oracle & fault-injection policy."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self._mode = failure_mode
        self._kin = kinematics if kinematics is not None else FR3Kinematics()
        self.name = failure_mode.value
        self._commands: list[tuple[str, RobotCommand]] = []
        self._cursor: int = 0
        self._phase: str = "INIT"

    @property
    def is_done(self) -> bool:
        return self._cursor >= len(self._commands)

    @property
    def phase_name(self) -> str:
        return self._phase

    def reset(self, env: NewtonTaskEnv) -> None:
        assert isinstance(env, DamagedConnectorLatchRepairEnv)
        ep = env.episode
        tb = SingleArmTrajectoryBuilder(self._kin, env.cfg.arm_mount)

        cx, cy = ep.cradle_xy
        cyaw = ep.cradle_yaw_rad
        sx, sy = ep.scrap_bin_xy
        tpx, tpy = ep.target_port_xy
        kpx, kpy = ep.keepout_port_xy

        conn_hz = CONNECTOR_HALF_EXTENTS[2]
        dmg_hz = LATCH_HALF_EXTENTS[ep.connector_type][2]
        dmg_z = ep.cradle_surface_z + 2.0 * conn_hz + dmg_hz
        conn_z = ep.cradle_surface_z + conn_hz

        open_g = 0.036
        # FR3 finger tips extend 9.25 mm below fr3_hand_tcp
        tcp_z_latch = 0.0065
        tcp_z_conn = 0.0060
        latch_grip = 0.0045
        conn_grip = 0.0082
        pull_grip = 0.0104

        # Stage 1: Pick damaged latch from top of connector and discard to scrap bin
        tb.move_pose("REMOVE_DAMAGED_LATCH", (cx, cy, dmg_z + 0.070), yaw_rad=cyaw, steps=22, grip=open_g)
        tb.move_pose("REMOVE_DAMAGED_LATCH", (cx, cy, dmg_z + tcp_z_latch), yaw_rad=cyaw, steps=16, grip=open_g)
        tb.set_gripper("REMOVE_DAMAGED_LATCH", latch_grip, steps=12)
        tb.move_pose("REMOVE_DAMAGED_LATCH", (cx, cy, dmg_z + 0.085), yaw_rad=cyaw, steps=16)
        tb.move_pose("REMOVE_DAMAGED_LATCH", (sx, sy, 0.115), yaw_rad=0.0, steps=24)
        tb.move_pose("REMOVE_DAMAGED_LATCH", (sx, sy, 0.045), yaw_rad=0.0, steps=14)
        tb.set_gripper("REMOVE_DAMAGED_LATCH", open_g, steps=10)
        tb.move_pose("REMOVE_DAMAGED_LATCH", (sx, sy, 0.115), yaw_rad=0.0, steps=14)

        # Stage 2: Pick replacement latch (or wrong latch / skip) and snap onto connector
        if self._mode != FailureMode.SKIP_LATCH_REPAIR:
            slot = ep.wrong_spare_slot() if self._mode == FailureMode.WRONG_LATCH else ep.matching_spare_slot()
            lx, ly = slot.world_xy
            l_hz = LATCH_HALF_EXTENTS[slot.connector_type][2]
            lz = slot.surface_z + l_hz
            seat_z = ep.cradle_surface_z + 2.0 * conn_hz + l_hz

            tb.move_pose("INSTALL_REPLACEMENT_LATCH", (lx, ly, lz + 0.075), yaw_rad=0.0, steps=22, grip=open_g)
            tb.move_pose("INSTALL_REPLACEMENT_LATCH", (lx, ly, lz + tcp_z_latch), yaw_rad=0.0, steps=16, grip=open_g)
            tb.set_gripper("INSTALL_REPLACEMENT_LATCH", latch_grip, steps=12)
            tb.move_pose("INSTALL_REPLACEMENT_LATCH", (lx, ly, lz + 0.090), yaw_rad=0.0, steps=16)
            tb.move_pose("INSTALL_REPLACEMENT_LATCH", (cx, cy, seat_z + 0.075), yaw_rad=cyaw, steps=24)
            tb.move_pose("INSTALL_REPLACEMENT_LATCH", (cx, cy, seat_z + tcp_z_latch + 0.001), yaw_rad=cyaw, steps=16)
            tb.set_gripper("INSTALL_REPLACEMENT_LATCH", open_g, steps=12)
            tb.move_pose("INSTALL_REPLACEMENT_LATCH", (cx, cy, seat_z + 0.075), yaw_rad=cyaw, steps=14)

        # Optional collision fault: drive gripper directly into adjacent keepout port
        if self._mode == FailureMode.PORT_COLLISION:
            tb.move_pose("PORT_COLLISION", (kpx, kpy, 0.095), yaw_rad=0.0, steps=18, grip=0.005)
            tb.move_pose("PORT_COLLISION", (kpx, kpy, 0.032), yaw_rad=0.0, steps=18, grip=0.005)
            tb.hold("PORT_COLLISION", steps=10)
            tb.move_pose("PORT_COLLISION", (kpx, kpy, 0.115), yaw_rad=0.0, steps=16, grip=open_g)

        # Stage 3: Pick repaired connector from cradle and mate into target switch port
        dest_x = tpx - 0.045 if self._mode == FailureMode.UNMATED_CONNECTOR else tpx
        dest_y = tpy
        port_seat_z = ep.port_floor_z + conn_hz

        tb.move_pose("MATE_CONNECTOR", (cx, cy, conn_z + 0.090), yaw_rad=cyaw, steps=20, grip=open_g)
        tb.move_pose("MATE_CONNECTOR", (cx, cy, conn_z + tcp_z_conn), yaw_rad=cyaw, steps=16, grip=open_g)
        tb.set_gripper("MATE_CONNECTOR", conn_grip, steps=12)
        tb.move_pose("MATE_CONNECTOR", (cx, cy, conn_z + 0.090), yaw_rad=cyaw, steps=18)
        tb.move_pose("MATE_CONNECTOR", (dest_x, dest_y, port_seat_z + 0.080), yaw_rad=0.0, steps=24)
        tb.move_pose("MATE_CONNECTOR", (dest_x, dest_y, port_seat_z + tcp_z_conn - 0.001), yaw_rad=0.0, steps=18)
        tb.hold("MATE_CONNECTOR", steps=10)
        tb.set_gripper("MATE_CONNECTOR", open_g, steps=10)

        # Stage 4: Controlled pull-retention test (verifies latch holds connector inside port)
        tb.move_pose("PULL_RETENTION_TEST", (dest_x, dest_y, port_seat_z + tcp_z_conn), yaw_rad=0.0, steps=10, grip=open_g)
        tb.set_gripper("PULL_RETENTION_TEST", pull_grip, steps=12, tool_action=1.0)
        tb.move_pose(
            "PULL_RETENTION_TEST",
            (dest_x, dest_y, port_seat_z + tcp_z_conn + 0.032),
            yaw_rad=0.0,
            steps=18,
            grip=pull_grip,
            tool_action=1.0,
        )
        tb.set_gripper("PULL_RETENTION_TEST", open_g, steps=10, tool_action=1.0)
        tb.move_pose("COMPLETE", (dest_x, dest_y, port_seat_z + 0.115), yaw_rad=0.0, steps=18, grip=open_g)
        tb.move_q("COMPLETE", env.cfg.arm_mount.ready_arm_q, steps=22, grip=open_g)
        tb.hold("COMPLETE", steps=8)

        self._commands = tb.build_commands(arm_id=env.cfg.arm_mount.name)
        self._cursor = 0
        self._phase = "REMOVE_DAMAGED_LATCH"

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        if self._cursor >= len(self._commands):
            self._phase = "COMPLETE"
            return self._commands[-1][1]
        phase, cmd = self._commands[self._cursor]
        self._phase = phase
        self._cursor += 1
        return cmd


def make_policy(name: str, kinematics: FR3Kinematics | None = None) -> SingleFR3LatchRepairOracle:
    """Factory mapping policy name strings to FailureMode instances."""
    mode = FailureMode(name)
    return SingleFR3LatchRepairOracle(failure_mode=mode, kinematics=kinematics)
