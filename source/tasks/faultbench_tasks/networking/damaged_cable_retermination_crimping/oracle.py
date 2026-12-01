"""Scripted dual-arm FR3 oracle and physics failure modes for Task #17."""

from __future__ import annotations

import math
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand
from faultbench_tasks.networking.common import DualArmTrajectoryBuilder, FR3Kinematics
from faultbench_tasks.networking.damaged_cable_retermination_crimping.domain import SceneSnapshot
from faultbench_tasks.networking.damaged_cable_retermination_crimping.env import (
    DamagedCableReterminationCrimpingEnv,
)
from faultbench_tasks.networking.damaged_cable_retermination_crimping.scene import (
    DAMAGED_END_HALF_EXTENTS,
    JACKET_HALF_EXTENTS,
    PLUG_HALF_EXTENTS,
    TRUNK_HALF_EXTENTS,
)


class FailureMode(str, Enum):
    NONE = "oracle"
    WRONG_PINOUT = "wrong_pinout"
    UNDER_CRIMPED = "under_crimped"
    UNSTRIPPED_JACKET = "unstripped_jacket"


class DualFR3CableCrimpOracle:
    """Deterministic IK-backed dual-arm FR3 oracle & fault-injection policy."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self._mode = failure_mode
        self._kin = kinematics if kinematics is not None else FR3Kinematics()
        self.name = failure_mode.value
        self._commands: list[tuple[str, DualArmCommand]] = []
        self._cursor: int = 0
        self._phase: str = "INIT"

    @property
    def is_done(self) -> bool:
        return self._cursor >= len(self._commands)

    @property
    def phase_name(self) -> str:
        return self._phase

    def reset(self, env: NewtonTaskEnv) -> None:
        assert isinstance(env, DamagedCableReterminationCrimpingEnv)
        ep = env.episode
        tb = DualArmTrajectoryBuilder(self._kin, env.cfg.robot)

        cx, cy = ep.clamp_xy
        cut_x, cut_y = ep.cutter_xy
        sx, sy = ep.scrap_bin_xy
        cnx, cny = ep.crimper_nest_xy
        clx, cly = ep.crimper_lever_xy

        trunk_x = cx - 0.056
        trunk_grip_x = trunk_x - 0.024  # hold rear of 72mm trunk (~75mm clear of right hand!)
        jacket_x = cx - 0.005
        base_z = ep.clamp_surface_z
        tcp_off = 0.0065

        trunk_z = base_z + TRUNK_HALF_EXTENTS[2] + tcp_off
        jacket_z = base_z + JACKET_HALF_EXTENTS[2] + tcp_off
        dmg_z = base_z + DAMAGED_END_HALF_EXTENTS[2] + tcp_off

        open_g = 0.036
        trunk_grip = 0.0055
        jacket_grip = 0.0055
        dmg_grip = 0.0062
        plug_grip = 0.0062
        r_pitch = 0.25  # tilt right wrist slightly toward +X for collision-free bimanual clearance

        # Stage 1: Left holds rear of cable trunk; Right grasps damaged end, presses onto cutter anvil to sever, and discards
        tb.move_both(
            "CUT_DAMAGED_END",
            left_pos=(trunk_grip_x, cy, trunk_z + 0.075),
            left_yaw=0.0,
            left_grip=open_g,
            right_pos=(cut_x, cut_y, dmg_z + 0.075),
            right_yaw=math.pi,
            right_pitch=r_pitch,
            right_grip=open_g,
            steps=22,
        )
        tb.move_both(
            "CUT_DAMAGED_END",
            left_pos=(trunk_grip_x, cy, trunk_z),
            left_yaw=0.0,
            left_grip=open_g,
            right_pos=(cut_x, cut_y, dmg_z),
            right_yaw=math.pi,
            right_pitch=r_pitch,
            right_grip=open_g,
            steps=16,
        )
        tb.move_both(
            "CUT_DAMAGED_END",
            left_grip=trunk_grip,
            right_grip=dmg_grip,
            steps=12,
        )
        # Press grasped damaged end gently against cutter anvil to trigger shear cut
        tb.move_both(
            "CUT_DAMAGED_END",
            right_pos=(cut_x, cut_y, dmg_z - 0.003),
            right_yaw=math.pi,
            right_pitch=r_pitch,
            steps=10,
        )
        tb.hold("CUT_DAMAGED_END", steps=6)
        # Lift severed damaged end and drop in scrap bin (on right arm's +X side)
        tb.move_both(
            "CUT_DAMAGED_END",
            right_pos=(cut_x, cut_y, dmg_z + 0.085),
            right_yaw=math.pi,
            right_pitch=r_pitch,
            steps=14,
        )
        tb.move_both(
            "CUT_DAMAGED_END",
            right_pos=(sx, sy, 0.115),
            right_yaw=math.pi,
            steps=20,
        )
        tb.move_both(
            "CUT_DAMAGED_END",
            right_pos=(sx, sy, 0.048),
            right_yaw=math.pi,
            steps=14,
        )
        tb.move_both("CUT_DAMAGED_END", right_grip=open_g, steps=10)
        tb.move_both(
            "CUT_DAMAGED_END",
            right_pos=(sx, sy, 0.115),
            right_yaw=math.pi,
            steps=12,
        )

        # Stage 2: Bimanual jacket strip (Left holds cable trunk, Right pulls jacket sleeve +X and discards)
        if self._mode != FailureMode.UNSTRIPPED_JACKET:
            tb.move_both(
                "STRIP_JACKET",
                right_pos=(jacket_x, cy, jacket_z + 0.070),
                right_yaw=math.pi,
                right_pitch=r_pitch,
                right_grip=open_g,
                steps=18,
            )
            tb.move_both(
                "STRIP_JACKET",
                right_pos=(jacket_x, cy, jacket_z),
                right_yaw=math.pi,
                right_pitch=r_pitch,
                right_grip=open_g,
                steps=14,
            )
            tb.move_both("STRIP_JACKET", right_grip=jacket_grip, steps=10)
            tb.move_both(
                "STRIP_JACKET",
                right_pos=(jacket_x + 0.065, cy, jacket_z + 0.025),
                right_yaw=math.pi,
                right_pitch=r_pitch,
                steps=18,
            )
            tb.move_both(
                "STRIP_JACKET",
                right_pos=(sx, sy + 0.015, 0.115),
                right_yaw=math.pi,
                steps=18,
            )
            tb.move_both(
                "STRIP_JACKET",
                right_pos=(sx, sy + 0.015, 0.048),
                right_yaw=math.pi,
                steps=14,
            )
            tb.move_both("STRIP_JACKET", right_grip=open_g, steps=10)
            tb.move_both(
                "STRIP_JACKET",
                right_pos=(sx, sy + 0.015, 0.115),
                right_yaw=math.pi,
                steps=12,
            )

        # Stage 3: Right picks matching (or wrong) modular plug from tray and seats onto stripped cable tip
        slot = ep.wrong_plug_slot() if self._mode == FailureMode.WRONG_PINOUT else ep.matching_plug_slot()
        px, py = slot.world_xy
        pz = slot.surface_z + PLUG_HALF_EXTENTS[2] + tcp_off
        seat_x = trunk_x + TRUNK_HALF_EXTENTS[0] + PLUG_HALF_EXTENTS[0] + 0.003
        seat_z = base_z + PLUG_HALF_EXTENTS[2] + tcp_off

        tb.move_both(
            "SEAT_PLUG",
            right_pos=(px, py, pz + 0.075),
            right_yaw=math.pi,
            right_grip=open_g,
            steps=22,
        )
        tb.move_both(
            "SEAT_PLUG",
            right_pos=(px, py, pz),
            right_yaw=math.pi,
            right_grip=open_g,
            steps=14,
        )
        tb.move_both("SEAT_PLUG", right_grip=plug_grip, steps=10)
        tb.move_both(
            "SEAT_PLUG",
            right_pos=(px, py, pz + 0.085),
            right_yaw=math.pi,
            steps=14,
        )
        tb.move_both(
            "SEAT_PLUG",
            right_pos=(seat_x, cy, seat_z + 0.075),
            right_yaw=math.pi,
            right_pitch=r_pitch,
            steps=22,
        )
        tb.move_both(
            "SEAT_PLUG",
            right_pos=(seat_x, cy, seat_z + 0.001),
            right_yaw=math.pi,
            right_pitch=r_pitch,
            steps=16,
        )
        tb.move_both("SEAT_PLUG", right_grip=open_g, steps=12)
        tb.move_both(
            "SEAT_PLUG",
            right_pos=(seat_x, cy, seat_z + 0.085),
            right_yaw=math.pi,
            right_pitch=r_pitch,
            steps=14,
        )

        # Stage 4: Left moves mated cable+plug into crimper nest; Right presses articulated crimper die head
        nest_trunk_grip_x = cnx - (TRUNK_HALF_EXTENTS[0] + PLUG_HALF_EXTENTS[0] + 0.003) - 0.024
        tb.move_both(
            "CRIMP_CONNECTOR",
            left_pos=(trunk_grip_x, cy, trunk_z + 0.085),
            left_yaw=0.0,
            right_pos=(clx, cly, 0.125),
            right_yaw=math.pi,
            right_grip=0.004,
            steps=18,
        )
        tb.move_both(
            "CRIMP_CONNECTOR",
            left_pos=(nest_trunk_grip_x, cny, trunk_z + 0.085),
            left_yaw=0.0,
            right_pos=(clx, cly, 0.085),
            right_yaw=math.pi,
            right_grip=0.004,
            steps=22,
        )
        tb.move_both(
            "CRIMP_CONNECTOR",
            left_pos=(nest_trunk_grip_x, cny, trunk_z),
            left_yaw=0.0,
            steps=16,
        )

        if self._mode != FailureMode.UNDER_CRIMPED:
            # Press articulated crimper head down onto DieAnvil (~7 mm travel + controlled crimp force)
            tb.move_both(
                "CRIMP_CONNECTOR",
                right_pos=(clx, cly, 0.060),
                right_yaw=math.pi,
                right_grip=0.004,
                steps=20,
            )
            tb.hold("CRIMP_CONNECTOR", steps=14)
            tb.move_both(
                "CRIMP_CONNECTOR",
                right_pos=(clx, cly, 0.115),
                right_yaw=math.pi,
                right_grip=open_g,
                steps=16,
            )
        else:
            # Failure mode: hover without pressing the crimper die
            tb.hold("CRIMP_CONNECTOR", steps=12)

        tb.move_both("COMPLETE", left_grip=open_g, steps=10)
        tb.move_both(
            "COMPLETE",
            left_pos=(nest_trunk_grip_x, cny, trunk_z + 0.105),
            left_yaw=0.0,
            steps=16,
        )
        tb.move_ready("COMPLETE", steps=22)
        tb.hold("COMPLETE", steps=8)

        self._commands = tb.build_commands()
        self._cursor = 0
        self._phase = "CUT_DAMAGED_END"

    def act(self, snapshot: SceneSnapshot) -> DualArmCommand:
        if self._cursor >= len(self._commands):
            self._phase = "COMPLETE"
            return self._commands[-1][1]
        phase, cmd = self._commands[self._cursor]
        self._phase = phase
        self._cursor += 1
        return cmd


def make_policy(name: str, kinematics: FR3Kinematics | None = None) -> DualFR3CableCrimpOracle:
    mode = FailureMode(name)
    return DualFR3CableCrimpOracle(failure_mode=mode, kinematics=kinematics)
