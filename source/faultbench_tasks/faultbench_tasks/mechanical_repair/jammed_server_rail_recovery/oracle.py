"""Scripted oracle and physics failure-mode policies for Task #11 (UR10e 6-DOF)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench.sim.ur10e import (
    UR10eKinematics,
    make_ur10e_command,
    ur10e_quat_from_tool_down_yaw,
)
from faultbench_tasks.mechanical_repair._common import lerp_tuple
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.domain import (
    RailSide,
    SceneSnapshot,
)
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.env import (
    JammedServerRailRecoveryEnv,
)


class FailureMode(str, Enum):
    """Scripted physics failure modes for jammed server rail recovery."""

    NONE = "oracle"
    BRUTE_FORCE_JAMMED_RAIL = "brute_force_jammed_rail"
    INCOMPLETE_TRAVEL = "incomplete_travel"


@dataclass(frozen=True)
class _Waypoint:
    name: str
    q: tuple[float, ...]
    duration_steps: int
    tool_action: float = 0.0


class JammedRailOraclePolicy:
    """Deterministic 6-DOF UR10e IK-planned oracle & failure-mode policy."""

    def __init__(self, failure_mode: FailureMode = FailureMode.NONE) -> None:
        self._failure_mode = failure_mode
        self.name = failure_mode.value
        self._kin = UR10eKinematics()
        self._waypoints: list[_Waypoint] = []
        self._wp_idx: int = 0
        self._wp_step: int = 0
        self._prev_q: tuple[float, ...] = ()

    @property
    def is_done(self) -> bool:
        return self._wp_idx >= len(self._waypoints)

    @property
    def phase_name(self) -> str:
        if self.is_done:
            return "DONE"
        return self._waypoints[self._wp_idx].name

    def _ik(
        self,
        env: JammedServerRailRecoveryEnv,
        pos: tuple[float, float, float],
        seed_q: tuple[float, ...],
    ) -> tuple[float, ...]:
        res = self._kin.solve_world_ik(
            pos,
            ur10e_quat_from_tool_down_yaw(0.0),
            mount=env.cfg.robot.mount,
            seed_q=seed_q,
            iterations=40,
        )
        return res.arm_q

    def reset(self, env: NewtonTaskEnv) -> None:
        assert isinstance(env, JammedServerRailRecoveryEnv)
        ep = env.episode
        q_ready = env.cfg.robot.mount.ready_arm_q
        self._prev_q = q_ready

        rx, ry = ep.rack_xy
        init_y = ry + env.cfg.rail.rail_init_q_m
        jam_y = ry + ep.jam_pos_m
        jx, jy = ep.jam_latch_init_xy
        # Sweep direction outward away from the rail channel
        sweep_dx = -0.095 if ep.rail_side == RailSide.RAIL_LEFT else 0.095
        z_engage = 0.128
        z_hover = 0.240

        wps: list[_Waypoint] = []
        cur_q = q_ready

        def add_move(name: str, pos: tuple[float, float, float], steps: int, act: float = 0.0) -> None:
            nonlocal cur_q
            cur_q = self._ik(env, pos, cur_q)
            wps.append(_Waypoint(name, cur_q, steps, act))

        if self._failure_mode == FailureMode.BRUTE_FORCE_JAMMED_RAIL:
            # Skip latch clearance and attempt to brute-force rail past jam stop
            add_move("OVER_SLED", (rx, init_y, z_hover), 24)
            add_move("ENGAGE_SLED", (rx, init_y, z_engage), 20)
            add_move("BRUTE_FORCE_PUSH", (rx, ry + 0.145, z_engage), 34, act=1.0)
            add_move("RETRACT", (rx, ry + 0.145, z_hover), 20)
            self._waypoints = wps
            self._wp_idx = 0
            self._wp_step = 0
            return

        # 1. Contact diagnosis: engage sled pocket and gently probe forward to the jam stop
        add_move("OVER_SLED_PROBE", (rx, init_y, z_hover), 24)
        add_move("ENGAGE_SLED_PROBE", (rx, init_y, z_engage), 20)
        add_move("PROBE_TO_JAM", (rx, jam_y + 0.020, z_engage), 28, act=0.5)
        add_move("BACKOFF_PROBE", (rx, jam_y - 0.015, z_engage), 16)
        add_move("LIFT_FROM_PROBE", (rx, jam_y - 0.015, z_hover), 18)

        # 2. Clear jammed retention latch / debris wedge along the side rail channel
        add_move("OVER_JAM_LATCH", (jx, jy - 0.045, z_hover), 24)
        add_move("LOWER_BEHIND_LATCH", (jx, jy - 0.045, 0.114), 20)
        add_move("SWEEP_LATCH_CLEAR", (jx, jy + 0.085, 0.114), 26, act=1.0)
        add_move("LIFT_AFTER_CLEAR", (jx, jy + 0.085, z_hover), 18)

        # 3. Re-engage sled handle pocket & execute full constrained travel stroke
        reengage_y = jam_y - 0.015
        add_move("OVER_SLED_RECOVER", (rx, reengage_y, z_hover), 24)
        add_move("ENGAGE_SLED_RECOVER", (rx, reengage_y, z_engage), 20)
        if self._failure_mode == FailureMode.INCOMPLETE_TRAVEL:
            # Only move partway forward, failing full_rail_travel
            add_move("PARTIAL_STROKE", (rx, ry + 0.045, z_engage), 26, act=0.5)
            add_move("RETRACT_INCOMPLETE", (rx, ry + 0.045, z_hover), 20)
        else:
            add_move("STROKE_FULL_EXTEND", (rx, ry + 0.132, z_engage), 38, act=0.5)
            add_move("STROKE_FULL_RETRACT", (rx, ry - 0.118, z_engage), 48, act=0.5)
            add_move("CENTER_SLED", (rx, ry, z_engage), 28, act=0.5)
            add_move("RETRACT_DONE", (rx, ry, z_hover), 20)

        self._waypoints = wps
        self._wp_idx = 0
        self._wp_step = 0

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        if self.is_done:
            return make_ur10e_command(self._prev_q, tool_action=0.0)
        wp_cur = self._waypoints[self._wp_idx]
        self._wp_step += 1
        alpha = self._wp_step / max(1, wp_cur.duration_steps)
        q_cmd = lerp_tuple(self._prev_q, wp_cur.q, alpha)
        if self._wp_step >= wp_cur.duration_steps:
            self._prev_q = wp_cur.q
            self._wp_idx += 1
            self._wp_step = 0
        return make_ur10e_command(q_cmd, tool_action=wp_cur.tool_action)


def make_policy(name: str) -> JammedRailOraclePolicy:
    """Factory for nominal oracle and failure-mode policies by name."""
    return JammedRailOraclePolicy(FailureMode(name))
