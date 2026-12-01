"""Scripted oracle and physics failure-mode policies for Task #10."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_tasks.mechanical_repair._common import lerp_tuple, make_single_fr3_command
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.domain import (
    SceneSnapshot,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.env import (
    DamagedScrewThreadRestorationEnv,
)


class FailureMode(str, Enum):
    """Scripted physics failure modes for damaged screw thread restoration."""

    NONE = "oracle"
    SKIP_THREAD_CHASING = "skip_thread_chasing"
    MISALIGNED_TAP_CROSS_THREAD = "misaligned_tap_cross_thread"


@dataclass(frozen=True)
class _Waypoint:
    name: str
    q: tuple[float, ...]
    gripper: float
    duration_steps: int
    tool_action: float = 0.0


class ThreadRestorationOraclePolicy:
    """Deterministic IK-planned Single-arm FR3 oracle & failure-mode policy."""

    def __init__(self, failure_mode: FailureMode = FailureMode.NONE) -> None:
        self._failure_mode = failure_mode
        self.name = failure_mode.value
        self._kin = FR3Kinematics()
        self._waypoints: list[_Waypoint] = []
        self._wp_idx: int = 0
        self._wp_step: int = 0
        self._prev_q: tuple[float, ...] = ()
        self._prev_g: float = 0.035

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
        env: DamagedScrewThreadRestorationEnv,
        pos: tuple[float, float, float],
        yaw: float,
        pitch: float,
        seed_q: tuple[float, ...],
    ) -> tuple[float, ...]:
        res = self._kin.solve_world_ik(
            pos,
            quat_from_z_down_yaw(yaw, pitch_rad=pitch),
            mount=env.cfg.mount,
            seed_q=seed_q,
            iterations=40,
        )
        return res.arm_q

    def reset(self, env: NewtonTaskEnv) -> None:
        assert isinstance(env, DamagedScrewThreadRestorationEnv)
        ep = env.episode
        q_ready = env.cfg.mount.ready_arm_q
        self._prev_q = q_ready
        self._prev_g = env.cfg.mount.ready_gripper_width

        hx, hy = ep.tap_holder_xy
        bx, by = ep.target_boss.world_xy
        fx, fy = ep.fastener_tray_xy

        wps: list[_Waypoint] = []
        cur_q = q_ready

        def add_move(
            name: str,
            pos: tuple[float, float, float],
            yaw: float,
            grip: float,
            steps: int,
            act: float = 0.0,
            pitch: float = 0.0,
        ) -> None:
            nonlocal cur_q
            cur_q = self._ik(env, pos, yaw, pitch, cur_q)
            wps.append(_Waypoint(name, cur_q, grip, steps, act))

        if self._failure_mode != FailureMode.SKIP_THREAD_CHASING:
            # 1. Pick M4 tap tool from holder
            add_move("APPROACH_TAP", (hx, hy, 0.14), 0.0, 0.035, 24)
            add_move("DESCEND_TAP", (hx, hy, 0.052), 0.0, 0.035, 22)
            add_move("GRASP_TAP", (hx, hy, 0.052), 0.0, 0.008, 16)
            add_move("LIFT_TAP", (hx, hy, 0.15), 0.0, 0.008, 22)

            # 2. Align coaxially over damaged boss & chase threads
            tap_pitch = 0.34 if self._failure_mode == FailureMode.MISALIGNED_TAP_CROSS_THREAD else 0.0
            tap_x_off = 0.022 if self._failure_mode == FailureMode.MISALIGNED_TAP_CROSS_THREAD else 0.0
            add_move("OVER_BOSS", (bx + tap_x_off, by, 0.15), 0.0, 0.008, 26, pitch=tap_pitch)
            add_move("ENGAGE_TAP", (bx + tap_x_off, by, 0.072), 0.0, 0.008, 22, pitch=tap_pitch)
            add_move("CHASE_CW_1", (bx + tap_x_off, by, 0.070), -0.45, 0.008, 20, act=1.0, pitch=tap_pitch)
            add_move("CHASE_CW_2", (bx + tap_x_off, by, 0.068), -0.90, 0.008, 20, act=1.0, pitch=tap_pitch)
            add_move("CHASE_CW_3", (bx + tap_x_off, by, 0.067), -1.35, 0.008, 20, act=1.0, pitch=tap_pitch)
            add_move("BACKOUT_TAP", (bx + tap_x_off, by, 0.15), 0.0, 0.008, 22)

            # 3. Return tap to holder
            add_move("RETURN_TAP_OVER", (hx, hy, 0.15), 0.0, 0.008, 24)
            add_move("RETURN_TAP_DOWN", (hx, hy, 0.054), 0.0, 0.008, 20)
            add_move("RELEASE_TAP", (hx, hy, 0.054), 0.0, 0.035, 14)
            add_move("CLEAR_HOLDER", (hx, hy, 0.15), 0.0, 0.035, 18)

        # 4. Pick replacement M4 fastener / GO-gauge screw & seat flush into boss
        add_move("OVER_FASTENER", (fx, fy, 0.14), 0.0, 0.034, 26)
        add_move("DESCEND_FASTENER", (fx, fy, 0.025), 0.0, 0.034, 22)
        add_move("GRASP_FASTENER", (fx, fy, 0.025), 0.0, 0.005, 16)
        add_move("LIFT_FASTENER", (fx, fy, 0.15), 0.0, 0.005, 22)
        add_move("OVER_RESTORED_BOSS", (bx, by, 0.15), 0.0, 0.005, 26)
        add_move("SEAT_FASTENER", (bx, by, 0.044), 0.0, 0.005, 24)
        add_move("RELEASE_FASTENER", (bx, by, 0.044), 0.0, 0.035, 16)
        add_move("RETRACT_DONE", (bx, by, 0.16), 0.0, 0.035, 18)

        self._waypoints = wps
        self._wp_idx = 0
        self._wp_step = 0

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        if self.is_done:
            return make_single_fr3_command(self._prev_q, self._prev_g)
        wp_cur = self._waypoints[self._wp_idx]
        self._wp_step += 1
        alpha = self._wp_step / max(1, wp_cur.duration_steps)
        q_cmd = lerp_tuple(self._prev_q, wp_cur.q, alpha)
        g_cmd = self._prev_g + (wp_cur.gripper - self._prev_g) * min(1.0, alpha)
        if self._wp_step >= wp_cur.duration_steps:
            self._prev_q = wp_cur.q
            self._prev_g = wp_cur.gripper
            self._wp_idx += 1
            self._wp_step = 0
        return make_single_fr3_command(q_cmd, g_cmd, tool_action=wp_cur.tool_action)


def make_policy(name: str) -> ThreadRestorationOraclePolicy:
    """Factory for nominal oracle and failure-mode policies by name."""
    return ThreadRestorationOraclePolicy(FailureMode(name))
