"""Scripted oracle and physics failure-mode policies for Task #9."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_tasks.mechanical_repair._common import lerp_tuple, make_single_fr3_command
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.domain import (
    SceneSnapshot,
    ToolKind,
)
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.env import (
    StrippedScrewExtractionEnv,
)


class FailureMode(str, Enum):
    """Scripted physics failure modes for stripped screw extraction."""

    NONE = "oracle"
    WRONG_TOOL = "wrong_tool"
    EXCESSIVE_FORCE_PCB_DAMAGE = "excessive_force_pcb_damage"


@dataclass(frozen=True)
class _Waypoint:
    name: str
    q: tuple[float, ...]
    gripper: float
    duration_steps: int
    tool_action: float = 0.0


class StrippedScrewOraclePolicy:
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
        env: StrippedScrewExtractionEnv,
        pos: tuple[float, float, float],
        yaw: float,
        seed_q: tuple[float, ...],
    ) -> tuple[float, ...]:
        res = self._kin.solve_world_ik(
            pos,
            quat_from_z_down_yaw(yaw),
            mount=env.cfg.mount,
            seed_q=seed_q,
            iterations=40,
        )
        return res.arm_q

    def reset(self, env: NewtonTaskEnv) -> None:
        assert isinstance(env, StrippedScrewExtractionEnv)
        ep = env.episode
        q_ready = env.cfg.mount.ready_arm_q
        self._prev_q = q_ready
        self._prev_g = env.cfg.mount.ready_gripper_width

        tool_kind = (
            ToolKind.STANDARD_DRIVER
            if self._failure_mode == FailureMode.WRONG_TOOL
            else ToolKind.LEFT_HAND_EXTRACTOR
        )
        slot = ep.tool_slot(tool_kind)
        tx, ty = slot.world_xy
        sx, sy = ep.target_site.world_xy
        bx, by = ep.scrap_tray_xy
        px, py = ep.pcb_xy

        wps: list[_Waypoint] = []
        cur_q = q_ready

        def add_move(name: str, pos: tuple[float, float, float], yaw: float, grip: float, steps: int, act: float = 0.0) -> None:
            nonlocal cur_q
            cur_q = self._ik(env, pos, yaw, cur_q)
            wps.append(_Waypoint(name, cur_q, grip, steps, act))

        if self._failure_mode == FailureMode.EXCESSIVE_FORCE_PCB_DAMAGE:
            # Plunge straight into the sensitive SMD keepout bank on the PCB
            add_move("APPROACH_PCB", (px, py + 0.056, 0.14), 0.0, 0.004, 24)
            add_move("SLAM_PCB", (px, py + 0.056, 0.012), 0.0, 0.004, 20)
            add_move("HOLD_DAMAGE", (px, py + 0.056, 0.010), 0.0, 0.004, 15)
            add_move("RETRACT", (px, py + 0.056, 0.16), 0.0, 0.035, 20)
            self._waypoints = wps
            self._wp_idx = 0
            self._wp_step = 0
            return

        # 1. Pick tool from rack
        add_move("APPROACH_TOOL", (tx, ty, 0.14), 0.0, 0.035, 26)
        add_move("DESCEND_TOOL", (tx, ty, 0.052), 0.0, 0.035, 22)
        add_move("GRASP_TOOL", (tx, ty, 0.052), 0.0, 0.008, 16)
        add_move("LIFT_TOOL", (tx, ty, 0.15), 0.0, 0.008, 22)

        # 2. Align over stripped screw & unthread with controlled CCW rotation
        add_move("OVER_SCREW", (sx, sy, 0.15), 0.0, 0.008, 28)
        add_move("ENGAGE_SCREW", (sx, sy, 0.072), 0.0, 0.008, 22)
        add_move("UNTHREAD_CCW_1", (sx, sy, 0.074), 0.45, 0.008, 22, act=1.0)
        add_move("UNTHREAD_CCW_2", (sx, sy, 0.079), 0.90, 0.008, 22, act=1.0)
        add_move("UNTHREAD_CCW_3", (sx, sy, 0.084), 1.35, 0.008, 20, act=1.0)
        add_move("LIFT_AFTER_EXTRACT", (sx, sy, 0.15), 0.0, 0.008, 20)

        # 3. Return tool to rack
        add_move("RETURN_TOOL_OVER", (tx, ty, 0.15), 0.0, 0.008, 26)
        add_move("RETURN_TOOL_DOWN", (tx, ty, 0.054), 0.0, 0.008, 20)
        add_move("RELEASE_TOOL", (tx, ty, 0.054), 0.0, 0.035, 14)
        add_move("CLEAR_RACK", (tx, ty, 0.15), 0.0, 0.035, 18)

        # 4. Grasp freed screw & deposit into scrap tray
        add_move("OVER_FREED_SCREW", (sx, sy, 0.14), 0.0, 0.032, 24)
        add_move("DESCEND_FREED_SCREW", (sx, sy, 0.048), 0.0, 0.032, 22)
        add_move("GRASP_FREED_SCREW", (sx, sy, 0.048), 0.0, 0.005, 16)
        add_move("LIFT_FREED_SCREW", (sx, sy, 0.15), 0.0, 0.005, 22)
        add_move("OVER_SCRAP_TRAY", (bx, by, 0.15), 0.0, 0.005, 28)
        add_move("LOWER_SCRAP_TRAY", (bx, by, 0.055), 0.0, 0.005, 20)
        add_move("DROP_SCRAP_SCREW", (bx, by, 0.055), 0.0, 0.035, 16)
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


def make_policy(name: str) -> StrippedScrewOraclePolicy:
    """Factory for nominal oracle and failure-mode policies by name."""
    return StrippedScrewOraclePolicy(FailureMode(name))
