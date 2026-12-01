"""Scripted Dual-arm FR3 oracle and physics failure-mode policies for Task #12."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_tasks.mechanical_repair._common import lerp_tuple
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.domain import (
    SceneSnapshot,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.env import (
    ServerFanBearingReplacementEnv,
)


class FailureMode(str, Enum):
    """Scripted physics failure modes for server fan bearing replacement."""

    NONE = "oracle"
    SKIP_WORN_BEARING_EXTRACTION = "skip_worn_bearing_extraction"
    COCKED_PRESS_INSERTION = "cocked_press_insertion"


@dataclass(frozen=True)
class _DualWaypoint:
    name: str
    left_q: tuple[float, ...]
    left_g: float
    right_q: tuple[float, ...]
    right_g: float
    duration_steps: int


class FanBearingOraclePolicy:
    """Deterministic Dual-arm FR3 IK-planned oracle & failure-mode policy."""

    def __init__(self, failure_mode: FailureMode = FailureMode.NONE) -> None:
        self._failure_mode = failure_mode
        self.name = failure_mode.value
        self._kin = FR3Kinematics()
        self._waypoints: list[_DualWaypoint] = []
        self._wp_idx: int = 0
        self._wp_step: int = 0
        self._prev_lq: tuple[float, ...] = ()
        self._prev_lg: float = 0.035
        self._prev_rq: tuple[float, ...] = ()
        self._prev_rg: float = 0.035

    @property
    def is_done(self) -> bool:
        return self._wp_idx >= len(self._waypoints)

    @property
    def phase_name(self) -> str:
        if self.is_done:
            return "DONE"
        return self._waypoints[self._wp_idx].name

    def reset(self, env: NewtonTaskEnv) -> None:
        assert isinstance(env, ServerFanBearingReplacementEnv)
        ep = env.episode
        l_mount = env.cfg.robot.left_arm
        r_mount = env.cfg.robot.right_arm
        cur_lq = l_mount.ready_arm_q
        cur_rq = r_mount.ready_arm_q
        self._prev_lq = cur_lq
        self._prev_lg = l_mount.ready_gripper_width
        self._prev_rq = cur_rq
        self._prev_rg = r_mount.ready_gripper_width

        cx, cy = ep.fan_cradle_xy
        tx, ty = ep.fresh_tray_xy
        sx, sy = ep.scrap_bin_xy

        wps: list[_DualWaypoint] = []

        def ik_l(pos: tuple[float, float, float], yaw: float = 0.0, pitch: float = -0.25) -> tuple[float, ...]:
            nonlocal cur_lq
            cur_lq = self._kin.solve_world_ik(
                pos,
                quat_from_z_down_yaw(yaw, pitch_rad=pitch),
                mount=l_mount,
                seed_q=cur_lq,
                iterations=40,
            ).arm_q
            return cur_lq

        def ik_r(pos: tuple[float, float, float], yaw: float = 0.0, pitch: float = 0.0) -> tuple[float, ...]:
            nonlocal cur_rq
            cur_rq = self._kin.solve_world_ik(
                pos,
                quat_from_z_down_yaw(yaw, pitch_rad=pitch),
                mount=r_mount,
                seed_q=cur_rq,
                iterations=40,
            ).arm_q
            return cur_rq

        # 1. Left arm descends to stabilize the fan housing tab (leaning wrist away toward -X)
        lq_hover = ik_l((cx - 0.088, cy - 0.025, 0.14))
        wps.append(_DualWaypoint("LEFT_APPROACH_HOUSING", lq_hover, 0.010, cur_rq, 0.035, 22))
        lq_hold = ik_l((cx - 0.088, cy - 0.025, 0.044))
        wps.append(_DualWaypoint("LEFT_STABILIZE_HOUSING", lq_hold, 0.006, cur_rq, 0.035, 20))

        # 2. Right arm extracts worn bearing & deposits in scrap bin (unless skipped)
        if self._failure_mode != FailureMode.SKIP_WORN_BEARING_EXTRACTION:
            wps.append(_DualWaypoint("RIGHT_OVER_WORN", lq_hold, 0.006, ik_r((cx, cy, 0.14)), 0.022, 22))
            wps.append(_DualWaypoint("RIGHT_DESCEND_WORN", lq_hold, 0.006, ik_r((cx, cy, 0.040)), 0.022, 20))
            wps.append(_DualWaypoint("RIGHT_GRASP_WORN", lq_hold, 0.006, cur_rq, 0.002, 18))
            wps.append(_DualWaypoint("RIGHT_EXTRACT_WORN", lq_hold, 0.006, ik_r((cx, cy, 0.15)), 0.002, 24))
            wps.append(_DualWaypoint("RIGHT_OVER_SCRAP", lq_hold, 0.006, ik_r((sx, sy, 0.15)), 0.002, 24))
            wps.append(_DualWaypoint("RIGHT_LOWER_SCRAP", lq_hold, 0.006, ik_r((sx, sy, 0.052)), 0.002, 18))
            wps.append(_DualWaypoint("RIGHT_DROP_WORN", lq_hold, 0.006, cur_rq, 0.035, 14))
            wps.append(_DualWaypoint("RIGHT_CLEAR_SCRAP", lq_hold, 0.006, ik_r((sx, sy, 0.15)), 0.035, 16))

        # 3. Right arm picks fresh bearing & press-fits into bore
        wps.append(_DualWaypoint("RIGHT_OVER_FRESH", lq_hold, 0.006, ik_r((tx, ty, 0.14)), 0.026, 22))
        wps.append(_DualWaypoint("RIGHT_DESCEND_FRESH", lq_hold, 0.006, ik_r((tx, ty, 0.021)), 0.026, 20))
        wps.append(_DualWaypoint("RIGHT_GRASP_FRESH", lq_hold, 0.006, cur_rq, 0.002, 18))
        wps.append(_DualWaypoint("RIGHT_LIFT_FRESH", lq_hold, 0.006, ik_r((tx, ty, 0.15)), 0.002, 20))

        ins_pitch = 0.36 if self._failure_mode == FailureMode.COCKED_PRESS_INSERTION else 0.0
        ins_dx = 0.020 if self._failure_mode == FailureMode.COCKED_PRESS_INSERTION else 0.0
        wps.append(_DualWaypoint("RIGHT_OVER_BORE", lq_hold, 0.006, ik_r((cx + ins_dx, cy, 0.14), pitch=ins_pitch), 0.002, 24))
        wps.append(_DualWaypoint("RIGHT_PRESS_FIT", lq_hold, 0.006, ik_r((cx + ins_dx, cy, 0.043), pitch=ins_pitch), 0.002, 24))
        wps.append(_DualWaypoint("RIGHT_RELEASE_FRESH", lq_hold, 0.006, cur_rq, 0.024, 16))
        wps.append(_DualWaypoint("BOTH_RETRACT_AFTER_PRESS", ik_l((cx - 0.14, cy, 0.18)), 0.035, ik_r((cx, cy, 0.15)), 0.035, 22))

        # 4. Right arm spin-tests the revolute fan rotor paddle at (cx + 0.038, cy)
        lq_park = cur_lq
        wps.append(_DualWaypoint("RIGHT_SPIN_PRE", lq_park, 0.035, ik_r((cx + 0.038, cy - 0.032, 0.12)), 0.004, 18))
        wps.append(_DualWaypoint("RIGHT_SPIN_LOWER", lq_park, 0.035, ik_r((cx + 0.038, cy - 0.032, 0.034)), 0.004, 16))
        wps.append(_DualWaypoint("RIGHT_SPIN_SWEEP", lq_park, 0.035, ik_r((cx + 0.038, cy + 0.044, 0.034)), 0.004, 24))
        wps.append(_DualWaypoint("RIGHT_SPIN_RETRACT", lq_park, 0.035, ik_r((cx + 0.038, cy + 0.044, 0.16)), 0.035, 18))

        self._waypoints = wps
        self._wp_idx = 0
        self._wp_step = 0

    def act(self, snapshot: SceneSnapshot) -> DualArmCommand:
        if self.is_done:
            return DualArmCommand(
                left_arm_q=self._prev_lq,  # type: ignore[arg-type]
                left_gripper_width=self._prev_lg,
                right_arm_q=self._prev_rq,  # type: ignore[arg-type]
                right_gripper_width=self._prev_rg,
            )
        wp_cur = self._waypoints[self._wp_idx]
        self._wp_step += 1
        alpha = self._wp_step / max(1, wp_cur.duration_steps)
        lq = lerp_tuple(self._prev_lq, wp_cur.left_q, alpha)
        rq = lerp_tuple(self._prev_rq, wp_cur.right_q, alpha)
        lg = self._prev_lg + (wp_cur.left_g - self._prev_lg) * min(1.0, alpha)
        rg = self._prev_rg + (wp_cur.right_g - self._prev_rg) * min(1.0, alpha)
        if self._wp_step >= wp_cur.duration_steps:
            self._prev_lq = wp_cur.left_q
            self._prev_lg = wp_cur.left_g
            self._prev_rq = wp_cur.right_q
            self._prev_rg = wp_cur.right_g
            self._wp_idx += 1
            self._wp_step = 0
        return DualArmCommand(
            left_arm_q=lq,  # type: ignore[arg-type]
            left_gripper_width=lg,
            right_arm_q=rq,  # type: ignore[arg-type]
            right_gripper_width=rg,
        )


def make_policy(name: str) -> FanBearingOraclePolicy:
    """Factory for nominal oracle and failure-mode policies by name."""
    return FanBearingOraclePolicy(FailureMode(name))
