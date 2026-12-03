"""Scripted single-arm FR3 oracle and physics failure-mode policies for heatsink fin straightening."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.domain import SceneSnapshot
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.env import HeatsinkFinStraighteningEnv
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.scene import (
    BLADE_THICKNESS_X_M,
    TOOL_GRASP_HEIGHT_ABOVE_TIP_M,
)


class FailureMode(str, Enum):
    """Scripted physics failure modes used to validate the deterministic rubric."""

    NONE = "oracle"
    UNDERSHOOT = "undershoot"
    OVERBEND_FRACTURE = "overbend_fracture"
    COLLATERAL_DAMAGE = "collateral_damage"


@dataclass(frozen=True)
class _JointSegment:
    phase: str
    start_q: tuple[float, ...]
    end_q: tuple[float, ...]
    gripper_width: float
    steps: int


def _rot2(x: float, y: float, yaw: float) -> tuple[float, float]:
    c = math.cos(yaw)
    s = math.sin(yaw)
    return (c * x - s * y, s * x + c * y)


class SingleFR3HeatsinkOracle:
    """Deterministic scripted single-arm FR3 policy for heatsink fin straightening."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self._mode = failure_mode
        self._kin = kinematics if kinematics is not None else FR3Kinematics()
        self.name = failure_mode.value
        self._segments: list[_JointSegment] = []
        self._seg_idx: int = 0
        self._seg_step: int = 0
        self._last_cmd: RobotCommand | None = None

    @property
    def is_done(self) -> bool:
        return self._seg_idx >= len(self._segments)

    @property
    def phase_name(self) -> str:
        if not self._segments:
            return "INIT"
        if self._seg_idx >= len(self._segments):
            return "DONE"
        return self._segments[self._seg_idx].phase

    def reset(self, env: NewtonTaskEnv) -> None:
        if not isinstance(env, HeatsinkFinStraighteningEnv):
            raise TypeError(f"Expected HeatsinkFinStraighteningEnv, got {type(env).__name__}")
        ep = env.episode
        fcfg = env.cfg.fin
        mount = env.cfg.arm_mount
        self._segments = []
        self._seg_idx = 0
        self._seg_step = 0

        cur_q = mount.ready_arm_q
        q_down_0 = quat_from_z_down_yaw(0.0)
        q_down_hs = quat_from_z_down_yaw(ep.heatsink_yaw_rad)

        def solve(pos: tuple[float, float, float], quat: tuple[float, float, float, float]) -> tuple[float, ...]:
            res = self._kin.solve_world_ik(pos, quat, mount, seed_q=cur_q, iterations=40)
            return res.arm_q

        def move_to(
            phase: str,
            pos: tuple[float, float, float],
            quat: tuple[float, float, float, float],
            grip: float,
            steps: int,
        ) -> None:
            nonlocal cur_q
            target_q = solve(pos, quat)
            self._segments.append(_JointSegment(phase, cur_q, target_q, grip, steps))
            cur_q = target_q

        def hold(phase: str, grip: float, steps: int) -> None:
            self._segments.append(_JointSegment(phase, cur_q, cur_q, grip, steps))

        def hs_world_xy(lx: float, ly: float) -> tuple[float, float]:
            rx, ry = _rot2(lx, ly, ep.heatsink_yaw_rad)
            return (ep.heatsink_xy[0] + rx, ep.heatsink_xy[1] + ry)

        open_g = 0.036
        close_g = 0.004
        cradle_grasp_z = ep.cradle_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M
        hover_z = cradle_grasp_z + 0.090
        cx, cy = ep.tool_cradle_xy

        # Stage 1: Pick up straightening blade tool from slotted cradle
        move_to("PICK_TOOL", (cx, cy, hover_z), q_down_0, open_g, 20)
        move_to("PICK_TOOL", (cx, cy, cradle_grasp_z), q_down_0, open_g, 16)
        hold("PICK_TOOL", close_g, 14)
        move_to("PICK_TOOL", (cx, cy, hover_z), q_down_0, close_g, 18)

        # Stage 2: Position blade in the gap on the bent side of the target fin and reshape
        fin_idx = ep.target_fin_index
        if self._mode == FailureMode.COLLATERAL_DAMAGE:
            # Push a healthy neighboring fin instead of the bent fin
            fin_idx = fin_idx - 1 if fin_idx > 1 else fin_idx + 1

        base_x = ep.fin_base_local_x[fin_idx]
        bend_rad = ep.initial_bend_rad if fin_idx == ep.target_fin_index else 0.0
        sign = 1.0 if ep.initial_bend_rad >= 0.0 else -1.0

        # Engage upper 16 mm of fin with the thin blade while keeping the wider handle >11 mm clear above fin tops
        blade_tip_z = ep.baseplate_top_z + fcfg.fin_height_m - (
            0.022 if self._mode == FailureMode.OVERBEND_FRACTURE else 0.015
        )
        tcp_engage_z = blade_tip_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M
        tcp_above_hs_z = ep.baseplate_top_z + fcfg.fin_height_m + TOOL_GRASP_HEIGHT_ABOVE_TIP_M + 0.030

        half_clearance = 0.5 * fcfg.fin_thickness_m + 0.5 * BLADE_THICKNESS_X_M
        # Insert dead-center in the open air gap between the bent fin tip and the adjacent fin
        tip_bent_x = base_x + fcfg.fin_height_m * math.sin(bend_rad)
        neighbor_x = base_x + sign * fcfg.fin_pitch_m
        insert_local_x = 0.5 * (tip_bent_x + neighbor_x)

        # Compute target blade X to yield the fin's rest angle back to 0.0 rad (compensating for springback!)
        lever_z = fcfg.fin_height_m - 0.004
        if self._mode == FailureMode.UNDERSHOOT:
            target_theta = 0.55 * bend_rad
        elif self._mode == FailureMode.OVERBEND_FRACTURE:
            target_theta = -sign * (fcfg.fracture_angle_rad + 0.14)
        elif self._mode == FailureMode.COLLATERAL_DAMAGE:
            target_theta = -sign * 0.24
        else:
            # Slightly over-correct by yield_angle_rad so elastic springback lands right at 0.0 rad
            target_theta = -sign * (fcfg.yield_angle_rad + 0.006)

        push_local_x = base_x + lever_z * math.sin(target_theta) + sign * half_clearance
        if self._mode == FailureMode.OVERBEND_FRACTURE:
            push_local_x = base_x - sign * 0.034
        retract_local_x = base_x + sign * (half_clearance + 0.0045)

        ix, iy = hs_world_xy(insert_local_x, 0.0)
        px, py = hs_world_xy(push_local_x, 0.0)
        rx, ry = hs_world_xy(retract_local_x, 0.0)

        move_to("RESHAPE_FIN", (ix, iy, tcp_above_hs_z), q_down_hs, close_g, 22)
        if self._mode == FailureMode.OVERBEND_FRACTURE:
            # Adversarial failure: slam directly onto the target fin top, exceeding fracture force/angle
            cx_f, cy_f = hs_world_xy(tip_bent_x, 0.0)
            move_to("OVERBEND_FRACTURE", (cx_f, cy_f, tcp_above_hs_z), q_down_hs, close_g, 14)
            move_to("OVERBEND_FRACTURE", (cx_f, cy_f, tcp_engage_z - 0.025), q_down_hs, close_g, 12)
            hold("OVERBEND_FRACTURE", close_g, 12)
            move_to("OVERBEND_FRACTURE", (cx_f, cy_f, tcp_above_hs_z), q_down_hs, close_g, 16)
            self._last_cmd = RobotCommand.single_arm(
                cur_q, open_g, robot_type="single_fr3", arm_id="fr3"
            )
            return

        move_to("RESHAPE_FIN", (ix, iy, tcp_engage_z), q_down_hs, close_g, 18)

        push_steps = 12 if self._mode == FailureMode.OVERBEND_FRACTURE else 32
        move_to("RESHAPE_FIN", (px, py, tcp_engage_z), q_down_hs, close_g, push_steps)
        hold("RESHAPE_FIN", close_g, 10)
        move_to("RESHAPE_FIN", (rx, ry, tcp_engage_z), q_down_hs, close_g, 16)
        move_to("RESHAPE_FIN", (rx, ry, tcp_above_hs_z), q_down_hs, close_g, 18)

        # Stage 3: Return straightening tool into 4-walled slotted cradle and retract to ready pose
        move_to("RETURN_TOOL", (cx, cy, hover_z), q_down_0, close_g, 22)
        move_to("RETURN_TOOL", (cx, cy, cradle_grasp_z + 0.002), q_down_0, close_g, 20)
        hold("RETURN_TOOL", close_g, 6)
        hold("RETURN_TOOL", open_g, 14)
        move_to("RETURN_TOOL", (cx, cy, hover_z), q_down_0, open_g, 18)

        self._segments.append(_JointSegment("COMPLETE", cur_q, mount.ready_arm_q, open_g, 20))
        cur_q = mount.ready_arm_q
        hold("COMPLETE", open_g, 10)

        self._last_cmd = RobotCommand.single_arm(
            mount.ready_arm_q, open_g, robot_type="single_fr3", arm_id="fr3"
        )

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        if self._seg_idx >= len(self._segments):
            assert self._last_cmd is not None
            return self._last_cmd

        seg = self._segments[self._seg_idx]
        self._seg_step += 1
        alpha = min(1.0, self._seg_step / max(1, seg.steps))
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        q = tuple(float(a + s * (b - a)) for a, b in zip(seg.start_q, seg.end_q))
        cmd = RobotCommand.single_arm(
            joint_q=q,
            gripper_width=seg.gripper_width,
            robot_type="single_fr3",
            arm_id="fr3",
        )
        self._last_cmd = cmd
        if self._seg_step >= seg.steps:
            self._seg_idx += 1
            self._seg_step = 0
        return cmd


def make_policy(
    policy_name: str = "oracle",
    kinematics: FR3Kinematics | None = None,
) -> SingleFR3HeatsinkOracle:
    """Factory creating either the nominal oracle or a named failure-mode policy."""
    for mode in FailureMode:
        if mode.value == policy_name:
            return SingleFR3HeatsinkOracle(failure_mode=mode, kinematics=kinematics)
    raise ValueError(f"Unknown heatsink_fin_straightening policy: {policy_name!r}")
