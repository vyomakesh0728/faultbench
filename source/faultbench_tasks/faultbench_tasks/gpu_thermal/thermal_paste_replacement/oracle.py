"""Scripted single-arm FR3 oracle and physics failure-mode policies for thermal paste replacement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.domain import (
    DispensePattern,
    EpisodeSpec,
    SceneSnapshot,
)
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.env import ThermalPasteReplacementEnv
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.scene import TOOL_GRASP_HEIGHT_ABOVE_TIP_M


class FailureMode(str, Enum):
    """Scripted physics failure modes used to validate the deterministic rubric."""

    NONE = "oracle"
    SKIP_WIPE = "skip_wipe"
    UNDER_DISPENSE = "under_dispense"
    OVER_DISPENSE = "over_dispense"
    DIE_IMPACT = "die_impact"


@dataclass(frozen=True)
class _JointSegment:
    phase: str
    start_q: tuple[float, ...]
    end_q: tuple[float, ...]
    gripper_width: float
    tool_action: float
    steps: int


def _rot2(x: float, y: float, yaw: float) -> tuple[float, float]:
    c = math.cos(yaw)
    s = math.sin(yaw)
    return (c * x - s * y, s * x + c * y)


class SingleFR3ThermalPasteOracle:
    """Deterministic scripted single-arm FR3 policy for thermal paste replacement."""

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
        if not isinstance(env, ThermalPasteReplacementEnv):
            raise TypeError(f"Expected ThermalPasteReplacementEnv, got {type(env).__name__}")
        ep = env.episode
        mount = env.cfg.arm_mount
        self._segments = []
        self._seg_idx = 0
        self._seg_step = 0

        cur_q = mount.ready_arm_q
        q_down_0 = quat_from_z_down_yaw(0.0)
        q_down_pcb = quat_from_z_down_yaw(ep.pcb_yaw_rad)

        def solve(pos: tuple[float, float, float], quat: tuple[float, float, float, float]) -> tuple[float, ...]:
            nonlocal cur_q
            res = self._kin.solve_world_ik(pos, quat, mount, seed_q=cur_q, iterations=40)
            return res.arm_q

        def move_to(
            phase: str,
            pos: tuple[float, float, float],
            quat: tuple[float, float, float, float],
            grip: float,
            steps: int,
            tool_action: float = 0.0,
        ) -> None:
            nonlocal cur_q
            target_q = solve(pos, quat)
            self._segments.append(_JointSegment(phase, cur_q, target_q, grip, tool_action, steps))
            cur_q = target_q

        def hold(phase: str, grip: float, steps: int, tool_action: float = 0.0) -> None:
            self._segments.append(_JointSegment(phase, cur_q, cur_q, grip, tool_action, steps))

        def die_world_xy(lx: float, ly: float) -> tuple[float, float]:
            rx, ry = _rot2(lx, ly, ep.pcb_yaw_rad)
            return (ep.pcb_xy[0] + rx, ep.pcb_xy[1] + ry)

        open_g = 0.036
        close_g = 0.004
        cradle_grasp_z = ep.cradle_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M
        hover_z = cradle_grasp_z + 0.095
        die_wipe_z = ep.die_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M - 0.0020
        die_disp_z = ep.die_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M + 0.0045
        die_hover_z = ep.die_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M + 0.075

        wx, wy = ep.wipe_cradle_xy
        sx, sy = ep.syringe_cradle_xy

        # Stage 1: Pick up wipe tool & wipe old thermal paste off the GPU die
        if self._mode != FailureMode.SKIP_WIPE:
            move_to("PICK_WIPE", (wx, wy, hover_z), q_down_0, open_g, 20)
            move_to("PICK_WIPE", (wx, wy, cradle_grasp_z), q_down_0, open_g, 16)
            hold("PICK_WIPE", close_g, 14)
            move_to("PICK_WIPE", (wx, wy, hover_z), q_down_0, close_g, 18)

            # Approach die and perform 4-row lawnmower wiping sweep keeping pad flat on die
            p0x, p0y = die_world_xy(-0.012, -0.012)
            move_to("WIPE_DIE", (p0x, p0y, die_hover_z), q_down_pcb, close_g, 20)

            if self._mode == FailureMode.DIE_IMPACT:
                # Adversarial failure: slam hard downward into the GPU silicon die
                cx, cy = die_world_xy(0.0, 0.0)
                move_to("DIE_IMPACT", (cx, cy, die_wipe_z - 0.022), q_down_pcb, close_g, 12)
                hold("DIE_IMPACT", close_g, 15)
                move_to("DIE_IMPACT", (cx, cy, die_hover_z), q_down_pcb, close_g, 18)
                self._last_cmd = RobotCommand.single_arm(
                    cur_q, open_g, robot_type="single_fr3", arm_id="fr3"
                )
                return

            move_to("WIPE_DIE", (p0x, p0y, die_wipe_z), q_down_pcb, close_g, 24)
            sweep_pts = [
                (0.014, 0.014, -0.0003),
                (0.015, -0.013, -0.0005),
                (0.015, -0.004, -0.0008),
                (-0.014, -0.004, -0.0010),
                (-0.014, 0.005, -0.0012),
                (0.015, 0.005, -0.0014),
                (0.015, 0.013, -0.0022),
                (-0.014, 0.013, -0.0020),
                (0.017, 0.016, -0.0026),
                (0.016, -0.013, -0.0022),
                (-0.015, -0.014, -0.0020),
                (-0.015, 0.014, -0.0022),
            ]
            for lx, ly, dz in sweep_pts:
                tx, ty = die_world_xy(lx, ly)
                move_to("WIPE_DIE", (tx, ty, die_wipe_z + dz), q_down_pcb, close_g, 14)
            end_x, end_y = die_world_xy(-0.015, 0.014)
            move_to("RETURN_WIPE", (end_x, end_y, die_hover_z), q_down_pcb, close_g, 14)

            # Return wipe tool to cradle
            move_to("RETURN_WIPE", (wx, wy, hover_z), q_down_0, close_g, 20)
            move_to("RETURN_WIPE", (wx, wy, cradle_grasp_z + 0.001), q_down_0, close_g, 16)
            hold("RETURN_WIPE", open_g, 12)
            move_to("RETURN_WIPE", (wx, wy, hover_z), q_down_0, open_g, 16)

        # Stage 2: Pick up syringe tool & dispense fresh thermal paste
        move_to("PICK_SYRINGE", (sx, sy, hover_z), q_down_0, open_g, 20)
        move_to("PICK_SYRINGE", (sx, sy, cradle_grasp_z), q_down_0, open_g, 16)
        hold("PICK_SYRINGE", close_g, 14)
        move_to("PICK_SYRINGE", (sx, sy, hover_z), q_down_0, close_g, 18)

        # Choose dispensing trajectory points
        if self._mode == FailureMode.UNDER_DISPENSE:
            disp_points = [(0.0, 0.0)]
            dwell_steps = 4
            move_steps = 8
        elif self._mode == FailureMode.OVER_DISPENSE:
            disp_points = [
                (-0.010, -0.010),
                (0.010, -0.010),
                (0.000, 0.000),
                (-0.010, 0.010),
                (0.010, 0.010),
            ]
            dwell_steps = 18
            move_steps = 14
        else:
            if ep.dispense_pattern == DispensePattern.FIVE_DOT:
                disp_points = [
                    (-0.012, -0.012),
                    (0.012, -0.012),
                    (0.012, 0.012),
                    (-0.012, 0.012),
                    (0.000, 0.000),
                ]
                dwell_steps = 4
                move_steps = 8
            elif ep.dispense_pattern == DispensePattern.CROSS_SPREAD:
                disp_points = [
                    (-0.012, -0.012),
                    (0.012, -0.012),
                    (0.000, 0.000),
                    (0.012, 0.012),
                    (-0.012, 0.012),
                ]
                dwell_steps = 3
                move_steps = 8
            else:  # GRID_UNIFORM
                disp_points = [
                    (-0.011, -0.011),
                    (0.011, -0.011),
                    (0.011, 0.000),
                    (-0.011, 0.000),
                    (-0.011, 0.011),
                    (0.011, 0.011),
                ]
                dwell_steps = 3
                move_steps = 8

        d0x, d0y = die_world_xy(disp_points[0][0], disp_points[0][1])
        move_to("DISPENSE_PASTE", (d0x, d0y, die_hover_z), q_down_pcb, close_g, 20)
        move_to("DISPENSE_PASTE", (d0x, d0y, die_disp_z), q_down_pcb, close_g, 14)

        for idx, (lx, ly) in enumerate(disp_points):
            tx, ty = die_world_xy(lx, ly)
            if idx > 0:
                move_to("DISPENSE_PASTE", (tx, ty, die_disp_z), q_down_pcb, close_g, move_steps, tool_action=1.0)
            hold("DISPENSE_PASTE", close_g, dwell_steps, tool_action=1.0)

        last_x, last_y = die_world_xy(disp_points[-1][0], disp_points[-1][1])
        move_to("RETURN_SYRINGE", (last_x, last_y, die_hover_z), q_down_pcb, close_g, 14, tool_action=0.0)
        move_to("RETURN_SYRINGE", (sx, sy, hover_z), q_down_0, close_g, 20)
        move_to("RETURN_SYRINGE", (sx, sy, cradle_grasp_z + 0.001), q_down_0, close_g, 16)
        hold("RETURN_SYRINGE", open_g, 12)
        move_to("RETURN_SYRINGE", (sx, sy, hover_z), q_down_0, open_g, 16)

        # Return to ready posture
        self._segments.append(_JointSegment("COMPLETE", cur_q, mount.ready_arm_q, open_g, 0.0, 20))
        cur_q = mount.ready_arm_q
        hold("COMPLETE", open_g, 8)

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
        # Smoothstep interpolation for low-jerk joint trajectories
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        q = tuple(float(a + s * (b - a)) for a, b in zip(seg.start_q, seg.end_q))
        cmd = RobotCommand.single_arm(
            joint_q=q,
            gripper_width=seg.gripper_width,
            robot_type="single_fr3",
            arm_id="fr3",
            tool_action=seg.tool_action,
        )
        self._last_cmd = cmd
        if self._seg_step >= seg.steps:
            self._seg_idx += 1
            self._seg_step = 0
        return cmd


def make_policy(
    policy_name: str = "oracle",
    kinematics: FR3Kinematics | None = None,
) -> SingleFR3ThermalPasteOracle:
    """Factory creating either the nominal oracle or a named failure-mode policy."""
    for mode in FailureMode:
        if mode.value == policy_name:
            return SingleFR3ThermalPasteOracle(failure_mode=mode, kinematics=kinematics)
    raise ValueError(f"Unknown thermal_paste_replacement policy: {policy_name!r}")
