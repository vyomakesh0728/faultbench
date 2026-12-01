"""Scripted dual-arm FR3 oracle controller and physics failure-mode policies.

Drives both FR3 arms purely via ``DualArmCommand`` joint targets computed from
``FR3Kinematics`` analytic IK and live ``SceneSnapshot`` observations — no
object teleportation or simulator state mutation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import DualArmCommand
from faultbench.sim.dual_fr3 import FR3Kinematics, quat_from_z_down_yaw
from faultbench_assets.consumables.thermal_pads import RELEASE_LINER_SPEC
from faultbench_assets.hardware.gpu_pcb import GPU_PCB_SPEC
from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    EpisodeSpec,
    SceneSnapshot,
    ThicknessSpec,
)


class FailureMode(str, Enum):
    """Supported execution modes for validation and regression testing."""

    NONE = "oracle"
    WRONG_THICKNESS = "fail_wrong_thickness"
    UNPEELED_FILM = "fail_unpeeled_film"
    MISALIGNED = "fail_misaligned"
    UNREMOVED_PAD = "fail_unremoved_pad"
    DIE_COLLISION = "fail_die_collision"


@dataclass(frozen=True)
class _ArmWaypoint:
    """Single synchronized dual-arm waypoint segment."""

    name: str
    left_pos: tuple[float, float, float] | None  # None -> hold ready posture
    left_yaw: float
    left_grip: float
    right_pos: tuple[float, float, float] | None  # None -> hold ready posture
    right_yaw: float
    right_grip: float
    duration_steps: int
    left_pitch: float = 0.0
    right_pitch: float = 0.0


# FR3 finger tips extend 9.25 mm below fr3_hand_tcp; setting TCP 6.5 mm above
# pad center places finger pads squarely around the thin pad edges with clear
# room above the inset VRAM / tray / peel-anvil pedestals.
_TCP_Z_OFFSET_PAD = 0.0065
_TCP_Z_OFFSET_TAB = 0.0065
_GRIP_OPEN = 0.032
_GRIP_DAMAGED = 0.0065    # gentle 2.5-3.5 mm over-closure on 18-22 mm damaged pads (no thin-wafer ejection)
_GRIP_FRESH_PAD = 0.0078  # clamps 22 mm pad firmly while finger gap stops at ~21.6 mm (clear of 14 mm liner)
_GRIP_PULL_TAB = 0.0036   # calibrated 2.7 mm over-closure on 12.6 mm textured pull-tab


class DualFR3OraclePolicy:
    """Deterministic state-machine bimanual FR3 controller for VRAM pad replacement."""

    def __init__(
        self,
        failure_mode: FailureMode = FailureMode.NONE,
        robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self._failure_mode = failure_mode
        self._robot_cfg = robot_cfg
        self._kin = kinematics if kinematics is not None else FR3Kinematics(robot_cfg)
        self.name = failure_mode.value

        self._waypoints: list[_ArmWaypoint] = []
        self._wp_idx = 0
        self._wp_step = 0
        self._start_left_q: np.ndarray = np.array(robot_cfg.left_arm.ready_arm_q, dtype=np.float64)
        self._start_right_q: np.ndarray = np.array(robot_cfg.right_arm.ready_arm_q, dtype=np.float64)
        self._start_left_g: float = robot_cfg.left_arm.ready_gripper_width
        self._start_right_g: float = robot_cfg.right_arm.ready_gripper_width
        self._target_left_q: np.ndarray = self._start_left_q.copy()
        self._target_right_q: np.ndarray = self._start_right_q.copy()
        self._target_left_g: float = self._start_left_g
        self._target_right_g: float = self._start_right_g
        self._done = False
        self._phase_name = "INIT"

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def phase_name(self) -> str:
        return self._phase_name

    def _choose_pad_thickness(self, episode: EpisodeSpec) -> ThicknessSpec:
        if self._failure_mode == FailureMode.WRONG_THICKNESS:
            return next(t for t in ThicknessSpec if t != episode.required_thickness)
        return episode.required_thickness

    def _build_plan(self, snapshot: SceneSnapshot) -> list[_ArmWaypoint]:
        ep = snapshot.episode
        site = ep.target_site
        scrap_x, scrap_y = ep.scrap_bin_xy
        anvil_x, anvil_y = ep.peel_anvil_xy
        anvil_z = ep.peel_anvil_top_z

        chosen_thickness = self._choose_pad_thickness(ep)
        chosen_slot = next(s for s in ep.tray_slots if s.thickness == chosen_thickness)
        pad_t = chosen_thickness.thickness_m

        dmg_x, dmg_y, dmg_z = snapshot.damaged_pad_pose.pos
        dmg_yaw = snapshot.damaged_pad_pose.yaw_rad

        plan: list[_ArmWaypoint] = []

        # Optional deliberate die-impact failure mode
        if self._failure_mode == FailureMode.DIE_COLLISION:
            die_x, die_y = ep.pcb_xy
            die_top = GPU_PCB_SPEC.die_top_z
            plan.extend(
                [
                    _ArmWaypoint("DIE_APPROACH", (die_x, die_y, die_top + 0.08), 0.0, 0.005, None, math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("DIE_STRIKE", (die_x, die_y, die_top - 0.006), 0.0, 0.005, None, math.pi, _GRIP_OPEN, 18),
                    _ArmWaypoint("DIE_RETRACT", (die_x, die_y, die_top + 0.09), 0.0, 0.005, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("HOME", None, 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                ]
            )
            return plan

        # Stage 1: Remove damaged old thermal pad from target VRAM site (skipped in UNREMOVED_PAD failure mode)
        if self._failure_mode != FailureMode.UNREMOVED_PAD:
            dmg_grip_z = dmg_z + _TCP_Z_OFFSET_PAD
            plan.extend(
                [
                    _ArmWaypoint("REMOVE_APPROACH", (dmg_x, dmg_y, dmg_grip_z + 0.085), dmg_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 20),
                    _ArmWaypoint("REMOVE_DESCEND", (dmg_x, dmg_y, dmg_grip_z), dmg_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 16),
                    _ArmWaypoint("REMOVE_SETTLE", (dmg_x, dmg_y, dmg_grip_z), dmg_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 8),
                    _ArmWaypoint("REMOVE_GRASP", (dmg_x, dmg_y, dmg_grip_z), dmg_yaw, _GRIP_DAMAGED, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("REMOVE_HOLD", (dmg_x, dmg_y, dmg_grip_z), dmg_yaw, _GRIP_DAMAGED, None, math.pi, _GRIP_OPEN, 10),
                    _ArmWaypoint("REMOVE_LIFT", (dmg_x, dmg_y, dmg_grip_z + 0.095), dmg_yaw, _GRIP_DAMAGED, None, math.pi, _GRIP_OPEN, 20),
                    _ArmWaypoint("REMOVE_TO_SCRAP", (scrap_x - 0.015, scrap_y, 0.115), 0.0, _GRIP_DAMAGED, None, math.pi, _GRIP_OPEN, 32),
                    _ArmWaypoint("REMOVE_LOWER_SCRAP", (scrap_x - 0.015, scrap_y, 0.062), 0.0, _GRIP_DAMAGED, None, math.pi, _GRIP_OPEN, 14),
                    _ArmWaypoint("REMOVE_RELEASE", (scrap_x - 0.015, scrap_y, 0.062), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                    _ArmWaypoint("REMOVE_RETRACT", (scrap_x - 0.015, scrap_y, 0.130), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 12),
                ]
            )

        # Stage 2: Pick fresh replacement thermal pad from supply tray
        sx, sy = chosen_slot.world_xy
        pad_tray_z = chosen_slot.surface_z + 0.5 * pad_t + _TCP_Z_OFFSET_PAD
        plan.extend(
            [
                _ArmWaypoint("PICK_APPROACH", (sx, sy, pad_tray_z + 0.085), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 20),
                _ArmWaypoint("PICK_DESCEND", (sx, sy, pad_tray_z), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 16),
                _ArmWaypoint("PICK_SETTLE", (sx, sy, pad_tray_z), 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 8),
                _ArmWaypoint("PICK_GRASP", (sx, sy, pad_tray_z), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 14),
                _ArmWaypoint("PICK_HOLD", (sx, sy, pad_tray_z), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 10),
                _ArmWaypoint("PICK_LIFT", (sx, sy, pad_tray_z + 0.085), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 16),
            ]
        )

        # Stage 3: Bimanual protective release-liner film peeling at the peel anvil
        if self._failure_mode != FailureMode.UNPEELED_FILM:
            pad_anvil_z = anvil_z + 0.5 * pad_t + _TCP_Z_OFFSET_PAD + 0.0008
            # Grasp 16 mm deeper along the pull-tab (25 mm jaw engagement, >43 mm clear of left palm)
            tab_x = anvil_x + RELEASE_LINER_SPEC.tab_grasp_offset_x - 0.016
            tab_z = anvil_z + pad_t + 0.5 * RELEASE_LINER_SPEC.tab_grip_thickness_z + _TCP_Z_OFFSET_TAB
            r_tilt = 0.58  # +33 deg pitch tilts Right FR3 wrist cleanly toward +X (>130 mm clearance)
            l_tilt = 0.0   # Keep Left FR3 vertical so pad stays centered in jaws with zero tilt slip
            plan.extend(
                [
                    _ArmWaypoint("PEEL_TRANSFER_ABOVE", (anvil_x, anvil_y, pad_anvil_z + 0.080), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 22, left_pitch=l_tilt),
                    _ArmWaypoint("PEEL_TRANSFER_SETTLE", (anvil_x, anvil_y, pad_anvil_z + 0.080), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 8, left_pitch=l_tilt),
                    _ArmWaypoint("PEEL_HOLD_ON_ANVIL", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 16, left_pitch=l_tilt),
                    _ArmWaypoint("PEEL_RIGHT_STAGE", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x + 0.085, anvil_y, tab_z + 0.110), math.pi, _GRIP_OPEN, 16, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_APPROACH", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x, anvil_y, tab_z + 0.055), math.pi, _GRIP_OPEN, 16, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_DESCEND", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x, anvil_y, tab_z), math.pi, _GRIP_OPEN, 14, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_SETTLE", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x, anvil_y, tab_z), math.pi, _GRIP_OPEN, 8, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_GRASP_TAB", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x, anvil_y, tab_z), math.pi, _GRIP_PULL_TAB, 14, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_HOLD_TAB", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x, anvil_y, tab_z), math.pi, _GRIP_PULL_TAB, 10, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_PULL_START", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x + 0.025, anvil_y, tab_z + 0.042), math.pi, _GRIP_PULL_TAB, 24, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_PULL_CLEAR", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x + 0.075, anvil_y, tab_z + 0.105), math.pi, _GRIP_PULL_TAB, 26, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_CLEAR_Y", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (tab_x + 0.075, scrap_y, 0.175), math.pi, _GRIP_PULL_TAB, 22, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_TO_SCRAP", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (scrap_x + 0.048, scrap_y, 0.130), math.pi, _GRIP_PULL_TAB, 22, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_LOWER_SCRAP", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (scrap_x + 0.048, scrap_y, 0.078), math.pi, _GRIP_PULL_TAB, 14, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_RELEASE", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (scrap_x + 0.048, scrap_y, 0.078), math.pi, _GRIP_OPEN, 14, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_RETRACT", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, (scrap_x + 0.145, scrap_y, 0.240), math.pi, _GRIP_OPEN, 16, left_pitch=l_tilt, right_pitch=r_tilt),
                    _ArmWaypoint("PEEL_RIGHT_HOME", (anvil_x, anvil_y, pad_anvil_z), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 18, left_pitch=l_tilt),
                    _ArmWaypoint("PEEL_LEFT_LIFT", (anvil_x, anvil_y, pad_anvil_z + 0.085), 0.0, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 16, left_pitch=0.0),
                ]
            )

        # Stage 4: Compliant placement onto target VRAM IC site
        place_x, place_y = site.world_xy
        place_yaw = site.world_yaw_rad
        if self._failure_mode == FailureMode.MISALIGNED:
            place_x += 0.011
            place_y += 0.007
            place_yaw += math.radians(24.0)

        seat_z = site.surface_z + 0.5 * pad_t + _TCP_Z_OFFSET_PAD
        plan.extend(
            [
                _ArmWaypoint("PLACE_APPROACH", (place_x, place_y, seat_z + 0.085), place_yaw, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 24),
                _ArmWaypoint("PLACE_SETTLE_ABOVE", (place_x, place_y, seat_z + 0.085), place_yaw, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 8),
                _ArmWaypoint("PLACE_ALIGN_DESCEND", (place_x, place_y, seat_z + 0.005), place_yaw, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 16),
                _ArmWaypoint("PLACE_COMPLIANT_SEAT", (place_x, place_y, seat_z - 0.0008), place_yaw, _GRIP_FRESH_PAD, None, math.pi, _GRIP_OPEN, 16),
                _ArmWaypoint("PLACE_RELEASE", (place_x, place_y, seat_z + 0.0010), place_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 14),
                _ArmWaypoint("PLACE_RETRACT", (place_x, place_y, seat_z + 0.095), place_yaw, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 16),
                _ArmWaypoint("HOME", None, 0.0, _GRIP_OPEN, None, math.pi, _GRIP_OPEN, 18),
            ]
        )
        return plan

    def _solve_waypoint_targets(self, wp_item: _ArmWaypoint) -> None:
        if wp_item.left_pos is None:
            self._target_left_q = np.array(self._robot_cfg.left_arm.ready_arm_q, dtype=np.float64)
        else:
            res_l = self._kin.solve_world_ik(
                wp_item.left_pos,
                quat_from_z_down_yaw(wp_item.left_yaw, wp_item.left_pitch),
                self._robot_cfg.left_arm,
                seed_q=tuple(float(v) for v in self._start_left_q),
            )
            self._target_left_q = np.array(res_l.arm_q, dtype=np.float64)

        if wp_item.right_pos is None:
            self._target_right_q = np.array(self._robot_cfg.right_arm.ready_arm_q, dtype=np.float64)
        else:
            res_r = self._kin.solve_world_ik(
                wp_item.right_pos,
                quat_from_z_down_yaw(wp_item.right_yaw, wp_item.right_pitch),
                self._robot_cfg.right_arm,
                seed_q=tuple(float(v) for v in self._start_right_q),
            )
            self._target_right_q = np.array(res_r.arm_q, dtype=np.float64)

        self._target_left_g = wp_item.left_grip
        self._target_right_g = wp_item.right_grip
        self._phase_name = wp_item.name

    def reset(self, env: NewtonTaskEnv) -> None:
        snap = env.snapshot()
        self._waypoints = self._build_plan(snap)
        self._wp_idx = 0
        self._wp_step = 0
        self._done = False
        self._start_left_q = np.array(snap.left_arm_q, dtype=np.float64)
        self._start_right_q = np.array(snap.right_arm_q, dtype=np.float64)
        self._start_left_g = snap.left_gripper_width
        self._start_right_g = snap.right_gripper_width
        self._solve_waypoint_targets(self._waypoints[0])

    def _compensate_in_hand_offset(self, snapshot: SceneSnapshot) -> None:
        """Adjust remaining PLACE_* waypoints using observed in-hand pad offset relative to left TCP."""
        chosen_t = self._choose_pad_thickness(snapshot.episode)
        pad = snapshot.pad_by_thickness(chosen_t)
        # In-hand offset expressed in current TCP frame (yaw=0 right after PICK_LIFT / PEEL_LEFT_LIFT)
        dx_local = pad.pose.pos[0] - snapshot.left_tcp_pos[0]
        dy_local = pad.pose.pos[1] - snapshot.left_tcp_pos[1]
        # Reject bogus compensation if pad is not actually in hand
        if math.hypot(dx_local, dy_local) > 0.020:
            return
        for idx in range(self._wp_idx, len(self._waypoints)):
            wp_i = self._waypoints[idx]
            if wp_i.name.startswith("PLACE_") and wp_i.left_pos is not None:
                c = math.cos(wp_i.left_yaw)
                s = math.sin(wp_i.left_yaw)
                rot_dx = c * dx_local - s * dy_local
                rot_dy = s * dx_local + c * dy_local
                self._waypoints[idx] = _ArmWaypoint(
                    name=wp_i.name,
                    left_pos=(wp_i.left_pos[0] - rot_dx, wp_i.left_pos[1] - rot_dy, wp_i.left_pos[2]),
                    left_yaw=wp_i.left_yaw,
                    left_grip=wp_i.left_grip,
                    right_pos=wp_i.right_pos,
                    right_yaw=wp_i.right_yaw,
                    right_grip=wp_i.right_grip,
                    duration_steps=wp_i.duration_steps,
                    left_pitch=wp_i.left_pitch,
                    right_pitch=wp_i.right_pitch,
                )

    def _servo_hover_alignment(self, snapshot: SceneSnapshot) -> None:
        """Fine XY visual alignment right before final descent onto the target VRAM IC."""
        chosen_t = self._choose_pad_thickness(snapshot.episode)
        pad = snapshot.pad_by_thickness(chosen_t)
        site = snapshot.episode.target_site
        desired_x, desired_y = site.world_xy
        if self._failure_mode == FailureMode.MISALIGNED:
            desired_x += 0.011
            desired_y += 0.007

        err_x = pad.pose.pos[0] - desired_x
        err_y = pad.pose.pos[1] - desired_y
        if math.hypot(err_x, err_y) > 0.025:
            return
        for idx in range(self._wp_idx, len(self._waypoints)):
            wp_i = self._waypoints[idx]
            if wp_i.name.startswith("PLACE_") and wp_i.left_pos is not None:
                self._waypoints[idx] = _ArmWaypoint(
                    name=wp_i.name,
                    left_pos=(wp_i.left_pos[0] - err_x, wp_i.left_pos[1] - err_y, wp_i.left_pos[2]),
                    left_yaw=wp_i.left_yaw,
                    left_grip=wp_i.left_grip,
                    right_pos=wp_i.right_pos,
                    right_yaw=wp_i.right_yaw,
                    right_grip=wp_i.right_grip,
                    duration_steps=wp_i.duration_steps,
                    left_pitch=wp_i.left_pitch,
                    right_pitch=wp_i.right_pitch,
                )

    def act(self, snapshot: SceneSnapshot) -> DualArmCommand:
        if self._done:
            return DualArmCommand(
                left_arm_q=tuple(float(v) for v in self._target_left_q),  # type: ignore[arg-type]
                left_gripper_width=self._target_left_g,
                right_arm_q=tuple(float(v) for v in self._target_right_q),  # type: ignore[arg-type]
                right_gripper_width=self._target_right_g,
            )

        wp_item = self._waypoints[self._wp_idx]
        self._wp_step += 1
        # Smooth cubic ease-in-out interpolation between joint targets
        u = min(1.0, self._wp_step / float(max(1, wp_item.duration_steps)))
        alpha = u * u * (3.0 - 2.0 * u)

        cmd_left_q = (1.0 - alpha) * self._start_left_q + alpha * self._target_left_q
        cmd_right_q = (1.0 - alpha) * self._start_right_q + alpha * self._target_right_q
        cmd_left_g = (1.0 - alpha) * self._start_left_g + alpha * self._target_left_g
        cmd_right_g = (1.0 - alpha) * self._start_right_g + alpha * self._target_right_g

        if self._wp_step >= wp_item.duration_steps:
            self._wp_idx += 1
            self._wp_step = 0
            if self._wp_idx >= len(self._waypoints):
                self._done = True
                self._phase_name = "DONE"
            else:
                next_name = self._waypoints[self._wp_idx].name
                if next_name == "PLACE_APPROACH":
                    self._compensate_in_hand_offset(snapshot)
                elif next_name == "PLACE_ALIGN_DESCEND":
                    self._servo_hover_alignment(snapshot)
                self._start_left_q = self._target_left_q.copy()
                self._start_right_q = self._target_right_q.copy()
                self._start_left_g = self._target_left_g
                self._start_right_g = self._target_right_g
                self._solve_waypoint_targets(self._waypoints[self._wp_idx])

        return DualArmCommand(
            left_arm_q=tuple(float(v) for v in cmd_left_q),  # type: ignore[arg-type]
            left_gripper_width=float(np.clip(cmd_left_g, 0.0, 0.04)),
            right_arm_q=tuple(float(v) for v in cmd_right_q),  # type: ignore[arg-type]
            right_gripper_width=float(np.clip(cmd_right_g, 0.0, 0.04)),
        )


def make_policy(policy_name: str, kinematics: FR3Kinematics | None = None) -> DualFR3OraclePolicy:
    """Construct a named oracle or scripted failure-mode controller."""
    by_name = {mode.value: mode for mode in FailureMode}
    if policy_name not in by_name:
        raise KeyError(f"Unknown policy {policy_name!r}. Valid options: {sorted(by_name)}")
    return DualFR3OraclePolicy(failure_mode=by_name[policy_name], kinematics=kinematics)
