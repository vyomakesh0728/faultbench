"""Scripted single-arm FR3 oracle and physics failure modes for Task #18."""

from __future__ import annotations

from enum import Enum

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import RobotCommand
from faultbench_tasks.networking.common import FR3Kinematics, SingleArmTrajectoryBuilder
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.domain import (
    SceneSnapshot,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.env import (
    OpticalFiberInspectionEnv,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.scene import (
    SCOPE_HALF_EXTENTS,
    SCOPE_LENS_TIP_LOCAL_Z,
)


class FailureMode(str, Enum):
    NONE = "oracle"
    WRONG_CLASSIFICATION = "wrong_classification"
    WRONG_PORT_LOCALIZATION = "wrong_port_localization"
    FERRULE_COLLISION = "ferrule_collision"
    OUT_OF_FOCUS_SCAN = "out_of_focus_scan"


class SingleFR3FiberInspectionOracle:
    """Deterministic IK-backed single-arm FR3 active-vision inspection oracle."""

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
        assert isinstance(env, OpticalFiberInspectionEnv)
        ep = env.episode
        tb = SingleArmTrajectoryBuilder(self._kin, env.cfg.arm_mount)

        dx, dy = ep.scope_dock_xy
        shz = SCOPE_HALF_EXTENTS[2]
        scope_center_z = ep.scope_dock_z + shz + 0.004
        # Grip upper barrel cleanly (TCP 10mm above scope center -> lens tip is 36mm below TCP)
        grip_offset_above_center = 0.010
        lens_below_tcp = grip_offset_above_center - SCOPE_LENS_TIP_LOCAL_Z  # 0.036 m

        open_g = 0.036
        scope_grip = 0.0085

        # Stage 1: Pick handheld optical inspection scope from dock
        tb.move_pose("PICK_SCOPE", (dx, dy, scope_center_z + 0.090), yaw_rad=0.0, steps=22, grip=open_g)
        tb.move_pose("PICK_SCOPE", (dx, dy, scope_center_z + grip_offset_above_center), yaw_rad=0.0, steps=16, grip=open_g)
        tb.set_gripper("PICK_SCOPE", scope_grip, steps=12)
        tb.move_pose("PICK_SCOPE", (dx, dy, scope_center_z + 0.095), yaw_rad=0.0, steps=16)

        # Stage 2: Active-vision scan across all 3 ceramic ferrule ports at optimal focal standoff
        standoff = env.cfg.optics.optimal_standoff_z_m
        if self._mode == FailureMode.OUT_OF_FOCUS_SCAN:
            standoff += 0.035  # Way too high above focal plane

        for port in ep.ports:
            px, py = port.world_xy
            scan_tcp_z = port.top_z + standoff + lens_below_tcp
            tb.move_pose("SCAN_FERRULES", (px, py, scan_tcp_z + 0.035), yaw_rad=0.0, steps=18)
            tb.move_pose("SCAN_FERRULES", (px, py, scan_tcp_z), yaw_rad=0.0, steps=14)
            tb.hold("SCAN_FERRULES", steps=8)

        # Optional collision fault: drive scope lens directly into ceramic ferrule
        if self._mode == FailureMode.FERRULE_COLLISION:
            dp = ep.defective_port()
            tb.move_pose("FERRULE_COLLISION", (dp.world_xy[0], dp.world_xy[1], dp.top_z + lens_below_tcp - 0.008), yaw_rad=0.0, steps=14)
            tb.hold("FERRULE_COLLISION", steps=8)
            tb.move_pose("FERRULE_COLLISION", (dp.world_xy[0], dp.world_xy[1], dp.top_z + lens_below_tcp + 0.050), yaw_rad=0.0, steps=14)

        # Stage 3: Move back to localized defective port (or clean port in fault mode) and trigger capture lock
        target_port = (
            ep.clean_port()
            if self._mode == FailureMode.WRONG_PORT_LOCALIZATION
            else ep.defective_port()
        )
        tpx, tpy = target_port.world_xy
        lock_tcp_z = target_port.top_z + standoff + lens_below_tcp
        tb.move_pose("LOCALIZE_DEFECT", (tpx, tpy, lock_tcp_z + 0.030), yaw_rad=0.0, steps=16)
        tb.move_pose("LOCALIZE_DEFECT", (tpx, tpy, lock_tcp_z), yaw_rad=0.0, steps=12)
        tb.hold("LOCALIZE_DEFECT", steps=8, tool_action=1.0)
        tb.move_pose("LOCALIZE_DEFECT", (tpx, tpy, lock_tcp_z + 0.055), yaw_rad=0.0, steps=14)

        # Stage 4: Press the matching (or wrong) defect-classification button on the diagnostic console
        btn = (
            ep.wrong_button()
            if self._mode == FailureMode.WRONG_CLASSIFICATION
            else ep.button_for_class(ep.defect_class)
        )
        bx, by = btn.world_xy
        press_tcp_z = btn.top_z + lens_below_tcp - 0.004
        tb.move_pose("CLASSIFY_DEFECT", (bx, by, press_tcp_z + 0.065), yaw_rad=0.0, steps=20)
        tb.move_pose("CLASSIFY_DEFECT", (bx, by, press_tcp_z), yaw_rad=0.0, steps=14)
        tb.hold("CLASSIFY_DEFECT", steps=8)
        tb.move_pose("COMPLETE", (bx, by, press_tcp_z + 0.085), yaw_rad=0.0, steps=16)
        tb.move_q("COMPLETE", env.cfg.arm_mount.ready_arm_q, steps=20)
        tb.hold("COMPLETE", steps=6)

        self._commands = tb.build_commands(arm_id=env.cfg.arm_mount.name)
        self._cursor = 0
        self._phase = "PICK_SCOPE"

    def act(self, snapshot: SceneSnapshot) -> RobotCommand:
        if self._cursor >= len(self._commands):
            self._phase = "COMPLETE"
            return self._commands[-1][1]
        phase, cmd = self._commands[self._cursor]
        self._phase = phase
        self._cursor += 1
        return cmd


def make_policy(name: str, kinematics: FR3Kinematics | None = None) -> SingleFR3FiberInspectionOracle:
    mode = FailureMode(name)
    return SingleFR3FiberInspectionOracle(failure_mode=mode, kinematics=kinematics)
