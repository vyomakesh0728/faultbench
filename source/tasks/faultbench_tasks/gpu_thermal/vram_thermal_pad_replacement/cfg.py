"""Configuration dataclasses for the VRAM thermal pad replacement environment."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg


@dataclass(frozen=True)
class SimCfg:
    """Newton SolverMuJoCo stepping parameters."""

    control_hz: float = 30.0
    substeps: int = 8
    use_mujoco_cpu: bool = True
    solver_iterations: int = 20
    ls_iterations: int = 50
    nconmax: int = 2048
    njmax: int = 4096

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def sim_dt(self) -> float:
        return self.control_dt / self.substeps


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for the dual-arm repair stations [m]."""

    gpu_pcb_xy: tuple[float, float] = (0.000, 0.115)
    supply_tray_xy: tuple[float, float] = (-0.175, -0.155)
    peel_anvil_xy: tuple[float, float] = (0.000, -0.145)
    scrap_bin_xy: tuple[float, float] = (0.000, -0.275)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    pcb_xy_jitter_m: float = 0.006
    pcb_yaw_jitter_rad: float = 0.04
    tray_xy_jitter_m: float = 0.005
    damaged_pad_xy_jitter_m: float = 0.0015
    damaged_pad_yaw_jitter_rad: float = 0.06


@dataclass(frozen=True)
class PeelPhysicsCfg:
    """Per-segment cohesive peel-adhesion coupling for the 4-segment hinged PET liner.

    Gains are bounded inside the explicit-Euler stability envelope for
    ``sim_dt = 1/240 s`` and ``m_seg = 0.0015 kg``, ``I_seg = 1.5e-7 kg*m^2``.
    """

    adhesion_stiffness_n_per_m: float = 32.0
    adhesion_damping_ns_per_m: float = 0.22
    adhesion_rot_stiffness: float = 0.0004
    adhesion_rot_damping: float = 0.000012
    max_segment_adhesion_force_n: float = 0.45
    peel_start_sep_m: float = 0.005
    peel_release_sep_m: float = 0.024
    hinge_stiffness: float = 1.2e-3
    hinge_damping: float = 1.5e-4
    hinge_armature: float = 8.0e-6
    pad_compliance_ke: float = 15000.0
    pad_compliance_kd: float = 120.0
    pad_compliance_armature: float = 0.20


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for VRAM thermal pad replacement."""

    min_coverage_ratio: float = 0.82
    max_xy_error_m: float = 0.0035
    max_yaw_error_rad: float = 0.14  # ~8.0 deg
    max_tilt_rad: float = 0.087  # ~5.0 deg roll/pitch flatness
    max_z_seating_error_m: float = 0.0006  # < 1.0 mm min pad thickness (blocks hover & double-stack)
    max_keepout_overhang_ratio: float = 0.01
    min_damaged_pad_clearance_m: float = 0.060
    min_liner_separation_m: float = 0.050
    max_die_contact_force_n: float = 2.0
    max_vrm_contact_force_n: float = 4.0
    min_seating_force_n: float = 0.05
    max_safe_seating_force_n: float = 25.0


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``gpu_thermal/vram_thermal_pad_replacement``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    peel: PeelPhysicsCfg = PeelPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 900
