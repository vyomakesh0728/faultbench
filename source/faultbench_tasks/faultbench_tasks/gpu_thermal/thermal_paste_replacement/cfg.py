"""Configuration dataclasses for GPU thermal paste replacement (Task #1, P2)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg


@dataclass(frozen=True)
class SimCfg:
    """Newton SolverMuJoCo stepping parameters."""

    control_hz: float = 30.0
    substeps: int = 8
    use_mujoco_cpu: bool = True
    solver_iterations: int = 20
    ls_iterations: int = 50
    nconmax: int = 1024
    njmax: int = 2048

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def sim_dt(self) -> float:
        return self.control_dt / self.substeps


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for the single-arm FR3 thermal paste station [m]."""

    gpu_pcb_xy: tuple[float, float] = (0.040, 0.060)
    wipe_cradle_xy: tuple[float, float] = (-0.060, -0.155)
    syringe_cradle_xy: tuple[float, float] = (0.085, -0.155)
    cradle_height_m: float = 0.024


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    pcb_xy_jitter_m: float = 0.006
    pcb_yaw_jitter_rad: float = 0.05
    cradle_xy_jitter_m: float = 0.005


@dataclass(frozen=True)
class PastePhysicsCfg:
    """Spatial grid wiping and controlled syringe dispensing parameters."""

    grid_size: int = 6
    wipe_radius_m: float = 0.0165
    wipe_contact_height_m: float = 0.0065
    wipe_rate_per_step: float = 0.55
    dispense_radius_m: float = 0.0135
    dispense_min_height_m: float = 0.0005
    dispense_max_height_m: float = 0.014
    dispense_rate_mm_per_step: float = 0.019
    contamination_residue_threshold: float = 0.25


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for thermal paste replacement."""

    max_mean_residue_ratio: float = 0.08
    max_cell_residue_ratio: float = 0.22
    min_cell_thickness_mm: float = 0.08
    min_coverage_ratio: float = 0.85
    min_mean_thickness_mm: float = 0.12
    max_mean_thickness_mm: float = 0.30
    max_thickness_std_mm: float = 0.085
    max_spillover_ratio: float = 0.08
    max_die_contact_force_n: float = 15.0
    max_vrm_contact_force_n: float = 4.0
    min_wipe_contact_force_n: float = 0.05


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``gpu_thermal/thermal_paste_replacement``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    paste: PastePhysicsCfg = PastePhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    arm_mount: FR3ArmMountCfg = FR3ArmMountCfg(
        name="fr3",
        base_pos=(-0.46, 0.0, 0.0),
        base_yaw_rad=0.0,
        ready_arm_q=(0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785),
        ready_gripper_width=0.035,
    )
    robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 850
