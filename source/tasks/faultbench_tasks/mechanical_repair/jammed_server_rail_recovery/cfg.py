"""Configuration dataclasses for Task #11: Jammed Server Rail Recovery (Single-arm UR10e 6-DOF)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench.sim.ur10e import UR10E_DEFAULT_CFG, UR10eCfg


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
    """Nominal server rack station coordinates [m]."""

    rack_xy: tuple[float, float] = (0.14, 0.04)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations."""

    rack_xy_jitter_m: float = 0.010
    jam_pos_jitter_m: float = 0.012


@dataclass(frozen=True)
class RailPhysicsCfg:
    """Prismatic rail sled damping, jam stop, and friction parameters."""

    rail_limit_lower_m: float = -0.14
    rail_limit_upper_m: float = 0.16
    rail_init_q_m: float = -0.06
    jam_stop_stiffness_n_per_m: float = 1800.0
    jam_stop_damping_ns_per_m: float = 40.0
    jammed_friction_n: float = 32.0
    nominal_friction_n: float = 3.2
    clear_dist_m: float = 0.048


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for jammed server rail recovery."""

    min_travel_span_m: float = 0.18
    min_max_extension_m: float = 0.095
    max_min_retraction_m: float = -0.085
    max_rail_friction_n: float = 8.0
    max_structural_force_n: float = 120.0


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``mechanical_repair/jammed_server_rail_recovery``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    rail: RailPhysicsCfg = RailPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: UR10eCfg = UR10E_DEFAULT_CFG
    max_episode_steps: int = 540
