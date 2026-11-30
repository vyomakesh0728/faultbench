"""Reusable GPU PCB repair fixture CAD + OpenUSD (.usda) generator.

Models a data-center / high-end GPU PCB mounted in an ESD-safe aluminum repair
fixture with:
- Central GPU die + stainless interposer package (fragile keep-out)
- Four symmetric GDDR6X VRAM bank IC pedestals around the die
- Two VRM inductor/capacitor keep-out banks on the PCB perimeter
- Corner mounting clamps

The assembly is authored as canonical Z-up metric OpenUSD with UsdPhysics
CollisionAPI + PhysicsMaterialAPI and UsdShade preview materials so it loads
directly into both Newton (``ModelBuilder.add_usd``) and Isaac Lab (``UsdFileCfg``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from faultbench_assets.usd_writer import (
    PhysicsMaterialSpec,
    VisualMaterialSpec,
    add_box_prim,
    create_stage,
    define_physics_material,
    define_visual_material,
    save_stage,
)


@dataclass(frozen=True)
class VramBankGeometry:
    """Geometry and local PCB pose of one dual-IC VRAM bank landing site."""

    site_id: str
    local_xy: tuple[float, float]
    yaw_rad: float
    footprint_xy: tuple[float, float] = (0.032, 0.022)  # nominal landing pad target [m]
    pedestal_xy: tuple[float, float] = (0.028, 0.012)  # inset support rail for finger clearance [m]
    pedestal_height: float = 0.016


@dataclass(frozen=True)
class GpuPcbLayoutSpec:
    """Authoritative geometric dimensions of the reusable GPU PCB assembly [m]."""

    fixture_size: tuple[float, float, float] = (0.240, 0.160, 0.026)
    pcb_size: tuple[float, float, float] = (0.220, 0.140, 0.004)
    die_size: tuple[float, float, float] = (0.036, 0.036, 0.014)
    vrm_bank_size: tuple[float, float, float] = (0.014, 0.088, 0.014)
    vrm_bank_x_offset: float = 0.095
    vram_banks: tuple[VramBankGeometry, ...] = (
        VramBankGeometry("vram_west", (-0.062, 0.000), 0.0),
        VramBankGeometry("vram_east", (0.062, 0.000), 0.0),
        VramBankGeometry("vram_north", (0.000, 0.050), math.pi / 2.0),
        VramBankGeometry("vram_south", (0.000, -0.050), math.pi / 2.0),
    )

    @property
    def pcb_top_z(self) -> float:
        return self.fixture_size[2] + self.pcb_size[2]

    @property
    def die_top_z(self) -> float:
        return self.pcb_top_z + self.die_size[2]

    @property
    def vram_top_z(self) -> float:
        return self.pcb_top_z + self.vram_banks[0].pedestal_height


GPU_PCB_SPEC = GpuPcbLayoutSpec()


def build_gpu_pcb_usd(output_path: Path, spec: GpuPcbLayoutSpec = GPU_PCB_SPEC) -> Path:
    """Generate the reusable static GPU PCB + repair fixture OpenUSD asset."""
    stage, _ = create_stage(output_path, "GpuPcbAssembly")

    mat_fixture = define_visual_material(
        stage, "/GpuPcbAssembly", VisualMaterialSpec("AnodizedFixture", (0.22, 0.24, 0.27), roughness=0.35, metallic=0.7)
    )
    mat_pcb = define_visual_material(
        stage, "/GpuPcbAssembly", VisualMaterialSpec("PcbSolderMask", (0.06, 0.28, 0.14), roughness=0.45, metallic=0.1)
    )
    mat_die = define_visual_material(
        stage, "/GpuPcbAssembly", VisualMaterialSpec("GpuSiliconDie", (0.14, 0.16, 0.22), roughness=0.12, metallic=0.9)
    )
    mat_vram = define_visual_material(
        stage, "/GpuPcbAssembly", VisualMaterialSpec("VramEpoxyPackage", (0.11, 0.11, 0.12), roughness=0.55)
    )
    mat_vrm = define_visual_material(
        stage, "/GpuPcbAssembly", VisualMaterialSpec("VrmChokeGray", (0.34, 0.34, 0.36), roughness=0.5, metallic=0.4)
    )
    mat_clamp = define_visual_material(
        stage, "/GpuPcbAssembly", VisualMaterialSpec("BrassClamp", (0.76, 0.62, 0.28), roughness=0.3, metallic=0.85)
    )

    phys_pcb = define_physics_material(
        stage, "/GpuPcbAssembly", PhysicsMaterialSpec("PcbStaticMat", static_friction=0.85, dynamic_friction=0.75)
    )
    phys_vram = define_physics_material(
        stage, "/GpuPcbAssembly", PhysicsMaterialSpec("VramEpoxyMat", static_friction=1.25, dynamic_friction=1.10)
    )

    # 1. Aluminum ESD repair fixture base
    fx, fy, fz = spec.fixture_size
    add_box_prim(
        stage,
        "/GpuPcbAssembly/FixtureBase",
        size_xyz=(fx, fy, fz),
        center_xyz=(0.0, 0.0, 0.5 * fz),
        collider=True,
        visual_mat=mat_fixture,
        physics_mat=phys_pcb,
    )

    # 2. GPU PCB substrate
    px, py, pz = spec.pcb_size
    pcb_center_z = fz + 0.5 * pz
    add_box_prim(
        stage,
        "/GpuPcbAssembly/PcbSubstrate",
        size_xyz=(px, py, pz),
        center_xyz=(0.0, 0.0, pcb_center_z),
        collider=True,
        visual_mat=mat_pcb,
        physics_mat=phys_pcb,
    )

    # 3. Four corner fixture clamps (visual + collision)
    clamp_size = (0.012, 0.012, 0.008)
    for cname, sx, sy in (
        ("ClampNW", -1.0, 1.0),
        ("ClampNE", 1.0, 1.0),
        ("ClampSW", -1.0, -1.0),
        ("ClampSE", 1.0, -1.0),
    ):
        add_box_prim(
            stage,
            f"/GpuPcbAssembly/{cname}",
            size_xyz=clamp_size,
            center_xyz=(sx * (0.5 * px - 0.008), sy * (0.5 * py - 0.008), spec.pcb_top_z + 0.5 * clamp_size[2]),
            collider=True,
            visual_mat=mat_clamp,
            physics_mat=phys_pcb,
        )

    # 4. Central GPU Silicon Die + Interposer (keep-out)
    dx, dy, dz = spec.die_size
    add_box_prim(
        stage,
        "/GpuPcbAssembly/GpuDie",
        size_xyz=(dx, dy, dz),
        center_xyz=(0.0, 0.0, spec.pcb_top_z + 0.5 * dz),
        collider=True,
        visual_mat=mat_die,
        physics_mat=phys_pcb,
    )

    # 5. Four raised VRAM IC bank pedestals (inset support width preserves FR3 finger clearance)
    for bank in spec.vram_banks:
        bx, by = bank.local_xy
        ped_x, ped_y = bank.pedestal_xy
        # Inset collision support rail + thin top landing plate
        add_box_prim(
            stage,
            f"/GpuPcbAssembly/{bank.site_id}",
            size_xyz=(ped_x, ped_y, bank.pedestal_height),
            center_xyz=(bx, by, spec.pcb_top_z + 0.5 * bank.pedestal_height),
            yaw_rad=bank.yaw_rad,
            collider=True,
            visual_mat=mat_vram,
            physics_mat=phys_vram,
        )
        # Visual-only silkscreen outline showing the full 32x22 mm IC footprint on the PCB
        add_box_prim(
            stage,
            f"/GpuPcbAssembly/{bank.site_id}_footprint_visual",
            size_xyz=(bank.footprint_xy[0], bank.footprint_xy[1], 0.0005),
            center_xyz=(bx, by, spec.pcb_top_z + 0.00025),
            yaw_rad=bank.yaw_rad,
            collider=False,
            visual_mat=mat_vram,
        )

    # 6. Left & right VRM power-stage keep-out banks
    vx, vy, vz = spec.vrm_bank_size
    for vname, sign in (("VrmBankWest", -1.0), ("VrmBankEast", 1.0)):
        add_box_prim(
            stage,
            f"/GpuPcbAssembly/{vname}",
            size_xyz=(vx, vy, vz),
            center_xyz=(sign * spec.vrm_bank_x_offset, 0.0, spec.pcb_top_z + 0.5 * vz),
            collider=True,
            visual_mat=mat_vrm,
            physics_mat=phys_pcb,
        )

    return save_stage(stage)
