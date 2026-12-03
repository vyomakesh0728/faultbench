"""Real Gigabyte NVIDIA GA102 / RTX GPU PCB assembly OpenUSD (.usda) generator.

Uses the real Sketchfab CC-BY 4.0 bare GPU PCB 3D CAD model
(``0eeef36c440f44f586501532dd61bba0`` by ``damongraphics``, Gigabyte RTX 3090 /
NVIDIA GA102-300-A1 PCB with 12x Micron ``MT61K256M32JE-19G`` GDDR6X modules,
real VRM chokes, solid polymer capacitors, PCIe x16 edge connector, rear I/O
bracket, and dual 8-pin power headers) for visual geometry, paired with exact
datum-aligned hidden collision geometry measured directly from the real CAD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from faultbench_assets.hardware.import_rtx_pcb_usd import (
    RAW_USDZ_PATH,
    export_real_rtx_pcb_meshes,
)
from faultbench_assets.usd_writer import (
    PhysicsMaterialSpec,
    VisualMaterialSpec,
    add_box_prim,
    create_stage,
    define_physics_material,
    define_visual_material,
    save_stage,
)

# Real hardware product IDs & CAD provenance
GPU_PCB_PRODUCT_ID = "GV-N3090-GA102-PCB"
GPU_PCB_SKETCHFAB_UID = "0eeef36c440f44f586501532dd61bba0"
VRAM_IC_PRODUCT_ID = "MT61K256M32JE-19G"
GPU_DIE_PRODUCT_ID = "GA102-300-A1"


@dataclass(frozen=True)
class VramBankGeometry:
    """Geometry and local PCB pose of one real GDDR6X VRAM bank landing site."""

    site_id: str
    local_xy: tuple[float, float]
    yaw_rad: float
    product_id: str = VRAM_IC_PRODUCT_ID
    footprint_xy: tuple[float, float] = (0.024, 0.022)  # nominal thermal pad landing target [m]
    pedestal_xy: tuple[float, float] = (0.022, 0.012)   # hidden datum-aligned collision rail [m]
    pedestal_height: float = 0.00059  # exact real GDDR6X top above PCB (9.26 - 8.67 mm) [m]


@dataclass(frozen=True)
class GpuPcbLayoutSpec:
    """Authoritative geometric dimensions derived from Sketchfab 0eeef36c440f44f586501532dd61bba0 [m]."""

    fixture_size: tuple[float, float, float] = (0.256, 0.130, 0.024)
    pcb_size: tuple[float, float, float] = (0.2477, 0.1139, 0.00122)  # real 247.7 x 113.9 x 1.22 mm PCB
    die_size: tuple[float, float, float] = (0.0251, 0.0285, 0.00114)  # exact GA102-300-A1 die (Fracture_48)
    vrm_bank_size: tuple[float, float, float] = (0.014, 0.088, 0.0055)
    vrm_bank_x_offset: float = 0.072
    vram_banks: tuple[VramBankGeometry, ...] = (
        VramBankGeometry("vram_west", (-0.0390, 0.0000), 0.0),
        VramBankGeometry("vram_east", (0.0390, 0.0000), 0.0),
        VramBankGeometry("vram_north", (0.0000, 0.0392), math.pi / 2.0),
        VramBankGeometry("vram_south", (0.0103, -0.0388), math.pi / 2.0),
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
    """Generate the real Gigabyte RTX 3090 / GA102 GPU PCB OpenUSD assembly."""
    stage, root_xf = create_stage(output_path, "GpuPcbAssembly")
    root = "/GpuPcbAssembly"
    root_xf.GetPrim().SetCustomDataByKey("product_id", GPU_PCB_PRODUCT_ID)
    root_xf.GetPrim().SetCustomDataByKey("sketchfab_uid", GPU_PCB_SKETCHFAB_UID)
    root_xf.GetPrim().SetCustomDataByKey("vram_product_id", VRAM_IC_PRODUCT_ID)
    root_xf.GetPrim().SetCustomDataByKey("gpu_die_product_id", GPU_DIE_PRODUCT_ID)

    # Physics materials
    phys_pcb = define_physics_material(
        stage, root, PhysicsMaterialSpec("PcbStaticMat", static_friction=0.85, dynamic_friction=0.75)
    )
    phys_vram = define_physics_material(
        stage, root, PhysicsMaterialSpec("VramEpoxyMat", static_friction=1.35, dynamic_friction=1.20)
    )

    # Sleek anodized aluminum ESD repair cradle supporting the real PCB at z = fixture_size[2]
    mat_fixture = define_visual_material(
        stage, root, VisualMaterialSpec("AnodizedFixture", (0.14, 0.15, 0.17), roughness=0.40, metallic=0.70)
    )
    fx, fy, fz = spec.fixture_size
    # Keep fixture collider 2.4 mm below vram_top_z so FR3 finger tips have clean edge clearance
    fixture_col_h = max(0.004, spec.vram_top_z - 0.0028)
    add_box_prim(
        stage,
        f"{root}/FixtureBase",
        size_xyz=(fx, fy, fixture_col_h),
        center_xyz=(0.0, 0.0, 0.5 * fixture_col_h),
        collider=True,
        visual_mat=mat_fixture,
        physics_mat=phys_pcb,
    )

    # Embed real Sketchfab Gigabyte RTX 3090 / GA102 PCB visual meshes (exact Z-up meters)
    export_real_rtx_pcb_meshes(
        stage=stage,
        root_path=root,
        tex_out_dir=output_path.parent / "textures_real",
        pcb_bottom_z_m=fz,
        usdz_path=RAW_USDZ_PATH,
    )

    # Hidden datum-aligned physics colliders matching the real CAD surfaces:
    # 1. Recessed PCB substrate collider (top 2.6 mm below vram_top_z for FR3 jaw clearance)
    px, py, pz = spec.pcb_size
    pcb_col_top = spec.vram_top_z - 0.0026
    add_box_prim(
        stage,
        f"{root}/PcbSubstrate",
        size_xyz=(px, py, 0.0020),
        center_xyz=(0.0, 0.0, pcb_col_top - 0.0010),
        collider=True,
        visible=False,
        physics_mat=phys_pcb,
    )

    # 2. Fragile GPU silicon die keep-out collider (GA102-300-A1 at (0, 0))
    dx, dy, dz = spec.die_size
    die_col_h = max(0.0020, dz)
    add_box_prim(
        stage,
        f"{root}/GpuDie",
        size_xyz=(dx, dy, die_col_h),
        center_xyz=(0.0, 0.0, spec.die_top_z - 0.5 * die_col_h),
        collider=True,
        visible=False,
        physics_mat=phys_pcb,
    )

    # 3. Four exact datum-aligned hidden GDDR6X landing colliders (top flush at vram_top_z)
    for bank in spec.vram_banks:
        bx, by = bank.local_xy
        ped_x, ped_y = bank.pedestal_xy
        rail_h = 0.0030
        add_box_prim(
            stage,
            f"{root}/{bank.site_id}",
            size_xyz=(ped_x, ped_y, rail_h),
            center_xyz=(bx, by, spec.vram_top_z - 0.5 * rail_h),
            yaw_rad=bank.yaw_rad,
            collider=True,
            visible=False,
            physics_mat=phys_vram,
        )

    # 4. West & East VRM choke/capacitor keep-out colliders
    vx, vy, vz = spec.vrm_bank_size
    for vname, sign in (("VrmBankWest", -1.0), ("VrmBankEast", 1.0)):
        cx = sign * spec.vrm_bank_x_offset
        add_box_prim(
            stage,
            f"{root}/{vname}",
            size_xyz=(vx, vy, vz),
            center_xyz=(cx, 0.0, spec.pcb_top_z + 0.5 * vz),
            collider=True,
            visible=False,
            physics_mat=phys_pcb,
        )

    return save_stage(stage)
