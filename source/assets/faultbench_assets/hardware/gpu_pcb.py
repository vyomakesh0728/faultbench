"""Reusable GPU PCB repair fixture CAD + OpenUSD (.usda) generator.

Models a high-end data-center / workstation GPU PCB mounted in an ESD-safe
aluminum repair fixture with recognizable electronics detail:
- Matte dark-green PCB substrate with gold PCIe x16 edge connector fingers
  and brushed steel rear I/O mounting bracket
- Central GPU BGA package substrate, brushed stainless die retention shim,
  mirror silicon die (fragile SensorContact keep-out), and 16 surrounding
  SMD MLCC decoupling capacitors
- Copper differential trace buses routing between the GPU package, VRAM banks,
  and VRM power stages
- Four symmetric dual-GDDR6X VRAM banks (8 individual epoxy BGA IC packages
  with Pin-1 dots and white silkscreen outlines) over inset finger-clearance
  support pedestals
- West and east VRM power-stage arrays with discrete ferrite R22 chokes and
  cylindrical solid-state polymer capacitors (backed by guide keep-out colliders)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from faultbench_assets.usd_writer import (
    PhysicsMaterialSpec,
    VisualMaterialSpec,
    add_box_prim,
    add_cylinder_prim,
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


def _rot2(x: float, y: float, yaw: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * x - s * y, s * x + c * y)


def build_gpu_pcb_usd(output_path: Path, spec: GpuPcbLayoutSpec = GPU_PCB_SPEC) -> Path:
    """Generate the high-fidelity reusable static GPU PCB + repair fixture OpenUSD asset."""
    stage, _ = create_stage(output_path, "GpuPcbAssembly")
    root = "/GpuPcbAssembly"

    # Visual materials
    mat_fixture = define_visual_material(
        stage, root, VisualMaterialSpec("AnodizedFixture", (0.18, 0.20, 0.23), roughness=0.35, metallic=0.75)
    )
    mat_rail = define_visual_material(
        stage, root, VisualMaterialSpec("MachinedRail", (0.62, 0.65, 0.69), roughness=0.25, metallic=0.90)
    )
    mat_pcb = define_visual_material(
        stage, root, VisualMaterialSpec("PcbSolderMask", (0.04, 0.22, 0.11), roughness=0.42, metallic=0.08)
    )
    mat_pkg_sub = define_visual_material(
        stage, root, VisualMaterialSpec("GpuPackageSubstrate", (0.03, 0.30, 0.17), roughness=0.35, metallic=0.12)
    )
    mat_shim = define_visual_material(
        stage, root, VisualMaterialSpec("DieRetentionShim", (0.74, 0.77, 0.80), roughness=0.20, metallic=0.95)
    )
    mat_die = define_visual_material(
        stage, root, VisualMaterialSpec("GpuSiliconDie", (0.12, 0.16, 0.28), roughness=0.08, metallic=0.95)
    )
    mat_vram = define_visual_material(
        stage, root, VisualMaterialSpec("VramEpoxyPackage", (0.09, 0.09, 0.11), roughness=0.52)
    )
    mat_vram_ped = define_visual_material(
        stage, root, VisualMaterialSpec("VramPedestalDark", (0.14, 0.15, 0.17), roughness=0.55)
    )
    mat_silk = define_visual_material(
        stage, root, VisualMaterialSpec("PcbSilkscreenWhite", (0.86, 0.88, 0.88), roughness=0.65)
    )
    mat_copper = define_visual_material(
        stage, root, VisualMaterialSpec("CopperTrace", (0.72, 0.48, 0.20), roughness=0.30, metallic=0.88)
    )
    mat_gold = define_visual_material(
        stage, root, VisualMaterialSpec("PcieGoldFinger", (0.88, 0.71, 0.22), roughness=0.22, metallic=0.95)
    )
    mat_smd_cap = define_visual_material(
        stage, root, VisualMaterialSpec("SmdMlccTan", (0.68, 0.50, 0.28), roughness=0.40, metallic=0.25)
    )
    mat_choke = define_visual_material(
        stage, root, VisualMaterialSpec("VrmFerriteChoke", (0.20, 0.21, 0.23), roughness=0.55, metallic=0.35)
    )
    mat_cap_can = define_visual_material(
        stage, root, VisualMaterialSpec("SolidCapAluminum", (0.78, 0.80, 0.83), roughness=0.20, metallic=0.92)
    )
    mat_cap_band = define_visual_material(
        stage, root, VisualMaterialSpec("SolidCapBandBlue", (0.15, 0.35, 0.72), roughness=0.35)
    )
    mat_clamp = define_visual_material(
        stage, root, VisualMaterialSpec("BrassClamp", (0.78, 0.63, 0.26), roughness=0.28, metallic=0.88)
    )

    # Physics materials
    phys_pcb = define_physics_material(
        stage, root, PhysicsMaterialSpec("PcbStaticMat", static_friction=0.85, dynamic_friction=0.75)
    )
    phys_vram = define_physics_material(
        stage, root, PhysicsMaterialSpec("VramEpoxyMat", static_friction=1.35, dynamic_friction=1.20)
    )

    # 1. Aluminum ESD repair fixture base + machined side rails
    fx, fy, fz = spec.fixture_size
    add_box_prim(
        stage,
        f"{root}/FixtureBase",
        size_xyz=(fx, fy, fz),
        center_xyz=(0.0, 0.0, 0.5 * fz),
        collider=True,
        visual_mat=mat_fixture,
        physics_mat=phys_pcb,
    )
    for rname, sy in (("FixtureRailNorth", 1.0), ("FixtureRailSouth", -1.0)):
        add_box_prim(
            stage,
            f"{root}/{rname}",
            size_xyz=(fx - 0.004, 0.006, 0.004),
            center_xyz=(0.0, sy * (0.5 * fy - 0.003), fz + 0.002),
            collider=False,
            visual_mat=mat_rail,
        )

    # 2. GPU PCB substrate + gold PCIe x16 edge connector + rear steel I/O bracket
    px, py, pz = spec.pcb_size
    pcb_center_z = fz + 0.5 * pz
    add_box_prim(
        stage,
        f"{root}/PcbSubstrate",
        size_xyz=(px, py, pz),
        center_xyz=(0.0, 0.0, pcb_center_z),
        collider=True,
        visual_mat=mat_pcb,
        physics_mat=phys_pcb,
    )
    # PCIe x16 edge connector tongue + 18 gold fingers along south (-Y) edge
    add_box_prim(
        stage,
        f"{root}/PcieConnectorTab",
        size_xyz=(0.088, 0.009, 0.0025),
        center_xyz=(-0.018, -0.5 * py - 0.0035, spec.pcb_top_z - 0.0014),
        collider=False,
        visual_mat=mat_pcb,
    )
    for fi in range(18):
        fx_pos = -0.058 + fi * 0.0047
        if fi == 3:  # PCIe keying notch gap
            continue
        add_box_prim(
            stage,
            f"{root}/PcieGoldFinger_{fi:02d}",
            size_xyz=(0.0026, 0.0075, 0.0004),
            center_xyz=(fx_pos, -0.5 * py - 0.0032, spec.pcb_top_z - 0.0001),
            collider=False,
            visual_mat=mat_gold,
        )
    # Rear steel I/O bracket flange on west (-X) PCB edge
    add_box_prim(
        stage,
        f"{root}/IoBracketFlange",
        size_xyz=(0.003, py - 0.014, 0.014),
        center_xyz=(-0.5 * px - 0.0015, 0.0, spec.pcb_top_z + 0.005),
        collider=False,
        visual_mat=mat_rail,
    )

    # 3. Four corner brass fixture clamps
    clamp_size = (0.012, 0.012, 0.008)
    for cname, sx, sy in (
        ("ClampNW", -1.0, 1.0),
        ("ClampNE", 1.0, 1.0),
        ("ClampSW", -1.0, -1.0),
        ("ClampSE", 1.0, -1.0),
    ):
        add_box_prim(
            stage,
            f"{root}/{cname}",
            size_xyz=clamp_size,
            center_xyz=(sx * (0.5 * px - 0.008), sy * (0.5 * py - 0.008), spec.pcb_top_z + 0.5 * clamp_size[2]),
            collider=True,
            visual_mat=mat_clamp,
            physics_mat=phys_pcb,
        )

    # 4. Central GPU Silicon Package: BGA substrate + metallic retention shim + silicon die + 16 MLCCs
    dx, dy, dz = spec.die_size
    add_box_prim(
        stage,
        f"{root}/GpuBgaSubstrate",
        size_xyz=(dx + 0.012, dy + 0.012, 0.004),
        center_xyz=(0.0, 0.0, spec.pcb_top_z + 0.002),
        collider=False,
        visual_mat=mat_pkg_sub,
    )
    # Metallic retention shim border around silicon die
    shim_w = 0.003
    shim_h = 0.009
    for sname, s_size, s_pos in (
        ("DieShimN", (dx + 0.008, shim_w, shim_h), (0.0, 0.5 * dy + 0.0025, spec.pcb_top_z + 0.004 + 0.5 * shim_h)),
        ("DieShimS", (dx + 0.008, shim_w, shim_h), (0.0, -0.5 * dy - 0.0025, spec.pcb_top_z + 0.004 + 0.5 * shim_h)),
        ("DieShimW", (shim_w, dy + 0.002, shim_h), (-0.5 * dx - 0.0025, 0.0, spec.pcb_top_z + 0.004 + 0.5 * shim_h)),
        ("DieShimE", (shim_w, dy + 0.002, shim_h), (0.5 * dx + 0.0025, 0.0, spec.pcb_top_z + 0.004 + 0.5 * shim_h)),
    ):
        add_box_prim(stage, f"{root}/{sname}", size_xyz=s_size, center_xyz=s_pos, collider=False, visual_mat=mat_shim)

    # Fragile GPU silicon die (active SensorContact keep-out collider + mirror visual)
    add_box_prim(
        stage,
        f"{root}/GpuDie",
        size_xyz=(dx, dy, dz),
        center_xyz=(0.0, 0.0, spec.pcb_top_z + 0.5 * dz),
        collider=True,
        visual_mat=mat_die,
        physics_mat=phys_pcb,
    )
    # 16 SMD MLCC decoupling capacitors ringing the GPU BGA substrate
    for ci in range(4):
        off = -0.015 + ci * 0.010
        for side_name, cx, cy in (
            (f"DieMlccN_{ci}", off, 0.0255),
            (f"DieMlccS_{ci}", off, -0.0255),
            (f"DieMlccW_{ci}", -0.0255, off),
            (f"DieMlccE_{ci}", 0.0255, off),
        ):
            add_box_prim(
                stage,
                f"{root}/{side_name}",
                size_xyz=(0.0032, 0.0018, 0.0014),
                center_xyz=(cx, cy, spec.pcb_top_z + 0.0007),
                collider=False,
                visual_mat=mat_smd_cap,
            )

    # 5. Copper differential trace buses routing GPU die -> VRAM banks -> VRM stages
    trace_z = spec.pcb_top_z + 0.0002
    for ti, y_off in enumerate((-0.008, -0.003, 0.003, 0.008)):
        add_box_prim(
            stage,
            f"{root}/TraceBusWest_{ti}",
            size_xyz=(0.036, 0.0010, 0.0003),
            center_xyz=(-0.036, y_off, trace_z),
            collider=False,
            visual_mat=mat_copper,
        )
        add_box_prim(
            stage,
            f"{root}/TraceBusEast_{ti}",
            size_xyz=(0.036, 0.0010, 0.0003),
            center_xyz=(0.036, y_off, trace_z),
            collider=False,
            visual_mat=mat_copper,
        )
    for ti, x_off in enumerate((-0.006, 0.0, 0.006)):
        add_box_prim(
            stage,
            f"{root}/TraceBusNorth_{ti}",
            size_xyz=(0.0010, 0.022, 0.0003),
            center_xyz=(x_off, 0.031, trace_z),
            collider=False,
            visual_mat=mat_copper,
        )
        add_box_prim(
            stage,
            f"{root}/TraceBusSouth_{ti}",
            size_xyz=(0.0010, 0.022, 0.0003),
            center_xyz=(x_off, -0.031, trace_z),
            collider=False,
            visual_mat=mat_copper,
        )

    # 6. Four raised dual-GDDR6X VRAM IC banks
    for bank in spec.vram_banks:
        bx, by = bank.local_xy
        ped_x, ped_y = bank.pedestal_xy
        # Inset collision support rail (preserves FR3 finger clearance & SensorContact target)
        add_box_prim(
            stage,
            f"{root}/{bank.site_id}",
            size_xyz=(ped_x, ped_y, bank.pedestal_height),
            center_xyz=(bx, by, spec.pcb_top_z + 0.5 * bank.pedestal_height),
            yaw_rad=bank.yaw_rad,
            collider=True,
            visual_mat=mat_vram_ped,
            physics_mat=phys_vram,
        )
        # Visual white silkscreen target rectangle on PCB
        add_box_prim(
            stage,
            f"{root}/{bank.site_id}_footprint_visual",
            size_xyz=(bank.footprint_xy[0] + 0.002, bank.footprint_xy[1] + 0.002, 0.0004),
            center_xyz=(bx, by, spec.pcb_top_z + 0.0002),
            yaw_rad=bank.yaw_rad,
            collider=False,
            visual_mat=mat_silk,
        )
        # Two recognizable GDDR6X BGA memory IC packages sitting flush at pedestal top (visual only)
        ic_h = 0.0024
        ic_z = spec.pcb_top_z + bank.pedestal_height - 0.5 * ic_h - 0.0001
        for chip_idx, local_dx in enumerate((-0.0078, 0.0078)):
            rx, ry = _rot2(local_dx, 0.0, bank.yaw_rad)
            add_box_prim(
                stage,
                f"{root}/{bank.site_id}_gddr6x_{chip_idx}",
                size_xyz=(0.0138, 0.0196, ic_h),
                center_xyz=(bx + rx, by + ry, ic_z),
                yaw_rad=bank.yaw_rad,
                collider=False,
                visual_mat=mat_vram,
            )
            # Pin-1 silver/white orientation dot on each GDDR6X chip corner
            px_off, py_off = _rot2(local_dx - 0.0046, -0.0072, bank.yaw_rad)
            add_box_prim(
                stage,
                f"{root}/{bank.site_id}_pin1_{chip_idx}",
                size_xyz=(0.0018, 0.0018, 0.0004),
                center_xyz=(bx + px_off, by + py_off, spec.pcb_top_z + bank.pedestal_height + 0.00005),
                yaw_rad=bank.yaw_rad,
                collider=False,
                visual_mat=mat_silk,
            )

    # 7. West & East VRM power stages: hidden guide keep-out collider + discrete chokes & solid caps
    vx, vy, vz = spec.vrm_bank_size
    for vname, sign in (("VrmBankWest", -1.0), ("VrmBankEast", 1.0)):
        cx = sign * spec.vrm_bank_x_offset
        # Exact keep-out physics collider (guide purpose so discrete VRM components render cleanly)
        add_box_prim(
            stage,
            f"{root}/{vname}",
            size_xyz=(vx, vy, vz),
            center_xyz=(cx, 0.0, spec.pcb_top_z + 0.5 * vz),
            collider=True,
            visible=False,
            physics_mat=phys_pcb,
        )
        # 5 discrete ferrite R22 SMD chokes + 5 cylindrical solid-state polymer capacitors per VRM bank
        for vi in range(5):
            y_pos = -0.036 + vi * 0.018
            choke_x = cx - sign * 0.0025
            cap_x = cx + sign * 0.0045
            add_box_prim(
                stage,
                f"{root}/{vname}_Choke_{vi}",
                size_xyz=(0.0085, 0.0095, 0.0085),
                center_xyz=(choke_x, y_pos, spec.pcb_top_z + 0.00425),
                collider=False,
                visual_mat=mat_choke,
            )
            add_cylinder_prim(
                stage,
                f"{root}/{vname}_CapCan_{vi}",
                radius=0.0036,
                height=0.012,
                center_xyz=(cap_x, y_pos, spec.pcb_top_z + 0.006),
                collider=False,
                visual_mat=mat_cap_can,
            )
            add_box_prim(
                stage,
                f"{root}/{vname}_CapStripe_{vi}",
                size_xyz=(0.0032, 0.0062, 0.0004),
                center_xyz=(cap_x, y_pos, spec.pcb_top_z + 0.0121),
                collider=False,
                visual_mat=mat_cap_band,
            )

    return save_stage(stage)
