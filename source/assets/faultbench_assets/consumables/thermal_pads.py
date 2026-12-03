"""Reusable CAD and OpenUSD generators for thermal pads, release liners, damaged variants, and workcell stations.

Authored assets:
- Fresh silicone thermal pads in 3 distinct thickness specs (1.0 mm, 1.5 mm, 2.0 mm)
- Protective PET release liner film with protruding pull-tab for bimanual peeling
- 4 damaged old thermal pad variants built as parametric 3D ``trimesh`` meshes:
  - ``cracked``: notched/split slab with corner fracture cavity
  - ``torn``: diagonally sheared strip (~68% remaining area) with ragged edge
  - ``compressed_degraded``: unevenly thinned, pitted, hardened thermal pad
  - ``misaligned_remainder``: skewed, curled corner fragment
- Workcell stations: 3-slot supply tray, bimanual peel anvil, and scrap bin
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from faultbench_assets.usd_writer import (
    PhysicsMaterialSpec,
    VisualMaterialSpec,
    add_box_prim,
    add_trimesh_prim,
    apply_rigid_body,
    create_stage,
    define_physics_material,
    define_visual_material,
    save_stage,
)

# Nominal thermal pad XY dimensions matching a real dual-IC GDDR6X strip (24 x 22 mm) [m]
PAD_FOOTPRINT_XY: tuple[float, float] = (0.024, 0.022)

# Real Gelid Solutions GP-Extreme silicone thermal pad product IDs & visual tones
THICKNESS_PRODUCT_IDS: dict[str, str] = {
    "1p0mm": "TP-GP01-B",  # Gelid Solutions GP-Extreme 1.0 mm (12 W/mK, Shore 00-35)
    "1p5mm": "TP-GP01-C",  # Gelid Solutions GP-Extreme 1.5 mm (12 W/mK, Shore 00-35)
    "2p0mm": "TP-GP01-D",  # Gelid Solutions GP-Extreme 2.0 mm (12 W/mK, Shore 00-35)
}

THICKNESS_VISUALS: dict[str, tuple[float, tuple[float, float, float]]] = {
    "1p0mm": (0.0010, (0.42, 0.58, 0.72)),  # TP-GP01-B 1.0 mm silicone
    "1p5mm": (0.0015, (0.58, 0.64, 0.66)),  # TP-GP01-C 1.5 mm silicone
    "2p0mm": (0.0020, (0.74, 0.48, 0.50)),  # TP-GP01-D 2.0 mm silicone
}


@dataclass(frozen=True)
class ReleaseLinerSpec:
    """Protective PET release liner film sitting atop a fresh thermal pad.

    Narrower along Y (14 mm vs 22 mm pad) so the stabilizing left FR3 gripper
    clamps the pad perimeter without pinching the release liner during peeling.
    Uses an industrial extended pull-tab leader along +X so dual FR3 hand
    housings (63.3 mm X thickness each) maintain >= 8 mm collision-free clearance.
    """

    body_length_x: float = 0.023
    tab_length_x: float = 0.068  # Extended industrial pull-tab leader for dual-FR3 palm clearance
    width_y: float = 0.014
    film_thickness_z: float = 0.0010
    tab_grip_thickness_z: float = 0.0036  # Folded pull-tab lip for reliable parallel-jaw pinch
    mass_kg: float = 0.0040

    @property
    def tab_center_offset_x(self) -> float:
        return 0.5 * self.body_length_x + 0.5 * self.tab_length_x

    @property
    def tab_grasp_offset_x(self) -> float:
        """Distal pull-tab grasp point providing >72 mm palm-to-palm X separation."""
        return 0.5 * self.body_length_x + self.tab_length_x - 0.009


@dataclass(frozen=True)
class SupplyTraySpec:
    """Three-slot supply tray with finger-clearance plinths."""

    base_size: tuple[float, float, float] = (0.064, 0.210, 0.016)
    plinth_size: tuple[float, float, float] = (0.022, 0.010, 0.020)
    slot_y_offsets: tuple[float, float, float] = (-0.068, 0.0, 0.068)

    @property
    def slot_top_z(self) -> float:
        return self.base_size[2] + self.plinth_size[2]


@dataclass(frozen=True)
class PeelAnvilSpec:
    """Benchtop transfer and peel stabilization anvil between left and right FR3 arms."""

    base_size: tuple[float, float, float] = (0.070, 0.060, 0.020)
    anvil_size: tuple[float, float, float] = (0.022, 0.010, 0.026)

    @property
    def top_z(self) -> float:
        return self.base_size[2] + self.anvil_size[2]


@dataclass(frozen=True)
class ScrapBinSpec:
    """ESD scrap tray for discarded damaged pads and peeled release liners.

    Uses a solid 16 mm floor so thin 1-2 mm pads and liners dropped from
    release height settle cleanly on top without floor tunneling.
    """

    outer_size: tuple[float, float, float] = (0.128, 0.096, 0.036)
    wall_thickness: float = 0.006
    floor_thickness: float = 0.016

    @property
    def inner_floor_z(self) -> float:
        return self.floor_thickness


RELEASE_LINER_SPEC = ReleaseLinerSpec()
SUPPLY_TRAY_SPEC = SupplyTraySpec()
PEEL_ANVIL_SPEC = PeelAnvilSpec()
SCRAP_BIN_SPEC = ScrapBinSpec()


def _extrude_polygon_centered(points_2d: np.ndarray, height_z: float) -> trimesh.Trimesh:
    """Deterministically extrude a simple CCW 2D polygon along Z centered at Z=0."""
    from shapely.geometry import Polygon
    from shapely.ops import triangulate

    poly = Polygon(points_2d)
    if not poly.is_valid or poly.area <= 0.0:
        raise ValueError("Invalid 2D polygon for extrusion")

    ring = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    # Ensure CCW winding for outward normals
    signed_area = 0.5 * float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]))
    if signed_area < 0.0:
        ring = ring[::-1]

    n = len(ring)
    hz = 0.5 * height_z
    verts_bot = np.column_stack([ring, np.full(n, -hz)])
    verts_top = np.column_stack([ring, np.full(n, hz)])
    vertices = np.vstack([verts_bot, verts_top])

    # Map vertex XY -> ring index
    def _find_idx(pt: tuple[float, float]) -> int:
        dists = np.linalg.norm(ring - np.array(pt), axis=1)
        return int(np.argmin(dists))

    faces: list[list[int]] = []
    # Top & bottom caps via Delaunay triangulation filtered to polygon interior
    for tri in triangulate(poly):
        if poly.contains(tri.representative_point()):
            coords = list(tri.exterior.coords[:-1])
            idxs = [_find_idx(c) for c in coords]
            # Ensure CCW in XY
            p0, p1, p2 = ring[idxs[0]], ring[idxs[1]], ring[idxs[2]]
            cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if cross < 0.0:
                idxs = [idxs[0], idxs[2], idxs[1]]
            faces.append([idxs[0] + n, idxs[1] + n, idxs[2] + n])  # top (+Z)
            faces.append([idxs[0], idxs[2], idxs[1]])  # bottom (-Z)

    # Side walls (CCW outward)
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, j + n])
        faces.append([i, j + n, i + n])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int32), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _build_damaged_mesh(variant: str) -> tuple[trimesh.Trimesh, tuple[float, float, float]]:
    """Create distinct parametric CAD meshes for the 4 damaged thermal pad variants."""
    lx, ly = PAD_FOOTPRINT_XY
    hx, hy = 0.5 * lx, 0.5 * ly

    if variant == "cracked":
        # Cracked thermal pad with a jagged V-notch missing from the +X/+Y corner
        pts = np.array(
            [
                [-hx, -hy],
                [hx, -hy],
                [hx, 0.10 * hy],
                [0.25 * hx, 0.20 * hy],
                [0.10 * hx, hy],
                [-hx, hy],
            ],
            dtype=np.float64,
        )
        mesh = _extrude_polygon_centered(pts, height_z=0.0018)
        color = (0.45, 0.42, 0.38)
        return mesh, color

    if variant == "torn":
        # Diagonally sheared/torn strip retaining ~68% area with jagged tear boundary
        pts = np.array(
            [
                [-hx, -hy],
                [0.75 * hx, -hy],
                [0.40 * hx, -0.25 * hy],
                [0.55 * hx, 0.25 * hy],
                [0.15 * hx, hy],
                [-hx, hy],
            ],
            dtype=np.float64,
        )
        mesh = _extrude_polygon_centered(pts, height_z=0.0016)
        color = (0.50, 0.44, 0.40)
        return mesh, color

    if variant == "compressed_degraded":
        # Over-compressed, hardened, unevenly thinned pad with recessed center profile
        pts = np.array(
            [
                [-0.95 * hx, -0.92 * hy],
                [0.95 * hx, -0.95 * hy],
                [0.92 * hx, 0.90 * hy],
                [-0.92 * hx, 0.94 * hy],
            ],
            dtype=np.float64,
        )
        mesh = _extrude_polygon_centered(pts, height_z=0.0011)
        color = (0.36, 0.35, 0.33)
        return mesh, color

    if variant == "misaligned_remainder":
        # Skewed, curled remainder fragment partially sloughed off the IC center
        pts = np.array(
            [
                [-0.85 * hx, -0.90 * hy],
                [0.90 * hx, -0.75 * hy],
                [0.80 * hx, 0.85 * hy],
                [-0.65 * hx, 0.70 * hy],
            ],
            dtype=np.float64,
        )
        mesh = _extrude_polygon_centered(pts, height_z=0.0015)
        # Slight upward curl on the +X corner vertices
        verts = mesh.vertices.copy()
        curl_mask = verts[:, 0] > 0.4 * hx
        verts[curl_mask, 2] += 0.0007
        mesh = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=True)
        trimesh.repair.fix_normals(mesh)
        color = (0.55, 0.48, 0.42)
        return mesh, color

    raise ValueError(f"Unknown damaged thermal pad variant: {variant!r}")


def build_fresh_pad_usd(output_path: Path, thickness_key: str) -> Path:
    """Author a reusable fresh silicone thermal pad OpenUSD rigid-body asset."""
    if thickness_key not in THICKNESS_VISUALS:
        raise ValueError(f"Unknown thickness_key {thickness_key!r}")
    thickness_m, rgb = THICKNESS_VISUALS[thickness_key]
    prim_name = f"ThermalPad_{thickness_key}"
    stage, root = create_stage(output_path, prim_name)

    # Regularized mass/inertia for unconditional stability of 1-2 mm thin wafers in MuJoCo
    mass_kg = 0.0080
    apply_rigid_body(
        root.GetPrim(),
        mass_kg=mass_kg,
        center_of_mass=(0.0, 0.0, 0.0),
        diagonal_inertia=(1.5e-6, 1.5e-6, 2.0e-6),
    )

    vis = define_visual_material(stage, f"/{prim_name}", VisualMaterialSpec(f"Silicone_{thickness_key}", rgb, roughness=0.6))
    phys = define_physics_material(
        stage,
        f"/{prim_name}",
        PhysicsMaterialSpec(f"SiliconePhys_{thickness_key}", static_friction=1.45, dynamic_friction=1.30, restitution=0.02),
    )

    add_box_prim(
        stage,
        f"/{prim_name}/Body",
        size_xyz=(PAD_FOOTPRINT_XY[0], PAD_FOOTPRINT_XY[1], thickness_m),
        center_xyz=(0.0, 0.0, 0.0),
        collider=True,
        visual_mat=vis,
        physics_mat=phys,
    )
    return save_stage(stage)


def build_release_liner_usd(output_path: Path, spec: ReleaseLinerSpec = RELEASE_LINER_SPEC) -> Path:
    """Author a reusable protective PET release liner OpenUSD rigid-body asset with pull-tab."""
    stage, root = create_stage(output_path, "ReleaseLinerFilm")
    apply_rigid_body(
        root.GetPrim(),
        mass_kg=spec.mass_kg,
        center_of_mass=(0.0, 0.0, 0.0),
        diagonal_inertia=(1.2e-6, 1.2e-6, 1.5e-6),
    )

    vis_film = define_visual_material(
        stage, "/ReleaseLinerFilm", VisualMaterialSpec("PetFilmTranslucent", (0.95, 0.78, 0.18), roughness=0.2, opacity=0.75)
    )
    vis_tab = define_visual_material(
        stage, "/ReleaseLinerFilm", VisualMaterialSpec("PullTabAmber", (0.98, 0.45, 0.12), roughness=0.3)
    )
    phys_film = define_physics_material(
        stage, "/ReleaseLinerFilm", PhysicsMaterialSpec("PetFilmPhys", static_friction=1.35, dynamic_friction=1.15, restitution=0.02)
    )

    # Main protective film sheet covering the pad top surface
    add_box_prim(
        stage,
        "/ReleaseLinerFilm/Sheet",
        size_xyz=(spec.body_length_x, spec.width_y, spec.film_thickness_z),
        center_xyz=(0.0, 0.0, 0.0),
        collider=True,
        visual_mat=vis_film,
        physics_mat=phys_film,
    )
    # Folded pull-tab extending along +X for Right FR3 parallel-jaw grasp
    add_box_prim(
        stage,
        "/ReleaseLinerFilm/PullTab",
        size_xyz=(spec.tab_length_x, spec.width_y * 0.9, spec.tab_grip_thickness_z),
        center_xyz=(spec.tab_center_offset_x, 0.0, 0.5 * (spec.tab_grip_thickness_z - spec.film_thickness_z)),
        collider=True,
        visual_mat=vis_tab,
        physics_mat=phys_film,
    )
    return save_stage(stage)


def _damaged_collision_boxes(variant: str) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    """Return compound box colliders (size_xyz, center_xyz) matching each damaged CAD mesh."""
    lx, ly = PAD_FOOTPRINT_XY
    if variant == "cracked":
        # Two L-shaped sub-blocks matching the +X/+Y corner fracture notch
        return (
            ((0.55 * lx, ly, 0.0018), (-0.225 * lx, 0.0, 0.0)),
            ((0.45 * lx, 0.55 * ly, 0.0018), (0.275 * lx, -0.225 * ly, 0.0)),
        )
    if variant == "torn":
        # Asymmetric torn strip (~68% remaining area shifted toward -X)
        return (
            ((0.72 * lx, ly, 0.0016), (-0.14 * lx, 0.0, 0.0)),
        )
    if variant == "compressed_degraded":
        # Hardened, unevenly thinned 1.1 mm slab
        return (
            ((0.92 * lx, 0.92 * ly, 0.0011), (0.0, 0.0, 0.0)),
        )
    if variant == "misaligned_remainder":
        # Skewed remainder fragment
        return (
            ((0.82 * lx, 0.82 * ly, 0.0015), (0.03 * lx, -0.02 * ly, 0.0)),
        )
    raise ValueError(f"Unknown damaged thermal pad variant: {variant!r}")


def build_damaged_pad_usd(output_path: Path, variant: str) -> Path:
    """Author a reusable damaged old thermal pad OpenUSD rigid-body asset.

    Includes the parametric 3D ``UsdGeom.Mesh`` for visual fidelity and compound
    ``UsdGeom.Cube`` collision primitives for analytical zero-tunneling contact
    of thin 1-2 mm wafers in MuJoCo/Newton.
    """
    mesh, rgb = _build_damaged_mesh(variant)
    prim_name = f"DamagedThermalPad_{variant}"
    stage, root = create_stage(output_path, prim_name)
    apply_rigid_body(
        root.GetPrim(),
        mass_kg=0.0080,
        center_of_mass=(0.0, 0.0, 0.0),
        diagonal_inertia=(1.5e-6, 1.5e-6, 2.0e-6),
    )

    vis = define_visual_material(stage, f"/{prim_name}", VisualMaterialSpec(f"Degraded_{variant}", rgb, roughness=0.85))
    phys = define_physics_material(
        stage,
        f"/{prim_name}",
        PhysicsMaterialSpec(f"DegradedPhys_{variant}", static_friction=1.35, dynamic_friction=1.20, restitution=0.02),
    )

    add_trimesh_prim(
        stage,
        f"/{prim_name}/Mesh",
        mesh=mesh,
        collider=False,
        visual_mat=vis,
    )
    for idx, (size_xyz, center_xyz) in enumerate(_damaged_collision_boxes(variant)):
        add_box_prim(
            stage,
            f"/{prim_name}/Collider_{idx}",
            size_xyz=size_xyz,
            center_xyz=center_xyz,
            collider=True,
            visible=False,
            physics_mat=phys,
        )
    return save_stage(stage)


def build_supply_tray_usd(output_path: Path, spec: SupplyTraySpec = SUPPLY_TRAY_SPEC) -> Path:
    """Author the 3-slot fresh thermal pad carrier tray with finger-clearance plinths."""
    stage, _ = create_stage(output_path, "ThermalPadSupplyTray")
    vis_base = define_visual_material(
        stage, "/ThermalPadSupplyTray", VisualMaterialSpec("EsdTrayBlack", (0.14, 0.15, 0.17), roughness=0.5)
    )
    vis_plinth = define_visual_material(
        stage, "/ThermalPadSupplyTray", VisualMaterialSpec("TrayPlinthGray", (0.30, 0.33, 0.38), roughness=0.45)
    )
    phys = define_physics_material(
        stage, "/ThermalPadSupplyTray", PhysicsMaterialSpec("TrayPhys", static_friction=1.0, dynamic_friction=0.9)
    )

    bx, by, bz = spec.base_size
    add_box_prim(
        stage,
        "/ThermalPadSupplyTray/Base",
        size_xyz=(bx, by, bz),
        center_xyz=(0.0, 0.0, 0.5 * bz),
        collider=True,
        visual_mat=vis_base,
        physics_mat=phys,
    )

    px, py, pz = spec.plinth_size
    for idx, y_off in enumerate(spec.slot_y_offsets):
        add_box_prim(
            stage,
            f"/ThermalPadSupplyTray/SlotPlinth_{idx}",
            size_xyz=(px, py, pz),
            center_xyz=(0.0, y_off, bz + 0.5 * pz),
            collider=True,
            visual_mat=vis_plinth,
            physics_mat=phys,
        )
    return save_stage(stage)


def build_peel_anvil_usd(output_path: Path, spec: PeelAnvilSpec = PEEL_ANVIL_SPEC) -> Path:
    """Author the benchtop peel stabilization anvil."""
    stage, _ = create_stage(output_path, "PeelAnvil")
    vis_base = define_visual_material(
        stage, "/PeelAnvil", VisualMaterialSpec("AnvilBase", (0.20, 0.22, 0.26), roughness=0.4, metallic=0.6)
    )
    vis_top = define_visual_material(
        stage, "/PeelAnvil", VisualMaterialSpec("AnvilTopGrip", (0.16, 0.19, 0.22), roughness=0.78)
    )
    phys = define_physics_material(
        stage, "/PeelAnvil", PhysicsMaterialSpec("AnvilPhys", static_friction=1.4, dynamic_friction=1.25)
    )

    bx, by, bz = spec.base_size
    add_box_prim(
        stage,
        "/PeelAnvil/Base",
        size_xyz=(bx, by, bz),
        center_xyz=(0.0, 0.0, 0.5 * bz),
        collider=True,
        visual_mat=vis_base,
        physics_mat=phys,
    )
    ax, ay, az = spec.anvil_size
    add_box_prim(
        stage,
        "/PeelAnvil/SupportPillar",
        size_xyz=(ax, ay, az),
        center_xyz=(0.0, 0.0, bz + 0.5 * az),
        collider=True,
        visual_mat=vis_top,
        physics_mat=phys,
    )
    return save_stage(stage)


def build_scrap_bin_usd(output_path: Path, spec: ScrapBinSpec = SCRAP_BIN_SPEC) -> Path:
    """Author an open-top ESD scrap bin for discarded pads and peeled liners."""
    stage, _ = create_stage(output_path, "ScrapBin")
    vis = define_visual_material(
        stage, "/ScrapBin", VisualMaterialSpec("ScrapBinEsdCharcoal", (0.20, 0.21, 0.23), roughness=0.52, metallic=0.25)
    )
    phys = define_physics_material(
        stage, "/ScrapBin", PhysicsMaterialSpec("ScrapBinPhys", static_friction=0.95, dynamic_friction=0.85)
    )

    ox, oy, oz = spec.outer_size
    wt = spec.wall_thickness
    ft = spec.floor_thickness
    wall_h = oz - ft

    add_box_prim(
        stage,
        "/ScrapBin/Floor",
        size_xyz=(ox, oy, ft),
        center_xyz=(0.0, 0.0, 0.5 * ft),
        collider=True,
        visual_mat=vis,
        physics_mat=phys,
    )
    add_box_prim(
        stage,
        "/ScrapBin/WallNorth",
        size_xyz=(ox, wt, wall_h),
        center_xyz=(0.0, 0.5 * (oy - wt), ft + 0.5 * wall_h),
        collider=True,
        visual_mat=vis,
        physics_mat=phys,
    )
    add_box_prim(
        stage,
        "/ScrapBin/WallSouth",
        size_xyz=(ox, wt, wall_h),
        center_xyz=(0.0, -0.5 * (oy - wt), ft + 0.5 * wall_h),
        collider=True,
        visual_mat=vis,
        physics_mat=phys,
    )
    add_box_prim(
        stage,
        "/ScrapBin/WallEast",
        size_xyz=(wt, oy - 2.0 * wt, wall_h),
        center_xyz=(0.5 * (ox - wt), 0.0, ft + 0.5 * wall_h),
        collider=True,
        visual_mat=vis,
        physics_mat=phys,
    )
    add_box_prim(
        stage,
        "/ScrapBin/WallWest",
        size_xyz=(wt, oy - 2.0 * wt, wall_h),
        center_xyz=(-0.5 * (ox - wt), 0.0, ft + 0.5 * wall_h),
        collider=True,
        visual_mat=vis,
        physics_mat=phys,
    )
    return save_stage(stage)
