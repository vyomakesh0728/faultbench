"""OpenUSD authoring helpers producing Isaac Lab- and Newton-compatible .usda assets.

Every stage authored here conforms to:
- ``upAxis = "Z"``
- ``metersPerUnit = 1.0``
- Explicit ``defaultPrim``
- Standard ``UsdPhysics`` APIs (``RigidBodyAPI``, ``CollisionAPI``, ``MassAPI``,
  ``MeshCollisionAPI``, ``MaterialAPI``) and ``UsdShade`` preview materials.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


@dataclass(frozen=True)
class PhysicsMaterialSpec:
    """Physical surface properties authored via UsdPhysics.MaterialAPI."""

    name: str
    static_friction: float
    dynamic_friction: float
    restitution: float = 0.05


@dataclass(frozen=True)
class VisualMaterialSpec:
    """UsdPreviewSurface appearance authored via UsdShade.Material."""

    name: str
    rgb: tuple[float, float, float]
    roughness: float = 0.45
    metallic: float = 0.0
    opacity: float = 1.0


def create_stage(path: Path, default_prim_name: str) -> tuple[Usd.Stage, UsdGeom.Xform]:
    """Create a canonical Z-up metric OpenUSD ASCII stage with a root Xform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{default_prim_name}")
    stage.SetDefaultPrim(root.GetPrim())
    return stage, root


def define_visual_material(stage: Usd.Stage, root_path: str, spec: VisualMaterialSpec) -> UsdShade.Material:
    """Author a standard UsdPreviewSurface material under ``<root_path>/Looks/<name>``."""
    looks_path = f"{root_path}/Looks"
    UsdGeom.Scope.Define(stage, looks_path)
    mat_path = f"{looks_path}/{spec.name}"
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec.rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(spec.roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(spec.metallic))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(spec.opacity))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def define_physics_material(stage: Usd.Stage, root_path: str, spec: PhysicsMaterialSpec) -> UsdShade.Material:
    """Author a UsdPhysics.MaterialAPI prim under ``<root_path>/PhysicsMaterials/<name>``."""
    scope_path = f"{root_path}/PhysicsMaterials"
    UsdGeom.Scope.Define(stage, scope_path)
    mat_path = f"{scope_path}/{spec.name}"
    material = UsdShade.Material.Define(stage, mat_path)
    phys = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    phys.CreateStaticFrictionAttr(float(spec.static_friction))
    phys.CreateDynamicFrictionAttr(float(spec.dynamic_friction))
    phys.CreateRestitutionAttr(float(spec.restitution))
    return material


def bind_materials(
    prim: Usd.Prim,
    visual_mat: UsdShade.Material | None = None,
    physics_mat: UsdShade.Material | None = None,
) -> None:
    """Bind visual and physics materials to a geometry prim."""
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    if visual_mat is not None:
        binding.Bind(visual_mat)
    if physics_mat is not None:
        binding.Bind(physics_mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def apply_rigid_body(
    prim: Usd.Prim,
    mass_kg: float,
    kinematic: bool = False,
    center_of_mass: Sequence[float] | None = None,
    diagonal_inertia: Sequence[float] | None = None,
) -> None:
    """Apply UsdPhysics.RigidBodyAPI and MassAPI to a body prim."""
    rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    if kinematic:
        rb.CreateKinematicEnabledAttr(True)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(float(mass_kg))
    if center_of_mass is not None:
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*(float(v) for v in center_of_mass)))
    if diagonal_inertia is not None:
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(v) for v in diagonal_inertia)))


def add_box_prim(
    stage: Usd.Stage,
    path: str,
    size_xyz: Sequence[float],
    center_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
    collider: bool = True,
    visible: bool = True,
    visual_mat: UsdShade.Material | None = None,
    physics_mat: UsdShade.Material | None = None,
) -> UsdGeom.Cube:
    """Author an axis-aligned or yaw-rotated box prim using UsdGeom.Cube."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xformable = UsdGeom.Xformable(cube.GetPrim())
    cx, cy, cz = (float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))
    if cx != 0.0 or cy != 0.0 or cz != 0.0:
        xformable.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
    if abs(yaw_rad) > 1e-9:
        xformable.AddRotateZOp().Set(float(np.degrees(yaw_rad)))
    sx, sy, sz = (float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2]))
    xformable.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    if not visible:
        UsdGeom.Imageable(cube.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    bind_materials(cube.GetPrim(), visual_mat=visual_mat if visible else None, physics_mat=physics_mat)
    return cube


def add_cylinder_prim(
    stage: Usd.Stage,
    path: str,
    radius: float,
    height: float,
    center_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    collider: bool = False,
    visible: bool = True,
    visual_mat: UsdShade.Material | None = None,
    physics_mat: UsdShade.Material | None = None,
) -> UsdGeom.Cylinder:
    """Author a Z-aligned cylinder prim (e.g., solid-state VRM capacitors, standoffs)."""
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateAxisAttr(UsdGeom.Tokens.z)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cx, cy, cz = (float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))
    if cx != 0.0 or cy != 0.0 or cz != 0.0:
        UsdGeom.Xformable(cyl.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
    if not visible:
        UsdGeom.Imageable(cyl.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    bind_materials(cyl.GetPrim(), visual_mat=visual_mat if visible else None, physics_mat=physics_mat)
    return cyl


def add_trimesh_prim(
    stage: Usd.Stage,
    path: str,
    mesh: trimesh.Trimesh,
    center_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    collider: bool = True,
    approximation: str = "convexHull",
    visual_mat: UsdShade.Material | None = None,
    physics_mat: UsdShade.Material | None = None,
) -> UsdGeom.Mesh:
    """Author a UsdGeom.Mesh from a trimesh.Trimesh with UsdPhysics mesh collision."""
    usd_mesh = UsdGeom.Mesh.Define(stage, path)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    usd_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v.tolist()) for v in verts]))
    usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).tolist()))
    usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

    if len(verts) > 0:
        min_v = verts.min(axis=0).tolist()
        max_v = verts.max(axis=0).tolist()
        usd_mesh.CreateExtentAttr([Gf.Vec3f(*min_v), Gf.Vec3f(*max_v)])

    cx, cy, cz = (float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))
    if cx != 0.0 or cy != 0.0 or cz != 0.0:
        UsdGeom.Xformable(usd_mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))

    if collider:
        UsdPhysics.CollisionAPI.Apply(usd_mesh.GetPrim())
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(usd_mesh.GetPrim())
        mesh_col.CreateApproximationAttr(approximation)

    bind_materials(usd_mesh.GetPrim(), visual_mat=visual_mat, physics_mat=physics_mat)
    return usd_mesh


def save_stage(stage: Usd.Stage) -> Path:
    """Persist stage to disk and return its path."""
    stage.GetRootLayer().Save()
    return Path(stage.GetRootLayer().realPath)
