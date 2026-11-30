"""Tests verifying OpenUSD asset validity, Isaac Lab compatibility, and Newton loading."""

from __future__ import annotations

import newton
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics

from faultbench_assets.catalog import (
    DAMAGED_PAD_VARIANTS,
    FRESH_PAD_THICKNESS_KEYS,
    build_all_assets,
    get_default_catalog,
)


def test_all_usd_assets_valid_openusd_and_isaac_lab_compatible() -> None:
    built = build_all_assets()
    catalog = get_default_catalog()
    assert len(built) == len(catalog.all_specs())

    for spec in catalog.all_specs():
        assert spec.path.exists(), f"Missing generated USD asset: {spec.path}"
        stage = Usd.Stage.Open(str(spec.path))
        assert stage is not None
        assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
        assert abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) < 1e-9

        default_prim = stage.GetDefaultPrim()
        assert default_prim.IsValid()
        assert default_prim.GetName() == spec.default_prim

        if spec.is_rigid_body:
            assert default_prim.HasAPI(UsdPhysics.RigidBodyAPI)
            assert default_prim.HasAPI(UsdPhysics.MassAPI)

        cfg = spec.isaac_lab_usd_cfg()
        assert cfg["usd_path"].endswith(".usda")
        assert cfg["prim_path"] == f"/{spec.default_prim}"


def test_damaged_variants_have_distinct_mesh_geometry() -> None:
    catalog = get_default_catalog()
    catalog.ensure_built()

    vertex_signatures: set[tuple[int, float]] = set()
    for variant in DAMAGED_PAD_VARIANTS:
        spec = catalog.get(f"damaged_pad_{variant}")
        stage = Usd.Stage.Open(str(spec.path))
        mesh_prim = stage.GetPrimAtPath(f"/{spec.default_prim}/Mesh")
        assert mesh_prim.IsValid()
        collider_prim = stage.GetPrimAtPath(f"/{spec.default_prim}/Collider_0")
        assert collider_prim.IsValid()
        assert collider_prim.HasAPI(UsdPhysics.CollisionAPI)
        points = UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get()
        assert len(points) >= 8
        z_span = round(max(p[2] for p in points) - min(p[2] for p in points), 6)
        vertex_signatures.add((len(points), z_span))

    assert len(vertex_signatures) == len(DAMAGED_PAD_VARIANTS)


def test_newton_imports_all_usd_assets_cleanly() -> None:
    catalog = get_default_catalog()
    catalog.ensure_built()

    builder = newton.ModelBuilder()
    for idx, spec in enumerate(catalog.all_specs()):
        builder.add_usd(str(spec.path), xform=wp.transform(wp.vec3(idx * 0.4, 0.0, 0.1), wp.quat_identity()))

    model = builder.finalize()
    expected_rigid_bodies = len(FRESH_PAD_THICKNESS_KEYS) + len(DAMAGED_PAD_VARIANTS) + 1  # +1 release liner
    assert model.body_count == expected_rigid_bodies
    assert model.shape_count >= 35
