"""Convert the real Sketchfab Gigabyte NVIDIA RTX 3090/GA102 bare PCB USDZ into canonical OpenUSD.

Source asset:
- Name: PCB NVIDIA RTX 4090 Graphic Card (Gigabyte GA102-300-A1 / RTX 3090 bare PCB)
- Sketchfab Model ID: ``0eeef36c440f44f586501532dd61bba0``
- Author: ``damongraphics``
- License: Creative Commons Attribution 4.0 (CC-BY 4.0)

Performs:
1. Extracts embedded real PBR texture maps (albedo, metallic, roughness) into ``textures_real/``.
2. Converts raw Y-up millimeter coordinates into canonical Z-up meters, centering the real
   ``GA102-300-A1`` silicon GPU die at ``(x=0, y=0)`` with PCIe x16 edge along ``-Y`` and
   rear I/O bracket along ``-X``.
3. Preserves 100% original CAD triangles & UVs for all structural/hero parts (PCB slab,
   I/O bracket, GPU die + shim, all 12 GDDR6X chips, VRM chokes, solid capacitors, power
   headers, PCIe fingers), while compacting microscopic (<2.5 mm) over-subdivided SMD
   resistors/caps into exact 12-triangle oriented boxes in their original materials.
4. Groups meshes cleanly by material (~20 OpenUSD meshes, ~150k tris total) for fast
   loading in Newton/MuJoCo and standard OpenUSD viewers.
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

RAW_USDZ_PATH = (
    Path(__file__).resolve().parents[1]
    / "raw"
    / "sketchfab_0eeef36c440f44f586501532dd61bba0"
    / "rtx_pcb.usdz"
)

# Measured directly from raw USDZ (Y-up mm):
# GA102-300-A1 die center: X=-14.025 mm, Z=-0.110 mm; PCB bottom Y=7.450 mm, PCB top Y=8.670 mm
_DIE_CENTER_RAW_X_MM = -14.025
_DIE_CENTER_RAW_Z_MM = -0.110
_PCB_BOTTOM_RAW_Y_MM = 7.450


def _raw_yup_mm_to_zup_m(pts: np.ndarray, pcb_bottom_z_m: float) -> np.ndarray:
    """Transform raw Sketchfab Y-up mm points to canonical Z-up meters centered on GPU die."""
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = (pts[:, 0] - _DIE_CENTER_RAW_X_MM) * 0.001
    out[:, 1] = -(pts[:, 2] - _DIE_CENTER_RAW_Z_MM) * 0.001
    out[:, 2] = (pts[:, 1] - _PCB_BOTTOM_RAW_Y_MM) * 0.001 + pcb_bottom_z_m
    return out


def _triangulate_faces(fvc: np.ndarray, fvi: np.ndarray) -> np.ndarray:
    """Fan-triangulate polygon faces into an (N, 3) int32 array."""
    if len(fvc) == 0:
        return np.zeros((0, 3), dtype=np.int32)
    if np.all(fvc == 3):
        return fvi.reshape(-1, 3).astype(np.int32)
    tris: list[tuple[int, int, int]] = []
    idx = 0
    for c in fvc:
        c_int = int(c)
        v0 = int(fvi[idx])
        for k in range(1, c_int - 1):
            tris.append((v0, int(fvi[idx + k]), int(fvi[idx + k + 1])))
        idx += c_int
    return np.asarray(tris, dtype=np.int32)


def _box_mesh_from_aabb(pmin: np.ndarray, pmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight 8-vertex, 12-triangle box mesh for a microscopic SMD component."""
    x0, y0, z0 = pmin
    x1, y1, z1 = pmax
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [4, 5, 6], [4, 6, 7],
            [0, 2, 1], [0, 3, 2],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _extract_material_props(stage: Usd.Stage, mat_prim: Usd.Prim) -> dict[str, object]:
    """Read diffuseColor / roughness / metallic / texture filenames from a Sketchfab USDZ material."""
    props: dict[str, object] = {
        "rgb": (0.25, 0.25, 0.25),
        "roughness": 0.40,
        "metallic": 0.0,
        "albedo_tex": None,
        "rough_tex": None,
        "metal_tex": None,
    }
    if not mat_prim.IsValid():
        return props
    for sp in Usd.PrimRange(mat_prim):
        if not sp.IsA(UsdShade.Shader):
            continue
        sh = UsdShade.Shader(sp)
        sid = sh.GetIdAttr().Get()
        if sid == "UsdPreviewSurface":
            dc = sh.GetInput("diffuseColor").Get()
            if dc is not None:
                props["rgb"] = (float(dc[0]), float(dc[1]), float(dc[2]))
            rg = sh.GetInput("roughness").Get()
            if rg is not None:
                props["roughness"] = float(rg)
            mt = sh.GetInput("metallic").Get()
            if mt is not None:
                props["metallic"] = float(mt)
        elif sid == "UsdUVTexture":
            fattr = sh.GetInput("file").Get()
            if fattr is not None:
                fname = Path(str(fattr.path)).name
                low = fname.lower()
                if "basecolor" in low or "albedo" in low:
                    props["albedo_tex"] = fname
                elif "rough" in low:
                    props["rough_tex"] = fname
                elif "metal" in low:
                    props["metal_tex"] = fname
    return props


def export_real_rtx_pcb_meshes(
    stage: Usd.Stage,
    root_path: str,
    tex_out_dir: Path,
    pcb_bottom_z_m: float,
    usdz_path: Path = RAW_USDZ_PATH,
) -> dict[str, object]:
    """Author real Gigabyte RTX 3090/GA102 PCB visual meshes directly into ``stage``."""
    if not usdz_path.exists():
        raise FileNotFoundError(f"Real RTX PCB USDZ not found at {usdz_path}")

    # 1. Extract embedded real PBR textures into tex_out_dir
    tex_out_dir.mkdir(parents=True, exist_ok=True)
    extracted_tex: dict[str, str] = {}
    with zipfile.ZipFile(usdz_path) as zf:
        for entry in zf.namelist():
            if entry.lower().endswith((".jpg", ".jpeg", ".png")):
                fname = Path(entry).name
                dest = tex_out_dir / fname
                dest.write_bytes(zf.read(entry))
                extracted_tex[fname] = f"{tex_out_dir.name}/{fname}"

    src_stage = Usd.Stage.Open(str(usdz_path))
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())

    # 2. Collect and merge meshes by material
    mat_groups: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: {"verts": [], "faces": [], "uvs": [], "has_uv": [True]}
    )
    mat_props_map: dict[str, dict[str, object]] = {}

    kept_orig = 0
    compacted_smd = 0
    for p in src_stage.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts_attr = m.GetPointsAttr().Get()
        fvc_attr = m.GetFaceVertexCountsAttr().Get()
        fvi_attr = m.GetFaceVertexIndicesAttr().Get()
        if not pts_attr or not fvc_attr or not fvi_attr:
            continue

        pts_raw = np.asarray(pts_attr, dtype=np.float64)
        mat4 = np.asarray(xc.GetLocalToWorldTransform(p), dtype=np.float64)
        pts_h = np.hstack([pts_raw, np.ones((len(pts_raw), 1), dtype=np.float64)])
        wpts_raw = (pts_h @ mat4)[:, :3]
        wpts = _raw_yup_mm_to_zup_m(wpts_raw, pcb_bottom_z_m=pcb_bottom_z_m)

        # Resolve bound material directly via relationship (avoids USD MaterialBindingAPI warning spam)
        rel = p.GetRelationship("material:binding")
        targets = rel.GetTargets() if rel else []
        if targets:
            mprim = src_stage.GetPrimAtPath(targets[0])
            mname = mprim.GetName() if mprim.IsValid() else "DefaultMat"
        else:
            mprim = Usd.Prim()
            mname = "DefaultMat"
        if mname not in mat_props_map:
            mat_props_map[mname] = _extract_material_props(src_stage, mprim)

        pmin = wpts.min(axis=0)
        pmax = wpts.max(axis=0)
        extent_mm = float(np.max(pmax - pmin) * 1000.0)
        n_faces = len(fvc_attr)

        # Compact microscopic (<2.5 mm) over-subdivided SMD resistors/caps to exact 12-tri boxes
        if extent_mm < 2.5 and n_faces > 100 and mat_props_map[mname]["albedo_tex"] is None:
            v_use, f_use = _box_mesh_from_aabb(pmin, pmax)
            uv_use = None
            compacted_smd += 1
        else:
            v_use = wpts
            f_use = _triangulate_faces(np.asarray(fvc_attr, dtype=np.int32), np.asarray(fvi_attr, dtype=np.int32))
            # Flip triangle winding because we mirrored Z -> -Y (det = -1)
            f_use = f_use[:, [0, 2, 1]]
            pv_api = UsdGeom.PrimvarsAPI(m)
            st_pv = pv_api.GetPrimvar("st0") or pv_api.GetPrimvar("st")
            if st_pv and st_pv.Get() is not None and len(st_pv.Get()) == len(v_use):
                uv_use = np.asarray(st_pv.Get(), dtype=np.float64)
            else:
                uv_use = None
            kept_orig += 1

        grp = mat_groups[mname]
        v_offset = sum(len(a) for a in grp["verts"])
        grp["verts"].append(v_use)
        grp["faces"].append(f_use + v_offset)
        if uv_use is not None and grp["has_uv"][0]:
            grp["uvs"].append(uv_use)
        else:
            grp["has_uv"][0] = False

    # 3. Author clean OpenUSD materials + merged visual meshes under <root_path>/RealRtxPcb
    pcb_scope = f"{root_path}/RealRtxPcb"
    UsdGeom.Xform.Define(stage, pcb_scope)
    looks_path = f"{root_path}/Looks"
    UsdGeom.Scope.Define(stage, looks_path)

    total_tris = 0
    mesh_count = 0
    for mname, grp in sorted(mat_groups.items()):
        if not grp["verts"]:
            continue
        verts = np.vstack(grp["verts"]).astype(np.float32)
        faces = np.vstack(grp["faces"]).astype(np.int32)
        if len(faces) == 0:
            continue
        total_tris += len(faces)
        mesh_count += 1

        props = mat_props_map[mname]
        safe_mname = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in mname)
        mat_path = f"{looks_path}/Real_{safe_mname}"
        usd_mat = UsdShade.Material.Define(stage, mat_path)
        pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(props["roughness"]))
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(props["metallic"]))

        albedo_fname = props["albedo_tex"]
        if isinstance(albedo_fname, str) and albedo_fname in extracted_tex and grp["has_uv"][0]:
            st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/PrimvarReader")
            st_reader.CreateIdAttr("UsdPrimvarReader_float2")
            st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex_sh = UsdShade.Shader.Define(stage, f"{mat_path}/AlbedoTex")
            tex_sh.CreateIdAttr("UsdUVTexture")
            tex_sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(extracted_tex[albedo_fname])
            tex_sh.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
            tex_sh.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tex_sh.ConnectableAPI(), "rgb"
            )
        else:
            raw_rgb = props["rgb"]
            rgb = tuple(max(0.04, float(c)) for c in raw_rgb)
            pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        usd_mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")

        mesh_prim = UsdGeom.Mesh.Define(stage, f"{pcb_scope}/Mesh_{safe_mname}")
        mesh_prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
        mesh_prim.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
        mesh_prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
        mesh_prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh_prim.CreateExtentAttr(
            [Gf.Vec3f(*verts.min(axis=0).tolist()), Gf.Vec3f(*verts.max(axis=0).tolist())]
        )
        if grp["has_uv"][0] and grp["uvs"]:
            uvs = np.vstack(grp["uvs"]).astype(np.float32)
            pv = UsdGeom.PrimvarsAPI(mesh_prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            pv.Set(Vt.Vec2fArray.FromNumpy(uvs))

        UsdShade.MaterialBindingAPI.Apply(mesh_prim.GetPrim()).Bind(usd_mat)

    return {
        "sketchfab_uid": "0eeef36c440f44f586501532dd61bba0",
        "meshes_authored": mesh_count,
        "total_triangles": total_tris,
        "kept_original_submeshes": kept_orig,
        "compacted_micro_smd": compacted_smd,
        "extracted_textures": sorted(extracted_tex.values()),
    }
