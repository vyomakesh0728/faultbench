"""Reusable, macOS-compatible headless video recorder for FaultBench Newton environments.

Builds an isolated visual-only MuJoCo mirror from any ``newton.Model``'s visible
shapes (preserving CAD meshes and UsdShade colors without touching physics or
solver internals), renders one or more named viewpoints via ``mujoco.Renderer``,
and streams raw RGB24 frames into an H.264 ``yuv420p`` ``+faststart`` MP4 via
``ffmpeg``.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import newton
import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    """Orbiting free-camera viewpoint specification in world coordinates."""

    name: str
    lookat: tuple[float, float, float]
    distance: float
    elevation_deg: float
    azimuth_deg: float
    fovy_deg: float = 45.0


DEFAULT_CAMERAS: dict[str, CameraSpec] = {
    "wide": CameraSpec(
        name="wide",
        lookat=(0.0, -0.04, 0.28),
        distance=1.42,
        elevation_deg=-28.0,
        azimuth_deg=90.0,
        fovy_deg=45.0,
    ),
    "closeup": CameraSpec(
        name="closeup",
        lookat=(-0.03, 0.01, 0.04),
        distance=0.54,
        elevation_deg=-34.0,
        azimuth_deg=82.0,
        fovy_deg=42.0,
    ),
}


@dataclass(frozen=True)
class VideoConfig:
    """Configuration for recording a continuous real-time rollout MP4."""

    output_path: Path
    views: tuple[str, ...] = ("wide", "closeup")
    width: int = 640
    height: int = 480
    fps: float | None = None
    crf: int = 18
    divider_px: int = 2
    annotate: bool = True

    def __post_init__(self) -> None:
        if not self.views:
            raise ValueError("VideoConfig.views must contain at least one camera view name")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Video panel dimensions must be positive, got {self.width}x{self.height}")
        if self.width % 2 != 0 or self.height % 2 != 0:
            raise ValueError(f"Video panel dimensions must be even for yuv420p, got {self.width}x{self.height}")
        if self.divider_px < 0 or self.divider_px % 2 != 0:
            raise ValueError(f"divider_px must be non-negative and even, got {self.divider_px}")
        if self.fps is not None and self.fps <= 0.0:
            raise ValueError(f"fps must be positive, got {self.fps}")

    @property
    def frame_width(self) -> int:
        n = len(self.views)
        return n * self.width + max(0, n - 1) * self.divider_px

    @property
    def frame_height(self) -> int:
        return self.height


@dataclass(frozen=True)
class VideoMetadata:
    """Summary metadata returned when a recording is finalized."""

    output_path: Path
    width: int
    height: int
    fps: float
    frames_written: int
    views: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 4),
            "frames_written": self.frames_written,
            "duration_s": round(self.frames_written / self.fps, 4) if self.fps > 0 else 0.0,
            "views": list(self.views),
        }


def parse_view_list(views_arg: str) -> tuple[str, ...]:
    """Parse CLI view selector ('split', 'phase_split', or comma-separated preset names)."""
    token = views_arg.strip()
    if token == "split":
        return ("wide", "closeup")
    if token == "phase_split":
        return ("wide", "phase_closeup")
    parts = tuple(v.strip() for v in token.split(",") if v.strip())
    if not parts:
        raise ValueError(f"Invalid --video-views value: {views_arg!r}")
    return parts


def parse_video_size(size_arg: str) -> tuple[int, int]:
    """Parse 'WIDTHxHEIGHT' string into even integer pixel dimensions."""
    parts = size_arg.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected WIDTHxHEIGHT for --video-size, got {size_arg!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0 or w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"--video-size dimensions must be positive even integers, got {w}x{h}")
    return w, h


def resolve_ffmpeg_exe() -> str:
    """Locate an H.264-capable ffmpeg executable on PATH or via imageio-ffmpeg."""
    for candidate in (
        shutil.which("ffmpeg"),
        str(Path.home() / ".local" / "bin" / "ffmpeg"),
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError as exc:
        raise RuntimeError(
            "Could not find an 'ffmpeg' binary on PATH (and 'imageio-ffmpeg' is not installed). "
            "Install ffmpeg (e.g. 'brew install ffmpeg') or imageio-ffmpeg to record MP4 videos."
        ) from exc


def _build_visual_mirror(
    model: newton.Model,
    panel_width: int,
    panel_height: int,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile an isolated visual-only MuJoCo MjModel mirroring Newton's visible shapes."""
    from PIL import Image

    spec = mujoco.MjSpec()
    spec.option.gravity = [0.0, 0.0, 0.0]
    spec.visual.headlight.diffuse = [0.42, 0.42, 0.44]
    spec.visual.headlight.ambient = [0.28, 0.29, 0.31]
    spec.visual.headlight.specular = [0.18, 0.18, 0.20]
    spec.visual.global_.offwidth = max(panel_width, 1920)
    spec.visual.global_.offheight = max(panel_height, 1080)
    spec.visual.rgba.haze = [0.86, 0.88, 0.90, 1.0]

    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.90, 0.91, 0.93],
        rgb2=[0.74, 0.77, 0.80],
        width=64,
        height=64,
    )
    esd_tex_path = (
        Path(__file__).resolve().parents[4]
        / "source"
        / "assets"
        / "faultbench_assets"
        / "usd"
        / "gpu_pcb"
        / "textures"
        / "esd_mat_albedo.png"
    )
    if esd_tex_path.exists():
        esd_arr = np.flipud(np.asarray(Image.open(esd_tex_path).convert("RGB"), dtype=np.uint8))
        spec.add_texture(
            name="floor_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=int(esd_arr.shape[1]),
            height=int(esd_arr.shape[0]),
            nchannel=3,
            data=esd_arr.reshape(-1),
        )
        floor_mat = spec.add_material(name="floor_mat", texrepeat=[10.0, 10.0], reflectance=0.0, specular=0.03, shininess=0.06)
    else:
        spec.add_texture(
            name="floor_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=[0.35, 0.37, 0.40],
            rgb2=[0.35, 0.37, 0.40],
            width=64,
            height=64,
        )
        floor_mat = spec.add_material(name="floor_mat", reflectance=0.02, specular=0.12, shininess=0.18)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"

    spec.worldbody.add_light(
        pos=[0.3, -0.9, 1.8],
        dir=[-0.15, 0.42, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.82, 0.81, 0.79],
        specular=[0.38, 0.38, 0.38],
        castshadow=True,
    )
    spec.worldbody.add_light(
        pos=[-1.0, 0.6, 1.4],
        dir=[0.42, -0.25, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.42, 0.44, 0.48],
        specular=[0.18, 0.18, 0.20],
        castshadow=False,
    )

    mocap_bodies = [spec.worldbody.add_body(name=f"b_{b}", mocap=True) for b in range(model.body_count)]

    vis_flag = int(newton.ShapeFlags.VISIBLE)
    flags = model.shape_flags.numpy()
    types = model.shape_type.numpy()
    bodies = model.shape_body.numpy()
    xforms = model.shape_transform.numpy()
    scales = model.shape_scale.numpy()
    colors = model.shape_color.numpy()
    shape_labels = getattr(model, "shape_label", None)

    mesh_cache: dict[tuple[int, tuple[float, float, float]], str] = {}
    tex_mat_cache: dict[tuple[str, float, float], str] = {}
    for s in range(model.shape_count):
        if not (int(flags[s]) & vis_flag):
            continue
        body_idx = int(bodies[s])
        parent = spec.worldbody if body_idx < 0 else mocap_bodies[body_idx]
        xf = xforms[s]
        pos = [float(xf[0]), float(xf[1]), float(xf[2])]
        quat = [float(xf[6]), float(xf[3]), float(xf[4]), float(xf[5])]
        sc = (float(scales[s, 0]), float(scales[s, 1]), float(scales[s, 2]))
        alpha = 1.0
        if shape_labels is not None and s < len(shape_labels) and "FilmSeg" in str(shape_labels[s]):
            alpha = 0.58
        rgba = [float(colors[s, 0]), float(colors[s, 1]), float(colors[s, 2]), alpha]
        gt = int(types[s])

        if gt == int(newton.GeoType.PLANE):
            parent.add_geom(
                name=f"s_{s}",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=pos,
                quat=quat,
                size=[4.0, 4.0, 0.05],
                material="floor_mat",
            )
        elif gt == int(newton.GeoType.BOX):
            parent.add_geom(
                name=f"s_{s}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                quat=quat,
                size=[max(1e-5, abs(v)) for v in sc],
                rgba=rgba,
            )
        elif gt == int(newton.GeoType.SPHERE):
            parent.add_geom(
                name=f"s_{s}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=pos,
                quat=quat,
                size=[max(1e-5, abs(sc[0])), 0.0, 0.0],
                rgba=rgba,
            )
        elif gt == int(newton.GeoType.CAPSULE):
            parent.add_geom(
                name=f"s_{s}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=pos,
                quat=quat,
                size=[max(1e-5, abs(sc[0])), max(1e-5, abs(sc[1])), 0.0],
                rgba=rgba,
            )
        elif gt == int(newton.GeoType.CYLINDER):
            parent.add_geom(
                name=f"s_{s}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=pos,
                quat=quat,
                size=[max(1e-5, abs(sc[0])), max(1e-5, abs(sc[1])), 0.0],
                rgba=rgba,
            )
        elif gt == int(newton.GeoType.ELLIPSOID):
            parent.add_geom(
                name=f"s_{s}",
                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                pos=pos,
                quat=quat,
                size=[max(1e-5, abs(v)) for v in sc],
                rgba=rgba,
            )
        elif gt in (int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH)):
            src = model.shape_source[s]
            if src is None or len(src.vertices) == 0 or len(src.indices) == 0:
                continue
            has_uv = getattr(src, "uvs", None) is not None and len(src.uvs) == len(src.vertices)
            tex_src = getattr(src, "texture", None)
            mat_name: str | None = None
            if has_uv and isinstance(tex_src, str) and Path(tex_src).exists():
                rough = float(getattr(src, "roughness", 0.45))
                metal = float(getattr(src, "metallic", 0.0))
                tkey = (tex_src, round(rough, 3), round(metal, 3))
                mat_name = tex_mat_cache.get(tkey)
                if mat_name is None:
                    tidx = len(tex_mat_cache)
                    tname = f"utex_{tidx}"
                    mat_name = f"umat_{tidx}"
                    arr = np.flipud(np.asarray(Image.open(tex_src).convert("RGB"), dtype=np.uint8))
                    spec.add_texture(
                        name=tname,
                        type=mujoco.mjtTexture.mjTEXTURE_2D,
                        width=int(arr.shape[1]),
                        height=int(arr.shape[0]),
                        nchannel=3,
                        data=arr.reshape(-1),
                    )
                    shin = max(0.05, min(0.55, 0.65 * (1.0 - rough)))
                    spec_val = max(0.10, min(0.45, 0.14 + 0.30 * metal))
                    refl = max(0.0, min(0.12, 0.12 * metal * shin))
                    mm = spec.add_material(name=mat_name, shininess=shin, specular=spec_val, reflectance=refl)
                    mm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tname
                    tex_mat_cache[tkey] = mat_name

            key = (id(src), (round(sc[0], 6), round(sc[1], 6), round(sc[2], 6)))
            mname = mesh_cache.get(key)
            if mname is None:
                mname = f"m_{len(mesh_cache)}"
                verts = np.asarray(src.vertices, dtype=np.float64) * np.asarray(sc, dtype=np.float64)
                faces = np.asarray(src.indices, dtype=np.int32).reshape(-1, 3)
                if has_uv and mat_name is not None:
                    uvs = np.asarray(src.uvs, dtype=np.float64)
                    spec.add_mesh(
                        name=mname,
                        uservert=verts.reshape(-1),
                        usertexcoord=uvs.reshape(-1),
                        userface=faces.reshape(-1),
                    )
                else:
                    spec.add_mesh(name=mname, uservert=verts.reshape(-1), userface=faces.reshape(-1))
                mesh_cache[key] = mname
            geom_kwargs: dict[str, Any] = {
                "name": f"s_{s}",
                "type": mujoco.mjtGeom.mjGEOM_MESH,
                "meshname": mname,
                "pos": pos,
                "quat": quat,
            }
            if mat_name is not None:
                geom_kwargs["material"] = mat_name
                geom_kwargs["rgba"] = [1.0, 1.0, 1.0, alpha]
            else:
                geom_kwargs["rgba"] = rgba
            parent.add_geom(**geom_kwargs)

    mj_model = spec.compile()
    mj_data = mujoco.MjData(mj_model)
    label_to_geom: dict[str, int] = {}
    if shape_labels is not None:
        for s in range(min(model.shape_count, len(shape_labels))):
            gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"s_{s}")
            if gid >= 0:
                label_to_geom[str(shape_labels[s])] = int(gid)
    return mj_model, mj_data, label_to_geom


def _make_mjv_camera(cam: CameraSpec) -> mujoco.MjvCamera:
    mjv = mujoco.MjvCamera()
    mjv.type = mujoco.mjtCamera.mjCAMERA_FREE
    mjv.lookat[:] = cam.lookat
    mjv.distance = float(cam.distance)
    mjv.elevation = float(cam.elevation_deg)
    mjv.azimuth = float(cam.azimuth_deg)
    return mjv


def _lerp_angle_deg(cur: float, tgt: float, alpha: float) -> float:
    diff = ((tgt - cur + 180.0) % 360.0) - 180.0
    return cur + alpha * diff


def _blend_mjv_camera(mjv: mujoco.MjvCamera, cur_fovy: float, target: CameraSpec, alpha: float) -> float:
    for i in range(3):
        mjv.lookat[i] = (1.0 - alpha) * float(mjv.lookat[i]) + alpha * float(target.lookat[i])
    mjv.distance = (1.0 - alpha) * float(mjv.distance) + alpha * float(target.distance)
    mjv.elevation = (1.0 - alpha) * float(mjv.elevation) + alpha * float(target.elevation_deg)
    mjv.azimuth = _lerp_angle_deg(float(mjv.azimuth), float(target.azimuth_deg), alpha)
    return (1.0 - alpha) * cur_fovy + alpha * float(target.fovy_deg)


_PHASE_ACCENTS: dict[str, tuple[int, int, int]] = {
    "remove_damaged_pad": (228, 128, 48),
    "select_thickness": (66, 178, 232),
    "bimanual_peel": (240, 188, 46),
    "compliant_place": (72, 206, 152),
    "complete": (82, 214, 120),
}


def _load_hud_font(size: int) -> Any:
    from PIL import ImageFont

    for font_path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_instrument_inset(
    draw: Any,
    frame_w: int,
    frame_h: int,
    inset: dict[str, Any],
) -> None:
    """Render a compact state-driven instrument view (heatmap, optical scope, or meter table)."""
    kind = str(inset.get("kind", ""))
    title = str(inset.get("title", "INSTRUMENT"))
    font_xs = _load_hud_font(10)
    font_sm = _load_hud_font(11)

    if kind == "grid_heatmap":
        cells = inset.get("cells", [])
        rows = int(inset.get("rows", 3))
        cols = int(inset.get("cols", 3))
        footer = str(inset.get("footer", ""))
        cell_w, cell_h = 54, 34
        box_w = max(186, cols * cell_w + 18)
        box_h = rows * cell_h + 52
        x0, y0 = frame_w - box_w - 10, 10
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=6, fill=(14, 18, 24, 220), outline=(70, 86, 106, 220))
        draw.text((x0 + 8, y0 + 5), title, fill=(140, 200, 255, 255), font=font_sm)
        for idx, cell in enumerate(cells):
            r, c = divmod(idx, cols)
            cx0 = x0 + 9 + c * cell_w
            cy0 = y0 + 24 + r * cell_h
            probed = bool(cell.get("probed", False))
            val = float(cell.get("z_mm", 0.0))
            if not probed:
                bg = (36, 42, 52, 210)
                txt = "---"
            else:
                # Blue (flat) -> amber (moderate bow) -> red (out-of-spec bow)
                t = min(1.0, abs(val) / max(0.1, float(inset.get("tol_mm", 0.8))))
                bg = (int(45 + 185 * t), int(150 - 95 * t), int(185 - 140 * t), 235)
                txt = f"{val:+.2f}"
            draw.rounded_rectangle([cx0, cy0, cx0 + cell_w - 4, cy0 + cell_h - 4], radius=3, fill=bg)
            draw.text((cx0 + 5, cy0 + 8), txt, fill=(255, 255, 255, 255), font=font_xs)
        if footer:
            draw.text((x0 + 8, y0 + box_h - 17), footer, fill=(225, 232, 240, 245), font=font_xs)

    elif kind == "optical_scope":
        box_w, box_h = 200, 168
        x0, y0 = frame_w - box_w - 10, 10
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=6, fill=(14, 18, 24, 225), outline=(70, 86, 106, 220))
        draw.text((x0 + 8, y0 + 5), title, fill=(140, 220, 255, 255), font=font_sm)
        cx, cy = x0 + box_w // 2, y0 + 78
        r_clad, r_core = 44, 16
        # Fiber cladding + core rings
        draw.ellipse([cx - r_clad, cy - r_clad, cx + r_clad, cy + r_clad], fill=(42, 56, 72, 255), outline=(145, 175, 205, 255), width=2)
        draw.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(78, 128, 178, 255), outline=(210, 235, 255, 255), width=1)
        defect = str(inset.get("defect", "none"))
        if defect == "scratch":
            draw.line([cx - 28, cy - 14, cx + 26, cy + 16], fill=(255, 92, 92, 255), width=3)
            draw.line([cx - 24, cy - 11, cx + 22, cy + 14], fill=(255, 220, 180, 255), width=1)
        elif defect == "contamination":
            for dx, dy, rad in ((-10, -6, 6), (8, 5, 8), (-4, 10, 5), (15, -9, 6), (-18, 3, 4)):
                draw.ellipse([cx + dx - rad, cy + dy - rad, cx + dx + rad, cy + dy + rad], fill=(168, 126, 68, 235))
        elif defect == "pit_chip":
            draw.polygon([(cx + 6, cy - 12), (cx + 22, cy - 4), (cx + 14, cy + 10), (cx + 2, cy + 2)], fill=(235, 95, 65, 245))
        elif defect == "idle":
            draw.text((cx - 28, cy - 5), "NO LOCK", fill=(180, 190, 200, 220), font=font_xs)
        line1 = str(inset.get("line1", ""))
        line2 = str(inset.get("line2", ""))
        if line1:
            draw.text((x0 + 8, y0 + 130), line1, fill=(230, 238, 246, 250), font=font_xs)
        if line2:
            draw.text((x0 + 8, y0 + 146), line2, fill=(130, 235, 165, 250), font=font_xs)

    elif kind == "meter_table":
        rows_data = inset.get("rows", [])
        footer = str(inset.get("footer", ""))
        box_w = int(inset.get("width", 268))
        box_h = 34 + len(rows_data) * 18 + (18 if footer else 6)
        x0, y0 = frame_w - box_w - 10, 10
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=6, fill=(14, 18, 24, 225), outline=(70, 86, 106, 220))
        draw.text((x0 + 8, y0 + 5), title, fill=(250, 206, 86, 255), font=font_sm)
        y = y0 + 24
        for row in rows_data:
            text = str(row.get("text", ""))
            tone = str(row.get("tone", "normal"))
            color = {
                "fault": (255, 104, 104, 255),
                "ok": (108, 232, 148, 255),
                "dim": (150, 160, 174, 225),
            }.get(tone, (232, 238, 245, 245))
            draw.text((x0 + 8, y), text, fill=color, font=font_xs)
            y += 18
        if footer:
            draw.text((x0 + 8, y + 2), footer, fill=(150, 215, 255, 250), font=font_xs)


def _draw_state_hud(
    frame: np.ndarray,
    views: tuple[str, ...],
    panel_width: int,
    divider_px: int,
    hud: dict[str, str],
    inset: dict[str, Any] | None = None,
) -> np.ndarray:
    """Overlay minimal, state-driven phase & telemetry annotations onto an RGB frame."""
    from PIL import Image, ImageDraw

    h, w, _ = frame.shape
    img = Image.fromarray(frame, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_sm = _load_hud_font(12 if h >= 360 else 10)
    font_md = _load_hud_font(13 if h >= 360 else 11)

    # Subtle top-left camera badges per panel
    for idx, view_name in enumerate(views):
        x0 = idx * (panel_width + divider_px) + 8
        label = view_name.replace("_", " ").upper()
        bbox = draw.textbbox((0, 0), label, font=font_sm)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rounded_rectangle([x0, 8, x0 + tw + 12, 8 + th + 8], radius=4, fill=(14, 18, 24, 175))
        draw.text((x0 + 6, 11), label, fill=(225, 232, 240, 240), font=font_sm)

    # Compact bottom telemetry strip driven strictly by live simulation state
    bar_h = 44 if h >= 360 else 36
    y0 = h - bar_h
    draw.rectangle([0, y0, w, h], fill=(12, 16, 22, 205))

    accent = _PHASE_ACCENTS.get(hud.get("phase_key", ""), (120, 190, 240))
    draw.rectangle([0, y0, 4, h], fill=(*accent, 255))

    phase_txt = hud.get("phase", "")
    ctx_txt = hud.get("context", "")
    metrics_txt = hud.get("metrics", "")
    status_txt = hud.get("status", "")

    draw.text((12, y0 + 5), phase_txt, fill=(*accent, 255), font=font_md)
    if ctx_txt:
        cb = draw.textbbox((0, 0), ctx_txt, font=font_sm)
        cw = cb[2] - cb[0]
        right_margin = 12
        if status_txt:
            sb = draw.textbbox((0, 0), status_txt, font=font_md)
            sw, sh = sb[2] - sb[0], sb[3] - sb[1]
            badge_bg = (36, 152, 82, 235) if status_txt.startswith("PASS") else (196, 54, 54, 235)
            bx0 = w - sw - 22
            draw.rounded_rectangle([bx0, y0 + 4, w - 8, y0 + sh + 10], radius=4, fill=badge_bg)
            draw.text((bx0 + 7, y0 + 6), status_txt, fill=(255, 255, 255, 255), font=font_md)
            right_margin = sw + 32
        draw.text((max(12, w - cw - right_margin), y0 + 6), ctx_txt, fill=(200, 210, 222, 235), font=font_sm)

    if metrics_txt:
        draw.text((12, y0 + (23 if h >= 360 else 19)), metrics_txt, fill=(230, 236, 242, 235), font=font_sm)

    if inset:
        _draw_instrument_inset(draw, w, h, inset)

    composited = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(composited, dtype=np.uint8)


class NewtonVideoRecorder:
    """Observer-style multi-view MP4 recorder decoupled from physics solvers.

    Use as a context manager and pass ``recorder.capture`` as ``on_step`` to
    ``run_rollout`` or ``replay_trace``:

    .. code-block:: python

        with NewtonVideoRecorder(VideoConfig(Path("out/demo.mp4"))) as rec:
            result, _ = run_rollout(env, policy, seed=42, max_steps=900, on_step=rec.capture)
    """

    def __init__(self, cfg: VideoConfig) -> None:
        self._cfg = cfg
        self._model_id: int | None = None
        self._mj_model: mujoco.MjModel | None = None
        self._mj_data: mujoco.MjData | None = None
        self._label_to_geom: dict[str, int] = {}
        self._renderer: mujoco.Renderer | None = None
        self._cameras: list[tuple[str, CameraSpec, mujoco.MjvCamera]] = []
        self._camera_fovys: list[float] = []
        self._divider: np.ndarray | None = (
            np.full((cfg.height, cfg.divider_px, 3), 24, dtype=np.uint8) if cfg.divider_px > 0 else None
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._fps: float = float(cfg.fps) if cfg.fps is not None else 30.0
        self._frames_written: int = 0
        self._closed: bool = False

    def __enter__(self) -> NewtonVideoRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _start_encoder(self, fps: float) -> None:
        ffmpeg = resolve_ffmpeg_exe()
        self._cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self._cfg.frame_width}x{self._cfg.frame_height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(self._cfg.crf),
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            str(self._cfg.output_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def _ensure_attached(self, env: Any, model: newton.Model) -> None:
        if self._model_id == id(model) and self._renderer is not None:
            return
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

        presets = dict(DEFAULT_CAMERAS)
        if hasattr(env, "camera_presets"):
            presets.update(env.camera_presets())

        resolved: list[tuple[str, CameraSpec, mujoco.MjvCamera]] = []
        fovys: list[float] = []
        for view_name in self._cfg.views:
            if view_name not in presets:
                available = ", ".join(sorted(presets))
                raise ValueError(f"Unknown camera view {view_name!r}; available: {available}")
            spec = presets[view_name]
            resolved.append((view_name, spec, _make_mjv_camera(spec)))
            fovys.append(float(spec.fovy_deg))
        self._cameras = resolved
        self._camera_fovys = fovys

        self._mj_model, self._mj_data, self._label_to_geom = _build_visual_mirror(model, self._cfg.width, self._cfg.height)
        self._renderer = mujoco.Renderer(self._mj_model, height=self._cfg.height, width=self._cfg.width)
        self._model_id = id(model)

        if self._proc is None:
            self._fps = float(self._cfg.fps) if self._cfg.fps is not None else float(getattr(env, "control_fps", 30.0))
            self._start_encoder(self._fps)

    def capture(self, env: Any, snapshot: Any | None = None) -> None:
        """Render the current read-only Newton state and append one video frame."""
        if self._closed:
            raise RuntimeError("Cannot capture frames after NewtonVideoRecorder.close()")
        model, state = env.render_source()
        self._ensure_attached(env, model)
        assert self._mj_model is not None and self._mj_data is not None and self._renderer is not None

        if model.body_count > 0:
            bq = state.body_q.numpy()
            self._mj_data.mocap_pos[:] = bq[:, :3]
            self._mj_data.mocap_quat[:, 0] = bq[:, 6]
            self._mj_data.mocap_quat[:, 1:] = bq[:, 3:6]
        if snapshot is not None and hasattr(env, "visual_state_updates"):
            for label, rgba in env.visual_state_updates(snapshot).items():
                gid = self._label_to_geom.get(label)
                if gid is not None:
                    self._mj_model.geom_rgba[gid] = rgba
        mujoco.mj_kinematics(self._mj_model, self._mj_data)

        panels: list[np.ndarray] = []
        for idx, (view_name, _cam_spec, mjv_cam) in enumerate(self._cameras):
            if view_name == "phase_closeup" and snapshot is not None and hasattr(env, "phase_camera_for_snapshot"):
                target_spec = env.phase_camera_for_snapshot(snapshot)
                alpha = 1.0 if self._frames_written == 0 else 0.16
                self._camera_fovys[idx] = _blend_mjv_camera(mjv_cam, self._camera_fovys[idx], target_spec, alpha)
            self._mj_model.vis.global_.fovy = float(self._camera_fovys[idx])
            self._renderer.update_scene(self._mj_data, camera=mjv_cam)
            panels.append(self._renderer.render())
            if idx + 1 < len(self._cameras) and self._divider is not None:
                panels.append(self._divider)

        frame = panels[0] if len(panels) == 1 else np.concatenate(panels, axis=1)
        if self._cfg.annotate and snapshot is not None and hasattr(env, "hud_telemetry"):
            hud = env.hud_telemetry(snapshot)
            inset = env.hud_inset(snapshot) if hasattr(env, "hud_inset") else None
            frame = _draw_state_hud(frame, self._cfg.views, self._cfg.width, self._cfg.divider_px, hud, inset=inset)
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self._frames_written += 1

    def close(self) -> VideoMetadata:
        """Flush and finalize the MP4 container and release OpenGL resources."""
        if not self._closed:
            self._closed = True
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
            if self._proc is not None:
                assert self._proc.stdin is not None
                self._proc.stdin.close()
                stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
                rc = self._proc.wait()
                self._proc = None
                if rc != 0:
                    raise RuntimeError(f"ffmpeg failed with exit code {rc}: {stderr.strip()}")
        return VideoMetadata(
            output_path=self._cfg.output_path,
            width=self._cfg.frame_width,
            height=self._cfg.frame_height,
            fps=self._fps,
            frames_written=self._frames_written,
            views=self._cfg.views,
        )
