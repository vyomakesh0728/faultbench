"""Domain types, deterministic episode sampling, and snapshots for Task #9."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.mechanical_repair._common import BodyPose
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.cfg import TaskCfg


class StripVariant(str, Enum):
    """Stripped fastener head damage modes."""

    CAM_OUT_PHILLIPS = "cam_out_phillips"
    ROUNDED_HEX = "rounded_hex"


class ToolKind(str, Enum):
    """Driver bits available on the tool rack."""

    STANDARD_DRIVER = "standard_driver"
    LEFT_HAND_EXTRACTOR = "left_hand_extractor"


@dataclass(frozen=True)
class ScrewSiteSpec:
    """Threaded brass standoff site on the server PCB."""

    site_id: str
    local_xy: tuple[float, float]
    world_xy: tuple[float, float]
    standoff_top_z: float


@dataclass(frozen=True)
class ToolSlotSpec:
    """Tool rack slot specification."""

    tool_kind: ToolKind
    world_xy: tuple[float, float]
    surface_z: float


@dataclass(frozen=True)
class EpisodeSpec:
    """Complete deterministic specification sampled from episode seed."""

    seed: int
    pcb_xy: tuple[float, float]
    tool_rack_xy: tuple[float, float]
    scrap_tray_xy: tuple[float, float]
    target_site: ScrewSiteSpec
    strip_variant: StripVariant
    tool_slots: tuple[ToolSlotSpec, ...]

    def tool_slot(self, kind: ToolKind) -> ToolSlotSpec:
        for slot in self.tool_slots:
            if slot.tool_kind == kind:
                return slot
        raise KeyError(f"Unknown tool kind: {kind}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "tool_rack_xy": [round(v, 5) for v in self.tool_rack_xy],
            "scrap_tray_xy": [round(v, 5) for v in self.scrap_tray_xy],
            "site_id": self.target_site.site_id,
            "target_xy": [round(v, 5) for v in self.target_site.world_xy],
            "strip_variant": self.strip_variant.value,
        }


@dataclass(frozen=True)
class ExtractionTelemetry:
    """Cumulative physics and contact telemetry for stripped screw extraction."""

    extraction_progress: float = 0.0
    extractor_engaged_steps: int = 0
    wrong_tool_attempts: int = 0
    correct_tool_used: bool = False
    peak_pcb_contact_force_n: float = 0.0
    peak_standoff_force_n: float = 0.0
    thread_damaged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "extraction_progress": round(float(self.extraction_progress), 4),
            "extractor_engaged_steps": int(self.extractor_engaged_steps),
            "wrong_tool_attempts": int(self.wrong_tool_attempts),
            "correct_tool_used": bool(self.correct_tool_used),
            "peak_pcb_contact_force_n": round(float(self.peak_pcb_contact_force_n), 4),
            "peak_standoff_force_n": round(float(self.peak_standoff_force_n), 4),
            "thread_damaged": bool(self.thread_damaged),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only snapshot of live Newton simulation state for Task #9."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pose: BodyPose
    screw_pose: BodyPose
    extractor_pose: BodyPose
    standard_driver_pose: BodyPose
    held_tool: ToolKind | None
    holding_screw: bool
    telemetry: ExtractionTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 5),
            "episode": self.episode.to_dict(),
            "arm_q": [round(float(v), 5) for v in self.arm_q],
            "gripper_width": round(float(self.gripper_width), 5),
            "tcp_pose": self.tcp_pose.to_dict(),
            "screw_pose": self.screw_pose.to_dict(),
            "extractor_pose": self.extractor_pose.to_dict(),
            "standard_driver_pose": self.standard_driver_pose.to_dict(),
            "held_tool": None if self.held_tool is None else self.held_tool.value,
            "holding_screw": self.holding_screw,
            "telemetry": self.telemetry.to_dict(),
        }


_SCREW_SITES: tuple[tuple[str, tuple[float, float]], ...] = (
    ("SCREW_NW", (-0.045, 0.032)),
    ("SCREW_NE", (0.045, 0.032)),
    ("SCREW_CENTER", (0.000, -0.024)),
)


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample screw site, strip variant, and bounded fixture jitter."""
    rng = SeededRNG(seed).generator("stripped_screw_extraction")
    site_id, local_xy = _SCREW_SITES[int(rng.integers(0, len(_SCREW_SITES)))]
    variants = tuple(StripVariant)
    strip_variant = variants[int(rng.integers(0, len(variants)))]

    jx = float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    jy = float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    pcb_xy = (cfg.workcell.pcb_xy[0] + jx, cfg.workcell.pcb_xy[1] + jy)

    rx = float(rng.uniform(-cfg.randomization.rack_xy_jitter_m, cfg.randomization.rack_xy_jitter_m))
    ry = float(rng.uniform(-cfg.randomization.rack_xy_jitter_m, cfg.randomization.rack_xy_jitter_m))
    rack_xy = (cfg.workcell.tool_rack_xy[0] + rx, cfg.workcell.tool_rack_xy[1] + ry)

    standoff_top_z = 0.030
    target_site = ScrewSiteSpec(
        site_id=site_id,
        local_xy=local_xy,
        world_xy=(pcb_xy[0] + local_xy[0], pcb_xy[1] + local_xy[1]),
        standoff_top_z=standoff_top_z,
    )

    tool_slots = (
        ToolSlotSpec(
            tool_kind=ToolKind.STANDARD_DRIVER,
            world_xy=(rack_xy[0] - 0.045, rack_xy[1]),
            surface_z=0.014,
        ),
        ToolSlotSpec(
            tool_kind=ToolKind.LEFT_HAND_EXTRACTOR,
            world_xy=(rack_xy[0] + 0.045, rack_xy[1]),
            surface_z=0.014,
        ),
    )

    return EpisodeSpec(
        seed=seed,
        pcb_xy=pcb_xy,
        tool_rack_xy=rack_xy,
        scrap_tray_xy=cfg.workcell.scrap_tray_xy,
        target_site=target_site,
        strip_variant=strip_variant,
        tool_slots=tool_slots,
    )
