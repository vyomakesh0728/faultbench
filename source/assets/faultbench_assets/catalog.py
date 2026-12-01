"""Shared OpenUSD asset catalog with Isaac Lab UsdFileCfg-compatible descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faultbench_assets.consumables.thermal_pads import (
    build_damaged_pad_usd,
    build_fresh_pad_usd,
    build_peel_anvil_usd,
    build_release_liner_usd,
    build_scrap_bin_usd,
    build_supply_tray_usd,
)
from faultbench_assets.hardware.gpu_pcb import build_gpu_pcb_usd

USD_ROOT = Path(__file__).resolve().parent / "usd"

DAMAGED_PAD_VARIANTS: tuple[str, ...] = (
    "cracked",
    "torn",
    "compressed_degraded",
    "misaligned_remainder",
)

FRESH_PAD_THICKNESS_KEYS: tuple[str, ...] = ("1p0mm", "1p5mm", "2p0mm")


@dataclass(frozen=True)
class UsdAssetSpec:
    """Descriptor for a reusable OpenUSD asset ready for Newton and Isaac Lab."""

    asset_id: str
    relpath: str
    default_prim: str
    category: str
    is_rigid_body: bool
    description: str

    @property
    def path(self) -> Path:
        return USD_ROOT / self.relpath

    def isaac_lab_usd_cfg(self) -> dict[str, Any]:
        """Return a drop-in dictionary matching Isaac Lab's ``sim_utils.UsdFileCfg`` fields."""
        return {
            "usd_path": str(self.path),
            "prim_path": f"/{self.default_prim}",
            "rigid_props": {"disable_gravity": False} if self.is_rigid_body else None,
            "collision_props": {"collision_enabled": True},
        }


class AssetCatalog:
    """Registry of reusable OpenUSD assets shared across FaultBench tasks."""

    def __init__(self, specs: tuple[UsdAssetSpec, ...]) -> None:
        self._specs: dict[str, UsdAssetSpec] = {s.asset_id: s for s in specs}

    def get(self, asset_id: str) -> UsdAssetSpec:
        if asset_id not in self._specs:
            raise KeyError(f"Unknown asset_id {asset_id!r}. Available: {sorted(self._specs)}")
        return self._specs[asset_id]

    def all_specs(self) -> tuple[UsdAssetSpec, ...]:
        return tuple(self._specs.values())

    def ensure_built(self) -> None:
        if not all(spec.path.exists() for spec in self._specs.values()):
            build_all_assets()


_DEFAULT_SPECS: tuple[UsdAssetSpec, ...] = (
    UsdAssetSpec(
        asset_id="gpu_pcb_assembly",
        relpath="gpu_pcb/gpu_pcb_assembly.usda",
        default_prim="GpuPcbAssembly",
        category="hardware",
        is_rigid_body=False,
        description="GPU PCB substrate in ESD aluminum fixture with die, 4 VRAM banks, and VRM keep-outs.",
    ),
    UsdAssetSpec(
        asset_id="supply_tray",
        relpath="workcell/thermal_pad_supply_tray.usda",
        default_prim="ThermalPadSupplyTray",
        category="workcell",
        is_rigid_body=False,
        description="Three-slot ESD carrier tray with raised finger-clearance plinths.",
    ),
    UsdAssetSpec(
        asset_id="peel_anvil",
        relpath="workcell/peel_anvil.usda",
        default_prim="PeelAnvil",
        category="workcell",
        is_rigid_body=False,
        description="Benchtop transfer and film-peel stabilization anvil.",
    ),
    UsdAssetSpec(
        asset_id="scrap_bin",
        relpath="workcell/scrap_bin.usda",
        default_prim="ScrapBin",
        category="workcell",
        is_rigid_body=False,
        description="Open-top ESD scrap bin for discarded damaged pads and peeled release liners.",
    ),
    UsdAssetSpec(
        asset_id="thermal_pad_1p0mm",
        relpath="thermal_pads/thermal_pad_1p0mm.usda",
        default_prim="ThermalPad_1p0mm",
        category="consumables",
        is_rigid_body=True,
        description="Fresh 1.0 mm silicone thermal pad (30x20x1.0 mm).",
    ),
    UsdAssetSpec(
        asset_id="thermal_pad_1p5mm",
        relpath="thermal_pads/thermal_pad_1p5mm.usda",
        default_prim="ThermalPad_1p5mm",
        category="consumables",
        is_rigid_body=True,
        description="Fresh 1.5 mm silicone thermal pad (30x20x1.5 mm).",
    ),
    UsdAssetSpec(
        asset_id="thermal_pad_2p0mm",
        relpath="thermal_pads/thermal_pad_2p0mm.usda",
        default_prim="ThermalPad_2p0mm",
        category="consumables",
        is_rigid_body=True,
        description="Fresh 2.0 mm silicone thermal pad (30x20x2.0 mm).",
    ),
    UsdAssetSpec(
        asset_id="release_liner_film",
        relpath="thermal_pads/release_liner_film.usda",
        default_prim="ReleaseLinerFilm",
        category="consumables",
        is_rigid_body=True,
        description="Protective PET release liner film with protruding +X pull-tab.",
    ),
    UsdAssetSpec(
        asset_id="damaged_pad_cracked",
        relpath="thermal_pads/damaged_pad_cracked.usda",
        default_prim="DamagedThermalPad_cracked",
        category="damaged_variants",
        is_rigid_body=True,
        description="Damaged old thermal pad with fractured corner notch.",
    ),
    UsdAssetSpec(
        asset_id="damaged_pad_torn",
        relpath="thermal_pads/damaged_pad_torn.usda",
        default_prim="DamagedThermalPad_torn",
        category="damaged_variants",
        is_rigid_body=True,
        description="Damaged old thermal pad diagonally torn (~68% remaining area).",
    ),
    UsdAssetSpec(
        asset_id="damaged_pad_compressed_degraded",
        relpath="thermal_pads/damaged_pad_compressed_degraded.usda",
        default_prim="DamagedThermalPad_compressed_degraded",
        category="damaged_variants",
        is_rigid_body=True,
        description="Damaged old thermal pad thinned and hardened from thermal cycling.",
    ),
    UsdAssetSpec(
        asset_id="damaged_pad_misaligned_remainder",
        relpath="thermal_pads/damaged_pad_misaligned_remainder.usda",
        default_prim="DamagedThermalPad_misaligned_remainder",
        category="damaged_variants",
        is_rigid_body=True,
        description="Damaged old thermal pad remainder skewed with curled corner.",
    ),
)


def get_default_catalog() -> AssetCatalog:
    return AssetCatalog(_DEFAULT_SPECS)


def build_all_assets() -> dict[str, Path]:
    """Generate and persist all reusable OpenUSD (.usda) assets under ``faultbench_assets/usd``."""
    catalog = get_default_catalog()
    built: dict[str, Path] = {}

    built["gpu_pcb_assembly"] = build_gpu_pcb_usd(catalog.get("gpu_pcb_assembly").path)
    built["supply_tray"] = build_supply_tray_usd(catalog.get("supply_tray").path)
    built["peel_anvil"] = build_peel_anvil_usd(catalog.get("peel_anvil").path)
    built["scrap_bin"] = build_scrap_bin_usd(catalog.get("scrap_bin").path)
    built["release_liner_film"] = build_release_liner_usd(catalog.get("release_liner_film").path)

    for tkey in FRESH_PAD_THICKNESS_KEYS:
        aid = f"thermal_pad_{tkey}"
        built[aid] = build_fresh_pad_usd(catalog.get(aid).path, tkey)

    for variant in DAMAGED_PAD_VARIANTS:
        aid = f"damaged_pad_{variant}"
        built[aid] = build_damaged_pad_usd(catalog.get(aid).path, variant)

    return built
