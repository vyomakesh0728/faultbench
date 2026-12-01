# FaultBench

AI infrastructure robotics benchmark built on [Newton](https://github.com/newton-physics/newton) and [OpenUSD](https://openusd.org/), structured with an Isaac Lab-inspired separation of core runtime, shared OpenUSD assets, and self-contained task environments.

> **Current scope:** Only **Task 2 (`gpu_thermal/vram_thermal_pad_replacement`, P1)** is implemented and validated. The remaining 19 tasks from the [20-task specification](docs/task_inventory.md) are registered as `planned` metadata entries only. No RL or policy-training pipelines are included.

---

## Repository Structure

```text
faultbench/
├── pyproject.toml                       # Editable install for all 3 packages + CLI entrypoints
├── docs/
│   ├── architecture.md                  # Upfront two-shape architecture sketch & ownership contracts
│   ├── task_inventory.md                # Full 20-task AI infrastructure robotics inventory
│   └── physics_and_assets.md            # Physics approximations, peel model, and asset limitations
├── source/
│   ├── faultbench/                      # Core runtime (env base, seeding, dual-FR3 IK, replay, CLI)
│   ├── faultbench_assets/               # Shared reusable CAD/OpenUSD generators & .usda asset library
│   └── faultbench_tasks/                # 20-task registry + self-contained task packages
│       └── faultbench_tasks/
│           └── gpu_thermal/
│               └── vram_thermal_pad_replacement/
│                   ├── cfg.py           # Simulation, workcell, peel, and rubric configs
│                   ├── domain.py        # Typed domain state, EpisodeSpec, SceneSnapshot
│                   ├── scene.py         # Newton + OpenUSD scene assembly
│                   ├── env.py           # Single owner of live Newton physics & SensorContact
│                   ├── rubric.py        # Pure deterministic verifier (thickness, coverage, alignment)
│                   └── oracle.py        # Dual-arm FR3 scripted oracle & failure-mode policies
├── scripts/
│   └── validate_vram_pad.py             # End-to-end multi-seed, replay, and failure validation script
└── tests/                               # Unit, OpenUSD schema, and live Newton physics tests
```

---

## Implemented Benchmark: VRAM Thermal Pad Replacement (`P1`)

- **Task ID**: `gpu_thermal/vram_thermal_pad_replacement`
- **Robot**: Dual-arm Franka Research 3 (`fr3_franka_hand.urdf`) with MuJoCo gravity compensation, PD joint control, and analytic IK (`newton.ik.IKSolver`).
- **Reusable OpenUSD Assets** (`source/faultbench_assets/faultbench_assets/usd/`):
  - `gpu_pcb/gpu_pcb_assembly.usda`: ESD repair fixture, GPU PCB, fragile central silicon die, 4 dual-GDDR6X VRAM bank pedestals, corner clamps, and dual VRM keep-out banks.
  - `thermal_pads/thermal_pad_{1p0mm,1p5mm,2p0mm}.usda`: Fresh color-coded silicone thermal pads in `1.0 mm`, `1.5 mm`, and `2.0 mm` thicknesses.
  - `thermal_pads/release_liner_film.usda`: Protective PET release liner with extended pull-tab for bimanual peeling.
  - `thermal_pads/damaged_pad_{cracked,torn,compressed_degraded,misaligned_remainder}.usda`: Four parametric damaged old thermal pad CAD variants.
  - `workcell/{thermal_pad_supply_tray,peel_anvil,scrap_bin}.usda`: Benchtop carrier tray, bimanual peel stabilization anvil, and ESD scrap bin.
- **Deterministic Verifier (`rubric.py`)**:
  - `damaged_pad_removed` (damaged pad cleared from target VRAM IC)
  - `thickness_match` (placed pad thickness matches required VRAM gap spec)
  - `film_peeled` (release liner detached via bimanual peel and separated from pad)
  - `coverage` (exact 2D polygon intersection area via Shapely `>= 82%`)
  - `alignment` (`xy <= 3.5 mm`, `yaw <= 8.0 deg`, `z <= 2.0 mm`)
  - `no_keepout_overhang` (`<= 1%` overlap with GPU die / VRM keep-outs)
  - `no_die_damage` (live `SensorContact` peak force on GPU die `<= 2.0 N`)
  - `compliant_seating_force` (seating force `<= 25.0 N`, VRM contact `<= 4.0 N`)

---

## Quickstart

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### List the 20-Task Inventory

```bash
faultbench-list
```

### Regenerate OpenUSD Assets

```bash
faultbench-build-assets
```

### Reproducible Replay Commands

Run the dual-arm FR3 scripted oracle directly in Newton and record a deterministic replay trace:

```bash
faultbench-replay \
  --task gpu_thermal/vram_thermal_pad_replacement \
  --seed 42 \
  --policy oracle \
  --save-trace outputs/vram_seed42.trace.json
```

Record a continuous real-time 30 FPS macOS-compatible MP4 with side-by-side wide and close-up views (works with both `--policy` rollouts and `--from-trace` replays without changing physics or SHA-256 digests):

```bash
faultbench-replay \
  --task gpu_thermal/vram_thermal_pad_replacement \
  --seed 42 \
  --policy oracle \
  --record-video outputs/vram_pad_seed42_split.mp4 \
  --video-views split
```

Replay the recorded trace directly in Newton and verify bit-exact SHA-256 frame-by-frame digest equality:

```bash
faultbench-replay \
  --task gpu_thermal/vram_thermal_pad_replacement \
  --from-trace outputs/vram_seed42.trace.json
```

Run physics-executed failure cases directly in Newton:

```bash
faultbench-replay --seed 42 --policy fail_wrong_thickness
faultbench-replay --seed 42 --policy fail_unpeeled_film
faultbench-replay --seed 42 --policy fail_misaligned
faultbench-replay --seed 42 --policy fail_unremoved_pad
faultbench-replay --seed 42 --policy fail_die_collision
```

### Run Full Validation & Test Suite

```bash
faultbench-validate --seeds 0 7 19 42
pytest
```

---

## Documentation

- [Architecture Sketch](docs/architecture.md)
- [20-Task Inventory](docs/task_inventory.md)
- [Physics Approximations and Asset Limitations](docs/physics_and_assets.md)
