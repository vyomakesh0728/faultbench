# Physics Approximations and Asset Limitations

This document records the exact physics modeling approximations and asset limitations in FaultBench's validated **VRAM thermal pad replacement** environment (`gpu_thermal/vram_thermal_pad_replacement`) so downstream researchers and Isaac Lab adopters know what the simulator faithfully enforces and what remains abstracted.

---

## 1. Physics Approximations

### 1.1 Thermal Pad Compliance (2-Layer Prismatic Compressible Articulation vs. Volumetric FEM/XPBD)
- **Newton deformable solver investigation**: Direct `SolverXPBD` soft-grid tetrahedral pads (`add_soft_grid`) were benchmarked at the `1.0–2.0 mm` pad thickness scale on Newton 1.8.0 CPU and found to diverge (`z ∈ [-247 m, +528 m]`) due to extreme element aspect ratios and stiff ground-contact impulses at `dt = 1/240 s`.
- **Current model**: Each fresh thermal pad (`1.0 mm`, `1.5 mm`, `2.0 mm`) is modeled as a **2-layer spring-damped compressible articulation** (`add_link` + vertical `add_joint_prismatic` + `add_articulation`, `ke = 15000 N/m`, `kd = 120 N·s/m`, `armature = 0.20`, travel `[-0.35 * t, 0.0]`) paired with compliant silicone contact parameters (`mu = 1.45`, MuJoCo torsional friction `condim = 4`, `impratio = 100.0`).
- **What is captured**: Real reversible vertical compression (`~0.01–0.18 mm` under compliant seating loads) measured directly from the prismatic joint DOF (`pad.compression_mm`, `safety.peak_pad_compression_mm`), exact thickness clearance, realistic parallel-jaw friction grasping, shear resistance during bimanual film peeling, flush seating on the VRAM IC pedestal, and label-verified live contact forces via Newton `SensorContact`.
- **What is omitted**: Lateral Poisson bulging, permanent plastic indentation under long-term heatsink clamping, pad tearing/stretching under excessive tension, and thermal conductivity heat-transfer simulation.

### 1.2 Protective Release Liner Film Peeling (4-Segment Flexible Hinged Articulation vs. `SolverVBD` Cloth)
- **Newton cloth solver investigation**: Coupling `SolverVBD` cloth (`add_cloth_grid`) alongside dual-FR3 `SolverMuJoCo` was benchmarked directly in Newton 1.8.0 on macOS arm64 CPU:
  - Wall-clock cost rose **93×** (`215.7 ms/ctrl-step` vs. `2.32 ms` baseline, plus `17.1 s` cold JIT compile).
  - More critically, rigid→cloth coupling in `SolverVBD` is strictly **one-way** (`max_abs_body_f_from_vbd = 0.0 N`), so pulling the cloth imparts zero reaction wrench back onto the pad or FR3 grippers.
- **Current model**: Each protective PET release liner is modeled as a **4-segment flexible hinged articulation** inside `SolverMuJoCo` (`2.65 ms/ctrl-step`, `det_max_diff = 0.0`): three `9.4 mm` translucent amber PET film strips (`FilmSeg_0..2`) plus a `68 mm` high-contrast orange pull-tab (`PullTab`), connected by three revolute hinges (`axis = (0, -1, 0)`, `limit_lower = 0.0 rad`, `limit_upper = 1.65 rad`, `target_ke = 6e-3 N·m/rad`, `target_kd = 2.5e-4`).
  - Each of the three film segments carries an independent **per-segment cohesive peel-adhesion wrench** applied through Newton's external spatial wrench buffer (`state.body_f`) at every substep (`dt = 1/240 s`).
  - Sub-threshold bumps are elastic-reversible (no permanent bond erasure from transient vibration); pulling past `peel_start_sep_m = 5 mm` to `peel_release_sep_m = 24 mm` curls the film upward segment-by-segment (`seg 2 -> seg 1 -> seg 0`) until permanent detachment (`LinerFilmState.DETACHED`) and disposal.
- **What is captured**: Genuine two-way bimanual mechanical necessity (Left FR3 stabilizes the pad against the peel anvil while Right FR3 grasps the pull-tab and curls the flexible PET liner progressively upward off the silicone surface), observable live curl angle (`liner_curl_deg`), real carrying of unpeeled film if peeling is skipped, and permanent detachment + scrap disposal.
- **What is omitted**: Continuous membrane wrinkling along the transverse (Y) axis, spatially continuous peel-front stress singularities, and electrostatic film cling.

### 1.3 Thin-Wafer Inertial Regularization and Compound Colliders
- **Mass & inertia regularization**: Real `30 × 22 × 1.0–2.0 mm` silicone pads weigh `~1.5–3.0 g` with principal rotational inertia `~1e-9 kg·m²`. To preserve unconditional numerical stability at `sim_dt = 1/240 s` in `SolverMuJoCo` without microsecond substeps, each 2-layer pad's bottom/top halves are regularized to `4.0 g` each (`8.0 g` total, `I = (1.5, 1.5, 2.0)e-6 kg·m²`) and each flexible liner segment to `1.0 g` (`0.4 g` for the protruding pull-tab to prevent gravity seesaw pitch, `I = (1.5, 1.5, 2.0)e-7 kg·m²`).
- **Damaged pad collision proxies**: Each of the four damaged thermal pad variants (`cracked`, `torn`, `compressed_degraded`, `misaligned_remainder`) carries its parametric 3D damaged `UsdGeom.Mesh` for rendering/visual fidelity paired with non-rendered (`UsdGeom.Tokens.guide`) analytical compound `UsdGeom.Cube` collision primitives (`Collider_0`, `Collider_1`). Direct thin `1.6 mm` triangle-mesh vs. box collision in MuJoCo exhibits GJK tunneling; hidden compound boxes eliminate tunneling while keeping only the jagged damaged CAD mesh visible.
- **Scrap bin floor thickness**: Thickened to `16 mm` (`ScrapBinSpec.floor_thickness = 0.016 m`) to prevent dropped thin pads or liner segments from tunneling through the bin floor.

### 1.4 Solver & Hardware Backend
- **Default backend**: Newton 1.8.0 `SolverMuJoCo` (`solver="newton"`, `integrator="implicitfast"`, `cone="elliptic"`, `control_hz = 30`, `substeps = 8`, `sim_dt = 1/240 s`).
- **CPU vs. GPU**: Validated deterministically on CPU (`use_mujoco_cpu=True`, `use_mujoco_contacts=True`) for portability on macOS/Linux developer machines without CUDA. On CUDA hosts, `SolverMuJoCo` supports switching `use_mujoco_cpu=False` (`mujoco_warp`) using the identical model and scene definition.

---

## 2. Asset Limitations

### 2.1 Dual-Arm FR3 Robot Asset & Gripper Suitability Assessment
- **Source**: Loaded via `newton.utils.download_asset("franka_emika_panda")` (`urdf/fr3_franka_hand.urdf`) from `newton-assets`.
- **Gripper suitability assessment**:
  - Standard Franka Hand parallel-jaw fingers (`15.2 mm` thick, `63.3 mm` palm housing) are **marginally suited** for `1.0–2.0 mm` electronics wafers: excessive pinch over-closure (`> 4 mm` per finger) ejects thin wafers vertically ("watermelon-seed" slip) under wrist acceleration, while under-closure (`< 1.8 mm`) slips under inertial loads.
  - Reliable zero-drop handling with stock FR3 fingers requires (a) calibrated `2.5–3.2 mm` over-closure, (b) an extended textured pull-tab (`68 mm`, `mu = 1.85`) grasped `25 mm` deep, (c) a `+33°` right-wrist tilt and explicit `-Y` clearance arc (`PEEL_RIGHT_CLEAR_Y`) so the curled film tail clears the left palm, and (d) inset VRAM/tray pedestals.
  - **Contact-aware grasp & stage audit**: Every step reads bilateral finger-to-object forces from Newton `SensorContact` (`force_matrix`), logs unintended mid-transit drops if contact is lost while jaws are commanded closed, and validates every stage (including damaged pad and peeled liner disposal inside the scrap bin) via the `stage_integrity` rubric.
  - **Recommendation for future micro-electronics tasks**: Keep stock FR3 hands for Task 2 baseline compatibility, and introduce dedicated narrow ESD-tweezer fingertips or micro-vacuum nozzles for finer PCB tasks (e.g. Tasks 4, 5, 16).

### 2.2 Parametric CAD vs. Vendor GPU Hardware Scans
- **GPU PCB assembly (`gpu_pcb_assembly.usda`)**: High-detail procedurally generated parametric OpenUSD CAD representing a modern GPU PCB in an ESD aluminum repair fixture with machined side rails, 18 gold PCIe x16 edge fingers + keying notch, brushed steel rear I/O bracket, central GPU BGA package substrate + stainless retention shim + mirror silicon die + 16 tan SMD MLCC decoupling capacitors, copper differential trace buses, 8 discrete GDDR6X BGA memory packages (2 per bank with white Pin-1 index dots and PCB silkscreen outlines), and 5 discrete ferrite R22 chokes + 5 cylindrical aluminum solid-state polymer capacitors per VRM bank (paired with hidden `guide`-purpose keep-out colliders for `VrmBankWest`/`VrmBankEast`).
  - VRAM bank pedestals retain an inset support rail (`12 mm` wide under a `22 mm` pad) and `16 mm` elevation above the PCB substrate so standard `15.2 mm`-thick FR3 fingers can straddle and grasp `1.0–2.0 mm` pads without colliding with surrounding SMD passives.
  - Sub-0.5 mm 0201 passive arrays, BGA solder ball grids underneath packages, and vendor-specific SilkScreen part numbers are omitted.
- **Supply tray, peel anvil & scrap bin**: Procedurally authored OpenUSD workcell fixtures with finger-clearance plinths and high-contrast thickness-coded fresh pads (`1.0 mm` bright cyan-blue, `1.5 mm` vivid mint-teal, `2.0 mm` coral-pink).

### 2.3 OpenUSD and Future Isaac Lab Integration
- Every prop and workcell station is authored as standalone ASCII OpenUSD (`.usda`) under `source/faultbench_assets/faultbench_assets/usd/` with `upAxis = "Z"`, `metersPerUnit = 1.0`, `defaultPrim`, `UsdPhysics` (`RigidBodyAPI`, `CollisionAPI`, `MassAPI`, `MaterialAPI`), and `UsdShade` (`UsdPreviewSurface`) materials.
- `AssetCatalog` exposes `UsdAssetSpec.isaac_lab_usd_cfg()` dictionaries matching Isaac Lab's `UsdFileCfg` contract.
- **Limitation**: FR3 arms are currently loaded from URDF (`add_urdf`) because `newton-assets/franka_emika_panda` ships URDF rather than a native FR3 USD; Isaac Lab integration will pair the shared `.usda` workcell/hardware/consumable assets with Isaac Lab's native `FRANKA_PANDA_CFG` / FR3 USD articulation config.
