# Physics Approximations and Asset Limitations

This document records the exact physics modeling approximations and asset limitations in FaultBench's validated **VRAM thermal pad replacement** environment (`gpu_thermal/vram_thermal_pad_replacement`) so downstream researchers and Isaac Lab adopters know what the simulator faithfully enforces and what remains abstracted.

---

## 1. Physics Approximations

### 1.1 Thermal Pad Compliance (Rigid Body + Compliant Contact vs. Volumetric FEM/MPM)
- **Current model**: Each fresh thermal pad (`1.0 mm`, `1.5 mm`, `2.0 mm`) is simulated as a rigid body (`UsdPhysics.RigidBodyAPI`) with compliant silicone contact parameters (`ke = 1.5e4`, `kd = 2.0e2`, high static/dynamic friction `mu = 1.45`, MuJoCo torsional friction `condim = 4`, `impratio = 100.0`).
- **What is captured**: Correct physical thickness clearance, realistic parallel-jaw friction grasping, shear resistance during bimanual film peeling, flush seating on the VRAM IC pedestal, and live contact forces via Newton `SensorContact`.
- **What is omitted**: Finite-strain viscoelastic bulk squishing, permanent plastic indentation under heatsink clamping, pad tearing/stretching under excessive tension, and thermal conductivity heat-transfer simulation.

### 1.2 Protective Release Liner Film Peeling (Cohesive External Wrenches vs. Cloth/Shell FEM)
- **Current model**: The protective PET release liner (`release_liner_film.usda`) is authored as a rigid body with a protruding industrial pull-tab leader, coupled to its paired thermal pad by a progressive cohesive peel-adhesion force-torque model applied through Newton's external spatial wrench buffer (`state.body_f`) at every substep (`dt = 1/240 s`).
  - Separation beyond `peel_start_sep_m = 6 mm` monotonically advances `peel_progress` from `0.0 -> 1.0` up to `peel_release_sep_m = 30 mm`, progressively softening the remaining cohesive stiffness `(1 - peel_progress) * k` until permanent detachment (`LinerFilmState.DETACHED`).
  - Adhesion gains (`k = 14 N/m`, `c = 0.14 N·s/m`, `k_rot = 4e-4`, `c_rot = 1.2e-5`, `max_force = 0.55 N`) are chosen inside the explicit-Euler stability bound for `dt = 1/240 s` to guarantee zero solver divergence.
- **What is captured**: Genuine bimanual mechanical necessity (one FR3 arm must hold/stabilize the pad while the second FR3 arm grasps and pulls the pull-tab through a peel trajectory), real carrying of unpeeled film if peeling is skipped, and permanent detachment + scrap disposal.
- **What is omitted**: Continuous 180-degree membrane curling/bending of thin PET film (`SolverVBD` cloth), spatially distributed peel-front stress concentrations, and electrostatic film cling.

### 1.3 Thin-Wafer Inertial Regularization and Compound Colliders
- **Mass & inertia regularization**: Real `30 × 22 × 1.0–2.0 mm` silicone pads weigh `~1.5–3.0 g` with principal rotational inertia `~1e-9 kg·m²`. To preserve unconditional numerical stability at `sim_dt = 1/240 s` in `SolverMuJoCo` without microsecond substeps, pad masses are regularized to `8.0 g` (`I = (1.5, 1.5, 2.0)e-6 kg·m²`) and liner mass to `4.0 g` (`I = (1.2, 1.2, 1.5)e-6 kg·m²`).
- **Damaged pad collision proxies**: Each of the four damaged thermal pad variants (`cracked`, `torn`, `compressed_degraded`, `misaligned_remainder`) carries its parametric 3D damaged `UsdGeom.Mesh` for rendering/visual fidelity paired with analytical compound `UsdGeom.Cube` collision primitives (`Collider_0`, `Collider_1`). Direct thin `1.6 mm` triangle-mesh vs. box collision in MuJoCo exhibits GJK tunneling; compound boxes eliminate tunneling while preserving the asymmetric damaged footprints.

### 1.4 Solver & Hardware Backend
- **Default backend**: Newton 1.8.0 `SolverMuJoCo` (`solver="newton"`, `integrator="implicitfast"`, `cone="elliptic"`, `control_hz = 30`, `substeps = 8`, `sim_dt = 1/240 s`).
- **CPU vs. GPU**: Validated deterministically on CPU (`use_mujoco_cpu=True`, `use_mujoco_contacts=True`) for portability on macOS/Linux developer machines without CUDA. On CUDA hosts, `SolverMuJoCo` supports switching `use_mujoco_cpu=False` (`mujoco_warp`) using the identical model and scene definition.

---

## 2. Asset Limitations

### 2.1 Dual-Arm FR3 Robot Asset
- **Source**: Loaded via `newton.utils.download_asset("franka_emika_panda")` (`urdf/fr3_franka_hand.urdf`) from `newton-assets`.
- **Limitation**: Uses standard Franka Hand parallel-jaw rubber fingers rather than specialized micro-electronics ESD tweezers or vacuum pick-and-place nozzles. Because each `fr3_hand` palm housing spans `63.3 mm` along its thickness axis and `fr3_link6` protrudes forward, the release liner uses an extended industrial pull-tab leader (`68 mm`) and the right arm approaches at a `+33°` wrist tilt so both FR3 hands remain collision-free during bimanual peeling.

### 2.2 Parametric CAD vs. Vendor GPU Hardware Scans
- **GPU PCB assembly (`gpu_pcb_assembly.usda`)**: Procedurally generated parametric CAD representing a representative high-end GPU PCB in an ESD aluminum repair fixture with central silicon die, 4 dual-GDDR6X VRAM bank sites, corner clamps, and dual VRM keep-out banks.
  - VRAM bank pedestals use an inset support rail (`12 mm` wide under a `22 mm` pad) and `16 mm` elevation above the PCB substrate so standard `15.2 mm`-thick FR3 fingers can straddle and grasp `1.0–2.0 mm` pads without colliding with surrounding SMD passives.
  - Individual sub-millimeter 0402/0201 ceramic decoupling capacitors, BGA solder balls, copper traces, and heatsink retention brackets are omitted.
- **Supply tray & peel anvil**: Procedurally authored OpenUSD workcell fixtures with finger-clearance plinths matching standard robotic dispensing trays.

### 2.3 OpenUSD and Future Isaac Lab Integration
- Every prop and workcell station is authored as standalone ASCII OpenUSD (`.usda`) under `source/faultbench_assets/faultbench_assets/usd/` with `upAxis = "Z"`, `metersPerUnit = 1.0`, `defaultPrim`, `UsdPhysics` (`RigidBodyAPI`, `CollisionAPI`, `MassAPI`, `MaterialAPI`), and `UsdShade` (`UsdPreviewSurface`) materials.
- `AssetCatalog` exposes `UsdAssetSpec.isaac_lab_usd_cfg()` dictionaries matching Isaac Lab's `UsdFileCfg` contract.
- **Limitation**: FR3 arms are currently loaded from URDF (`add_urdf`) because `newton-assets/franka_emika_panda` ships URDF rather than a native FR3 USD; Isaac Lab integration will pair the shared `.usda` workcell/hardware/consumable assets with Isaac Lab's native `FRANKA_PANDA_CFG` / FR3 USD articulation config.
