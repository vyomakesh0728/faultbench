# FaultBench Architecture Sketch

This document records the upfront architectural design for `faultbench`, tracing every subsystem touched by the repository and comparing two structural shapes before implementation.

## 1. Systems Touched

1. **Repository & Extension Layout**: Mirrors Isaac Lab's separation of core runtime (`source/faultbench`), shared OpenUSD/CAD asset library (`source/faultbench_assets`), and self-contained task packages (`source/faultbench_tasks`) while deliberately omitting RL/training frameworks.
2. **OpenUSD Asset Pipeline**: Procedural CAD generation (`trimesh` + `pxr.Usd`, `UsdGeom`, `UsdPhysics`, `UsdShade`) writing canonical Z-up, 1.0 `metersPerUnit` `.usda` assets directly consumable by both Newton (`ModelBuilder.add_usd`) and Isaac Lab (`UsdFileCfg`).
3. **Newton Simulation Runtime**: Dual-arm Franka Research 3 (`fr3_franka_hand.urdf`) articulated workcell stepped by Newton (`SolverMuJoCo`) with `CollisionPipeline`, `SensorContact` telemetry, and explicit peel-adhesion force coupling.
4. **Domain & Verification Layer**: Typed domain models, seeded deterministic episode specifications, pure physics-derived rubrics, and SHA-256 deterministic rollout replay traces.
5. **Scripted Oracle & Failure Policies**: State-machine dual-arm controllers driving joint targets through analytic IK without teleportation or hidden state mutation.

---

## 2. Two Candidate Shapes Compared

### Shape A — Flat Simulation-First Package

```text
faultbench/
├── assets/          # scripts generating meshes on the fly inside env.__init__
├── envs/
│   └── vram_pad.py  # monolithic Env owning Newton buffers, boolean phase flags,
│                    # inline rubric checks, and direct oracle body access
└── scripts/
```

- **State ownership**: Mixed. The environment mutates boolean flags (`old_pad_removed`, `film_peeled`) during stepping alongside Newton body transforms, and the oracle reads private solver arrays.
- **Migration cost to Isaac Lab**: High. Assets are tightly coupled to Newton builder calls instead of standalone OpenUSD files; rubrics depend on mutable environment flags rather than simulator snapshots.

### Shape B — Isaac Lab-Inspired Multi-Extension Layout + Layered Pure Domain (Selected)

```text
source/
├── faultbench/                  # Core runtime, base env, dual-FR3 IK, replay, CLI
├── faultbench_assets/           # Reusable OpenUSD CAD assets + AssetCatalog
└── faultbench_tasks/            # 20-task registry + self-contained task packages
    └── faultbench_tasks/
        └── gpu_thermal/
            └── vram_thermal_pad_replacement/
                ├── cfg.py       # Immutable configuration dataclasses
                ├── domain.py    # Enums, EpisodeSpec, SceneSnapshot, SafetyTelemetry
                ├── scene.py     # Newton + OpenUSD scene assembly + handle table
                ├── env.py       # Single owner of live Newton state & peel physics
                ├── rubric.py    # Pure deterministic evaluator (snapshot + spec -> report)
                └── oracle.py    # State-machine Dual-FR3 oracle + failure policies
```

- **Single owner per piece of state**:
  - `EpisodeSpec` owns all seeded task parameters (immutable after `reset(seed)`).
  - `VramThermalPadReplacementEnv` is the sole owner of live Newton simulation state (`Model`, `State`, `Control`, `Solver`, `SensorContact`, `AdhesionState`).
  - `SceneSnapshot` is the read-only, JSON-serializable boundary between physics and downstream consumers (rubric, oracle, replay logger).
  - `evaluate_rubric(snapshot, episode, cfg, safety)` is a pure function with zero side effects.
  - `DualFR3Oracle` owns only its explicit `OraclePhase` state machine and outputs `DualArmCommand` joint/gripper targets.
- **One way to add a task**: Drop a self-contained directory under `source/faultbench_tasks/faultbench_tasks/<domain>/<task_id>/` implementing `NewtonTaskEnv`, register it in `registry.py`, and reference shared OpenUSD assets from `faultbench_assets`.
- **Clean Isaac Lab migration boundary**: Every physical prop (GPU PCB assembly, fresh thermal pads in 1.0/1.5/2.0 mm thickness variants, hinged release liner, 4 damaged pad variants, supply tray, peel jig, scrap bin) is authored as a standalone OpenUSD `.usda` asset with standard `UsdPhysics` schemas and indexed in `AssetCatalog`.

---

## 3. Core Types & Signatures

```python
# faultbench.core.types
class TaskStatus(str, Enum):
    IMPLEMENTED = "implemented"
    PLANNED = "planned"

@dataclass(frozen=True)
class DualArmCommand:
    left_arm_q: tuple[float, ...]       # 7 FR3 revolute joint targets [rad]
    left_gripper_width: float           # finger opening per finger [0.0, 0.04] m
    right_arm_q: tuple[float, ...]      # 7 FR3 revolute joint targets [rad]
    right_gripper_width: float          # finger opening per finger [0.0, 0.04] m

@dataclass(frozen=True)
class RubricCriterion:
    name: str
    passed: bool
    value: float
    threshold: str
    detail: str

@dataclass(frozen=True)
class RubricReport:
    passed: bool
    score: float
    criteria: tuple[RubricCriterion, ...]
    failure_reasons: tuple[str, ...]
```

```python
# faultbench.core.env
class NewtonTaskEnv(ABC):
    def reset(self, seed: int) -> SceneSnapshot: ...
    def step(self, command: DualArmCommand) -> SceneSnapshot: ...
    def snapshot(self) -> SceneSnapshot: ...
    def evaluate_rubric(self) -> RubricReport: ...
```

---

## 4. Accepted Deviations Log

| Deviation | Original Sketch | Implemented Behavior | Rationale |
|---|---|---|---|
| Damaged pad colliders | Single `UsdGeom.Mesh` with `convexHull` collision | Visual `UsdGeom.Mesh` + compound `UsdGeom.Cube` colliders (`Collider_0`, ...) | MuJoCo box-vs-1.6mm-mesh GJK tunneled through the VRAM pedestal; compound box colliders give analytical zero-tunneling contact while preserving distinct 3D damaged CAD visuals. |
| Release liner pull-tab & wrist tilt | Short pull-tab with vertical right-arm approach | Extended 68 mm industrial pull-tab leader + `+33°` right-arm pitch tilt | Measured `fr3_hand` (`63.3 mm` X extent) and `fr3_link6` protrusion require `>72 mm` TCP X separation and wrist lean to guarantee collision-free bimanual peeling. |
| Safety telemetry on `SceneSnapshot` | Passed only as separate argument to `evaluate_rubric` | Stored as `snapshot.safety` (with optional override parameter kept on `evaluate_rubric`) | Ensures SHA-256 replay trace digests verify deterministic `SensorContact` telemetry as well as kinematic poses. |
| Closed-loop in-hand offset servoing | Purely open-loop planned waypoints | Closed-loop XY offset compensation right before `PLACE_APPROACH` using `snapshot` | Cancels small `1-5 mm` in-hand slip accumulated during pickup and bimanual peeling across rotated VRAM sites without teleportation. |

---

## 5. Reusable Video Recording Subsystem (`faultbench.core.video`)

### Two Candidate Shapes Compared

1. **Shape 1 — Solver-Coupled MuJoCo Renderer (`env._solver.mj_model`)** (Rejected):
   - Renders `SolverMuJoCo.mj_model` directly and hooks into `env.step()`.
   - Drops visual-only shapes (`parse_visuals_as_colliders=False` on FR3 URDF and damaged-pad visual meshes), strips `UsdShade` colors (`69` gray colliders vs `114` colored visual shapes), couples to `SolverMuJoCo` internals, and breaks for future environments using non-MuJoCo Newton solvers.
2. **Shape 2 — Decoupled Newton-Model Visual Mirror + Rollout Observer Hook** (Selected):
   - Single owner (`faultbench.core.video.NewtonVideoRecorder`) consumes read-only `(newton.Model, newton.State)` via `NewtonTaskEnv.render_source()` and optional `NewtonTaskEnv.camera_presets()`.
   - Compiles an isolated visual-only MuJoCo `MjModel` (`mocap=True` per Newton body) from all `ShapeFlags.VISIBLE` shapes (`shape_color`, `shape_transform`, `shape_scale`, meshes and primitives), renders one or more cameras via headless `mujoco.Renderer` (macOS-compatible, zero extra graphics dependencies), and pipes raw RGB24 frames into H.264 `yuv420p` `+faststart` MP4 via `ffmpeg`.
   - Attached to `run_rollout` and `replay_trace` through an optional `on_step` observer callback and exposed via existing `faultbench-replay --record-video`, guaranteeing zero mutation of physics, oracle behavior, or SHA-256 `state_digest`.

### Contracts

```python
# faultbench.core.video
@dataclass(frozen=True)
class CameraSpec:
    name: str
    lookat: tuple[float, float, float]
    distance: float
    elevation_deg: float
    azimuth_deg: float
    fovy_deg: float = 45.0

@dataclass(frozen=True)
class VideoConfig:
    output_path: Path
    views: tuple[str, ...] = ("wide", "closeup")
    width: int = 640
    height: int = 480
    fps: float | None = None  # defaults to env.control_fps (exact 1x real-time)
    crf: int = 18
    divider_px: int = 2

class NewtonVideoRecorder:
    def capture(self, env: NewtonTaskEnv, snapshot: Any | None = None) -> None: ...
    def close(self) -> VideoMetadata: ...
```

```python
# faultbench.core.env (additions on NewtonTaskEnv)
class NewtonTaskEnv(ABC):
    @property
    def control_fps(self) -> float: ...
    def render_source(self) -> tuple[Any, Any]: ...
    def camera_presets(self) -> dict[str, CameraSpec]: ...
```
