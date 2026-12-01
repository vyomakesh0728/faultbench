"""Registry of all 20 tasks from the FaultBench candidate task specification.

All 20 tasks across all 6 domains are implemented and registered with
``TaskStatus.IMPLEMENTED``, exposed through unified ``make_task`` and
``make_task_policy`` factories.
"""

from __future__ import annotations

import importlib
from typing import Any

from faultbench.core.env import NewtonTaskEnv, PolicyProtocol
from faultbench.core.types import TaskMeta, TaskPriority, TaskStatus

TASK_SPECS: tuple[TaskMeta, ...] = (
    # GPU thermal management (3)
    TaskMeta(
        index=1,
        task_id="gpu_thermal/thermal_paste_replacement",
        domain="GPU thermal management",
        subtask="Thermal paste removal and reapplication",
        novelty="Very high",
        difficulty="High",
        core_skill="Wiping, controlled dispensing",
        rubric_summary="Residue, coverage, thickness; no die damage",
        benchmark_overlap="No full match found; HIM cleaning is a related primitive",
        priority=TaskPriority.P2,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=2,
        task_id="gpu_thermal/vram_thermal_pad_replacement",
        domain="GPU thermal management",
        subtask="VRAM thermal pad replacement",
        novelty="High",
        difficulty="Medium",
        core_skill="Film peeling, compliant placement",
        rubric_summary="Correct thickness, coverage and alignment",
        benchmark_overlap="Partial: IDB/WireCraft compliant handling; not thermal pads",
        priority=TaskPriority.P1,
        robot_config="Dual-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=3,
        task_id="gpu_thermal/heatsink_fin_straightening",
        domain="GPU thermal management",
        subtask="Heatsink fin straightening",
        novelty="High",
        difficulty="High",
        core_skill="Force-controlled reshaping",
        rubric_summary="Fin spacing restored; no fracture",
        benchmark_overlap="No full match found; generic contact manipulation",
        priority=TaskPriority.P3,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    # PCB and electronics repair (5)
    TaskMeta(
        index=4,
        task_id="pcb_repair/bent_cpu_socket_pin_restoration",
        domain="PCB and electronics repair",
        subtask="Bent CPU socket pin restoration",
        novelty="Very high",
        difficulty="Very high",
        core_skill="Microscale force control, inspection",
        rubric_summary="Pin geometry and continuity restored",
        benchmark_overlap="Partial: KubeEdge CPU socket assembly; not pin repair",
        priority=TaskPriority.P3,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=5,
        task_id="pcb_repair/capacitor_replacement_microsoldering",
        domain="PCB and electronics repair",
        subtask="Capacitor replacement and microsoldering",
        novelty="Very high",
        difficulty="Very high",
        core_skill="Precision tool use, component placement",
        rubric_summary="Correct placement; no solder bridges",
        benchmark_overlap="Partial: Max repair-cell PCB handling; not solder rework",
        priority=TaskPriority.P3,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=6,
        task_id="pcb_repair/pcb_contamination_corrosion_removal",
        domain="PCB and electronics repair",
        subtask="PCB contamination and corrosion removal",
        novelty="High",
        difficulty="High",
        core_skill="Surface inspection, wiping",
        rubric_summary="Residue below threshold; no damage",
        benchmark_overlap="Partial: HIM fiber cleaning; different surface and objective",
        priority=TaskPriority.P2,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=7,
        task_id="pcb_repair/motherboard_trace_damage_repair",
        domain="PCB and electronics repair",
        subtask="Motherboard trace damage repair",
        novelty="Very high",
        difficulty="Very high",
        core_skill="Precision tracing, tool control",
        rubric_summary="Continuity restored; no shorts",
        benchmark_overlap="No full match found; PCB repair-cell adjacency",
        priority=TaskPriority.P3,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=8,
        task_id="pcb_repair/gpu_pcb_warpage_inspection",
        domain="PCB and electronics repair",
        subtask="GPU PCB warpage inspection",
        novelty="High",
        difficulty="Medium",
        core_skill="Active vision, metrology",
        rubric_summary="Correct deformation map and defect label",
        benchmark_overlap="No full match found in screened benches",
        priority=TaskPriority.P1,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    # Mechanical repair and maintenance (4)
    TaskMeta(
        index=9,
        task_id="mechanical_repair/stripped_screw_extraction",
        domain="Mechanical repair and maintenance",
        subtask="Stripped screw extraction",
        novelty="Medium",
        difficulty="Medium",
        core_skill="Tool selection, torque control",
        rubric_summary="Fastener removed; threads and PCB intact",
        benchmark_overlap="Partial: Max repair cell damaged fastener removal; substantial overlap",
        priority=TaskPriority.P3,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=10,
        task_id="mechanical_repair/damaged_screw_thread_restoration",
        domain="Mechanical repair and maintenance",
        subtask="Damaged screw thread restoration",
        novelty="High",
        difficulty="High",
        core_skill="Tool alignment, force/torque control",
        rubric_summary="Thread gauge passes; fastener seats",
        benchmark_overlap="Partial: NIST fastener assembly; not thread restoration",
        priority=TaskPriority.P3,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=11,
        task_id="mechanical_repair/jammed_server_rail_recovery",
        domain="Mechanical repair and maintenance",
        subtask="Jammed server rail recovery",
        novelty="High",
        difficulty="Medium",
        core_skill="Contact diagnosis, constrained motion",
        rubric_summary="Full rail travel; friction within limits",
        benchmark_overlap="Partial: Skild/Newton rack assembly; not jam recovery",
        priority=TaskPriority.P1,
        robot_config="UR10e / higher payload if needed",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=12,
        task_id="mechanical_repair/server_fan_bearing_replacement",
        domain="Mechanical repair and maintenance",
        subtask="Server fan bearing replacement",
        novelty="High",
        difficulty="High",
        core_skill="Press-fit extraction/insertion",
        rubric_summary="Correct bearing seating; free rotation",
        benchmark_overlap="Partial: NIST small-part assembly; not bearing repair",
        priority=TaskPriority.P2,
        robot_config="Dual-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    # Liquid cooling systems (3)
    TaskMeta(
        index=13,
        task_id="liquid_cooling/coolant_oring_seal_replacement",
        domain="Liquid cooling systems",
        subtask="Coolant O-ring seal replacement",
        novelty="High",
        difficulty="High",
        core_skill="Deformable seal handling",
        rubric_summary="Seal seated; modeled pressure test passes",
        benchmark_overlap="Partial: WireCraft/IDB compliant manipulation; not sealing",
        priority=TaskPriority.P2,
        robot_config="Dual-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=14,
        task_id="liquid_cooling/cold_plate_unclogging",
        domain="Liquid cooling systems",
        subtask="Cold plate unclogging",
        novelty="Very high",
        difficulty="Very high",
        core_skill="Flow diagnosis, tool manipulation",
        rubric_summary="Modeled flow restored; no damage",
        benchmark_overlap="No full match found; fluid model required",
        priority=TaskPriority.P3,
        robot_config="Dual-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=15,
        task_id="liquid_cooling/coolant_leak_detection_isolation",
        domain="Liquid cooling systems",
        subtask="Coolant leak detection and isolation",
        novelty="High",
        difficulty="High",
        core_skill="Sensor-guided diagnosis, valve actuation",
        rubric_summary="Leak localized and isolated; pressure stable",
        benchmark_overlap="No full match found; related to second doc VR2",
        priority=TaskPriority.P1,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    # Networking and connectivity (3)
    TaskMeta(
        index=16,
        task_id="networking/damaged_connector_latch_repair",
        domain="Networking and connectivity",
        subtask="Damaged connector latch repair",
        novelty="High",
        difficulty="High",
        core_skill="Small-part manipulation, latch repair",
        rubric_summary="Latch holds; connector mates correctly",
        benchmark_overlap="Partial: WireCraft/IDB/HIM connector handling; not latch repair",
        priority=TaskPriority.P2,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=17,
        task_id="networking/damaged_cable_retermination_crimping",
        domain="Networking and connectivity",
        subtask="Damaged cable retermination and crimping",
        novelty="High",
        difficulty="High",
        core_skill="Cutting, stripping, crimping",
        rubric_summary="Correct pinout and modeled pull strength",
        benchmark_overlap="Partial: WireCraft/IDB cable handling; not retermination",
        priority=TaskPriority.P2,
        robot_config="Dual-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=18,
        task_id="networking/optical_fiber_inspection_scratch_detection",
        domain="Networking and connectivity",
        subtask="Optical fiber inspection and scratch detection",
        novelty="Medium",
        difficulty="Medium",
        core_skill="Active vision, defect inspection",
        rubric_summary="Correct defect localization and classification",
        benchmark_overlap="Partial: HIM fiber cleaning/connection; inspect exact task list",
        priority=TaskPriority.P2,
        robot_config="Single-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    # Fault diagnosis and recovery (2)
    TaskMeta(
        index=19,
        task_id="fault_diagnosis/electrical_fault_diagnosis_multimeter",
        domain="Fault diagnosis and recovery",
        subtask="Electrical fault diagnosis using multimeter probes",
        novelty="Very high",
        difficulty="Medium",
        core_skill="Bimanual probe placement, diagnosis",
        rubric_summary="Correct fault localization; no shorts",
        benchmark_overlap="No full match found; Max condition-based repair is adjacent",
        priority=TaskPriority.P1,
        robot_config="Dual-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
    TaskMeta(
        index=20,
        task_id="fault_diagnosis/multi_fault_server_diagnosis_restoration",
        domain="Fault diagnosis and recovery",
        subtask="Multi-fault server diagnosis and restoration",
        novelty="Very high",
        difficulty="Very high",
        core_skill="Long-horizon planning, fault recovery",
        rubric_summary="All injected faults resolved; diagnostics pass",
        benchmark_overlap="Partial: Max condition-based repair; server-specific goal distinct",
        priority=TaskPriority.P3,
        robot_config="Dual-arm FR3",
        status=TaskStatus.IMPLEMENTED,
    ),
)

TASK_REGISTRY: dict[str, TaskMeta] = {spec.task_id: spec for spec in TASK_SPECS}

# Lazy entrypoint table: task_id -> (module_path, env_class_name, failure_mode_class_name)
_TASK_ENTRYPOINTS: dict[str, tuple[str, str, str]] = {
    "gpu_thermal/thermal_paste_replacement": (
        "faultbench_tasks.gpu_thermal.thermal_paste_replacement",
        "ThermalPasteReplacementEnv",
        "FailureMode",
    ),
    "gpu_thermal/vram_thermal_pad_replacement": (
        "faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement",
        "VramThermalPadReplacementEnv",
        "FailureMode",
    ),
    "gpu_thermal/heatsink_fin_straightening": (
        "faultbench_tasks.gpu_thermal.heatsink_fin_straightening",
        "HeatsinkFinStraighteningEnv",
        "FailureMode",
    ),
    "pcb_repair/bent_cpu_socket_pin_restoration": (
        "faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration",
        "BentCpuSocketPinRestorationEnv",
        "FailureMode",
    ),
    "pcb_repair/capacitor_replacement_microsoldering": (
        "faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering",
        "CapacitorReplacementMicrosolderingEnv",
        "FailureMode",
    ),
    "pcb_repair/pcb_contamination_corrosion_removal": (
        "faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal",
        "PcbContaminationCorrosionRemovalEnv",
        "FailureMode",
    ),
    "pcb_repair/motherboard_trace_damage_repair": (
        "faultbench_tasks.pcb_repair.motherboard_trace_damage_repair",
        "MotherboardTraceDamageRepairEnv",
        "FailureMode",
    ),
    "pcb_repair/gpu_pcb_warpage_inspection": (
        "faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection",
        "GpuPcbWarpageInspectionEnv",
        "FailureMode",
    ),
    "mechanical_repair/stripped_screw_extraction": (
        "faultbench_tasks.mechanical_repair.stripped_screw_extraction",
        "StrippedScrewExtractionEnv",
        "FailureMode",
    ),
    "mechanical_repair/damaged_screw_thread_restoration": (
        "faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration",
        "DamagedScrewThreadRestorationEnv",
        "FailureMode",
    ),
    "mechanical_repair/jammed_server_rail_recovery": (
        "faultbench_tasks.mechanical_repair.jammed_server_rail_recovery",
        "JammedServerRailRecoveryEnv",
        "FailureMode",
    ),
    "mechanical_repair/server_fan_bearing_replacement": (
        "faultbench_tasks.mechanical_repair.server_fan_bearing_replacement",
        "ServerFanBearingReplacementEnv",
        "FailureMode",
    ),
    "liquid_cooling/coolant_oring_seal_replacement": (
        "faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement",
        "CoolantOringSealReplacementEnv",
        "FailureMode",
    ),
    "liquid_cooling/cold_plate_unclogging": (
        "faultbench_tasks.liquid_cooling.cold_plate_unclogging",
        "ColdPlateUncloggingEnv",
        "FailureMode",
    ),
    "liquid_cooling/coolant_leak_detection_isolation": (
        "faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation",
        "CoolantLeakDetectionIsolationEnv",
        "FailureMode",
    ),
    "networking/damaged_connector_latch_repair": (
        "faultbench_tasks.networking.damaged_connector_latch_repair",
        "DamagedConnectorLatchRepairEnv",
        "FailureMode",
    ),
    "networking/damaged_cable_retermination_crimping": (
        "faultbench_tasks.networking.damaged_cable_retermination_crimping",
        "DamagedCableReterminationCrimpingEnv",
        "FailureMode",
    ),
    "networking/optical_fiber_inspection_scratch_detection": (
        "faultbench_tasks.networking.optical_fiber_inspection_scratch_detection",
        "OpticalFiberInspectionEnv",
        "FailureMode",
    ),
    "fault_diagnosis/electrical_fault_diagnosis_multimeter": (
        "faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter",
        "ElectricalFaultDiagnosisEnv",
        "FailureMode",
    ),
    "fault_diagnosis/multi_fault_server_diagnosis_restoration": (
        "faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration",
        "MultiFaultServerRestorationEnv",
        "FailureMode",
    ),
}


def list_tasks(status: TaskStatus | None = None) -> tuple[TaskMeta, ...]:
    """Return all registered task metadata, optionally filtered by status."""
    if status is None:
        return TASK_SPECS
    return tuple(spec for spec in TASK_SPECS if spec.status == status)


def get_task_meta(task_id: str) -> TaskMeta:
    if task_id not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY))
        raise KeyError(f"Unknown task_id {task_id!r}. Available tasks: {available}")
    return TASK_REGISTRY[task_id]


def _load_task_module(task_id: str) -> tuple[Any, str, str]:
    meta = get_task_meta(task_id)
    if meta.status != TaskStatus.IMPLEMENTED:
        raise NotImplementedError(
            f"Task {task_id!r} is registered as '{meta.status.value}' and is not implemented."
        )
    if task_id not in _TASK_ENTRYPOINTS:
        raise NotImplementedError(f"No factory registered for implemented task {task_id!r}")
    mod_path, env_cls_name, fm_cls_name = _TASK_ENTRYPOINTS[task_id]
    mod = importlib.import_module(mod_path)
    return mod, env_cls_name, fm_cls_name


def make_task(task_id: str, **kwargs: Any) -> NewtonTaskEnv:
    """Instantiate any implemented FaultBench task environment by ``task_id``."""
    mod, env_cls_name, _ = _load_task_module(task_id)
    env_cls = getattr(mod, env_cls_name)
    return env_cls(**kwargs)


def make_env(task_id: str, **kwargs: Any) -> NewtonTaskEnv:
    """Alias for :func:`make_task` retained for backwards compatibility."""
    return make_task(task_id, **kwargs)


def list_task_policies(task_id: str) -> tuple[str, ...]:
    """Return the valid policy / failure-mode names supported by ``task_id``."""
    mod, _, fm_cls_name = _load_task_module(task_id)
    fm_cls = getattr(mod, fm_cls_name)
    return tuple(mode.value for mode in fm_cls)


def make_task_policy(task_id: str, policy_name: str = "oracle", **kwargs: Any) -> PolicyProtocol:
    """Instantiate a scripted oracle or failure-mode policy for ``task_id``."""
    mod, _, _ = _load_task_module(task_id)
    factory = getattr(mod, "make_policy")
    return factory(policy_name, **kwargs)
