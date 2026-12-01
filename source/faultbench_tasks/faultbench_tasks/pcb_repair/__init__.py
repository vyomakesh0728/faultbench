"""PCB and electronics repair benchmark tasks (Tasks #4-#8, Single-arm FR3)."""

from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration import (
    BentCpuSocketPinRestorationEnv,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering import (
    CapacitorReplacementMicrosolderingEnv,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection import (
    GpuPcbWarpageInspectionEnv,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair import (
    MotherboardTraceDamageRepairEnv,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal import (
    PcbContaminationCorrosionRemovalEnv,
)

__all__ = [
    "BentCpuSocketPinRestorationEnv",
    "CapacitorReplacementMicrosolderingEnv",
    "GpuPcbWarpageInspectionEnv",
    "MotherboardTraceDamageRepairEnv",
    "PcbContaminationCorrosionRemovalEnv",
]
