"""Fault diagnosis and recovery tasks (#19 and #20)."""

from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter import (
    ElectricalFaultDiagnosisEnv,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration import (
    MultiFaultServerRestorationEnv,
)

__all__ = [
    "ElectricalFaultDiagnosisEnv",
    "MultiFaultServerRestorationEnv",
]
