"""Pure deterministic rubric for Task #16: Damaged Connector Latch Repair.

Matches ``docs/task_inventory.md``: "Latch holds; connector mates correctly".
"""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.networking.common import wrap_angle
from faultbench_tasks.networking.damaged_connector_latch_repair.cfg import RubricCfg
from faultbench_tasks.networking.damaged_connector_latch_repair.domain import (
    EpisodeSpec,
    SceneSnapshot,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.scene import CONNECTOR_HALF_EXTENTS


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
) -> RubricReport:
    """Deterministically evaluate all 6 criteria for damaged connector latch repair."""
    tel = snapshot.telemetry
    criteria: list[RubricCriterion] = []

    # 1. Damaged latch removed from connector & port
    dmg_p = snapshot.damaged_latch_pose.pos
    conn_p = snapshot.connector_pose.pos
    dmg_clear_conn = math.hypot(dmg_p[0] - conn_p[0], dmg_p[1] - conn_p[1])
    dmg_clear_port = math.hypot(dmg_p[0] - episode.target_port_xy[0], dmg_p[1] - episode.target_port_xy[1])
    dmg_clear = min(dmg_clear_conn, dmg_clear_port)
    criteria.append(
        RubricCriterion(
            name="damaged_latch_removed",
            passed=dmg_clear >= cfg.min_damaged_latch_clearance_m,
            value=round(dmg_clear, 5),
            threshold=f">={cfg.min_damaged_latch_clearance_m:.3f}m",
            detail=f"Broken latch min clearance={dmg_clear * 1000:.1f}mm",
        )
    )

    # 2. Correct replacement latch installed & snapped on connector
    correct_type_ok = (
        tel.latch_snapped
        and tel.installed_connector_type == episode.connector_type
        and tel.installed_latch_id is not None
    )
    latch_xy_err = 9.999
    if tel.installed_latch_id is not None:
        lp = snapshot.spare_pose_by_id(tel.installed_latch_id).pos
        latch_xy_err = math.hypot(lp[0] - conn_p[0], lp[1] - conn_p[1])
    latch_installed_ok = correct_type_ok and latch_xy_err <= cfg.max_latch_xy_error_m
    criteria.append(
        RubricCriterion(
            name="correct_latch_installed",
            passed=latch_installed_ok,
            value=round(latch_xy_err, 5),
            threshold=f"snapped & type=={episode.connector_type.value} & xy<={cfg.max_latch_xy_error_m:.3f}m",
            detail=(
                f"snapped={tel.latch_snapped}, installed="
                f"{None if tel.installed_connector_type is None else tel.installed_connector_type.value}, "
                f"xy_err={latch_xy_err * 1000:.2f}mm"
            ),
        )
    )

    # 3. Connector mated correctly in target switch port
    conn_xy_err = math.hypot(conn_p[0] - episode.target_port_xy[0], conn_p[1] - episode.target_port_xy[1])
    expected_conn_z = episode.port_floor_z + CONNECTOR_HALF_EXTENTS[2]
    conn_z_err = abs(conn_p[2] - expected_conn_z)
    conn_yaw_err = abs(wrap_angle(snapshot.connector_pose.yaw_rad))
    mate_force_ok = cfg.min_mate_force_n <= tel.peak_port_mate_force_n <= cfg.max_mate_force_n
    mated_ok = (
        conn_xy_err <= cfg.max_connector_xy_error_m
        and conn_z_err <= cfg.max_connector_z_error_m
        and conn_yaw_err <= cfg.max_connector_yaw_error_rad
        and mate_force_ok
    )
    criteria.append(
        RubricCriterion(
            name="connector_mated",
            passed=mated_ok,
            value=round(conn_xy_err, 5),
            threshold=(
                f"xy<={cfg.max_connector_xy_error_m:.3f}m, z<={cfg.max_connector_z_error_m:.3f}m, "
                f"force in [{cfg.min_mate_force_n},{cfg.max_mate_force_n}]N"
            ),
            detail=(
                f"xy_err={conn_xy_err * 1000:.2f}mm, z_err={conn_z_err * 1000:.2f}mm, "
                f"yaw_err={math.degrees(conn_yaw_err):.1f}deg, peak_mate_F={tel.peak_port_mate_force_n:.2f}N"
            ),
        )
    )

    # 4. Latch holds under pull-retention test
    pull_ok = (
        tel.pull_test_attempted
        and tel.port_detent_engaged
        and tel.pull_test_max_displacement_m <= cfg.max_pull_displacement_m
    )
    criteria.append(
        RubricCriterion(
            name="latch_holds_under_pull",
            passed=pull_ok,
            value=round(tel.pull_test_max_displacement_m, 5),
            threshold=f"pull_tested & detent & disp<={cfg.max_pull_displacement_m:.4f}m",
            detail=(
                f"attempted={tel.pull_test_attempted}, detent={tel.port_detent_engaged}, "
                f"max_pull_disp={tel.pull_test_max_displacement_m * 1000:.2f}mm"
            ),
        )
    )

    # 5. No adjacent port / faceplate damage
    keepout_ok = tel.peak_keepout_force_n <= cfg.max_keepout_force_n
    criteria.append(
        RubricCriterion(
            name="no_port_damage",
            passed=keepout_ok,
            value=round(tel.peak_keepout_force_n, 4),
            threshold=f"<={cfg.max_keepout_force_n:.2f}N",
            detail=f"Peak adjacent keepout port force={tel.peak_keepout_force_n:.3f}N",
        )
    )

    # 6. No unintended drops
    drops_ok = tel.unintended_drops == 0
    criteria.append(
        RubricCriterion(
            name="no_unintended_drops",
            passed=drops_ok,
            value=float(tel.unintended_drops),
            threshold="==0",
            detail=f"Unintended drops={tel.unintended_drops}",
        )
    )

    failed = tuple(c.name for c in criteria if not c.passed)
    passed_count = sum(1 for c in criteria if c.passed)
    return RubricReport(
        passed=(len(failed) == 0),
        score=passed_count / len(criteria),
        criteria=tuple(criteria),
        failure_reasons=failed,
    )
