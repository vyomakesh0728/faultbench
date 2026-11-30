"""TDD unit tests for VRAM thermal pad replacement domain model, seeded resets, and rubric."""

from __future__ import annotations

import math

from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import (
    RubricCfg,
    TaskCfg,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    BodyPose,
    EpisodeSpec,
    LinerFilmState,
    PadObservation,
    SafetyTelemetry,
    SceneSnapshot,
    ThicknessSpec,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.rubric import evaluate_rubric


def _make_nominal_passing_snapshot(episode: EpisodeSpec) -> tuple[SceneSnapshot, SafetyTelemetry]:
    """Construct a clean nominal snapshot where every rubric requirement is satisfied."""
    site = episode.target_site
    req = episode.required_thickness
    target_z = site.surface_z + 0.5 * req.thickness_m

    fresh_pads = []
    for slot in episode.tray_slots:
        if slot.thickness == req:
            pose = BodyPose(
                pos=(site.world_xy[0], site.world_xy[1], target_z),
                yaw_rad=site.world_yaw_rad,
            )
            liner_pose = BodyPose(
                pos=(episode.scrap_bin_xy[0] + 0.01, episode.scrap_bin_xy[1], 0.010),
                yaw_rad=0.0,
            )
            liner_state = LinerFilmState.DISCARDED
            peel_progress = 1.0
        else:
            pose = BodyPose(
                pos=(slot.world_xy[0], slot.world_xy[1], slot.surface_z + 0.5 * slot.thickness.thickness_m),
                yaw_rad=slot.world_yaw_rad,
            )
            liner_pose = BodyPose(
                pos=(slot.world_xy[0], slot.world_xy[1], slot.surface_z + slot.thickness.thickness_m + 0.0004),
                yaw_rad=slot.world_yaw_rad,
            )
            liner_state = LinerFilmState.ATTACHED
            peel_progress = 0.0
        fresh_pads.append(
            PadObservation(
                pad_id=slot.pad_id,
                thickness=slot.thickness,
                pose=pose,
                liner_pose=liner_pose,
                liner_state=liner_state,
                peel_progress=peel_progress,
            )
        )

    snapshot = SceneSnapshot(
        step_index=300,
        sim_time_s=5.0,
        episode=episode,
        left_arm_q=(0.0,) * 7,
        left_gripper_width=0.035,
        right_arm_q=(0.0,) * 7,
        right_gripper_width=0.035,
        left_tcp_pos=(-0.25, 0.0, 0.25),
        right_tcp_pos=(0.25, 0.0, 0.25),
        damaged_pad_pose=BodyPose(
            pos=(episode.scrap_bin_xy[0] - 0.01, episode.scrap_bin_xy[1], 0.010),
            yaw_rad=0.0,
        ),
        fresh_pads=tuple(fresh_pads),
    )
    safety = SafetyTelemetry(
        peak_die_contact_force_n=0.0,
        peak_vrm_contact_force_n=0.0,
        peak_seating_force_n=4.2,
    )
    return snapshot, safety


def test_seeded_reset_determinism_and_diversity() -> None:
    cfg = TaskCfg()
    ep_a1 = sample_episode_spec(seed=101, cfg=cfg)
    ep_a2 = sample_episode_spec(seed=101, cfg=cfg)
    assert ep_a1 == ep_a2

    # Across a small sweep of seeds we should observe multiple sites, thicknesses, and damage variants
    specs = [sample_episode_spec(seed=s, cfg=cfg) for s in range(20)]
    assert len({e.target_site.site_id for e in specs}) >= 3
    assert len({e.required_thickness for e in specs}) == len(ThicknessSpec)
    assert len({e.damage_variant for e in specs}) >= 3
    # Every episode tray contains all 3 distinct thickness specs in some slot order
    for ep in specs:
        assert {slot.thickness for slot in ep.tray_slots} == set(ThicknessSpec)


def test_rubric_passes_nominal_replacement() -> None:
    ep = sample_episode_spec(seed=7, cfg=TaskCfg())
    snap, safety = _make_nominal_passing_snapshot(ep)
    report = evaluate_rubric(snap, ep, RubricCfg(), safety)

    assert report.passed is True
    assert report.score == 1.0
    assert report.failure_reasons == ()
    assert report.criterion("coverage").value >= 0.90
    assert report.criterion("thickness_match").passed is True
    assert report.criterion("film_peeled").passed is True
    assert report.criterion("damaged_pad_removed").passed is True


def test_rubric_fails_on_wrong_thickness_selected() -> None:
    ep = sample_episode_spec(seed=7, cfg=TaskCfg())
    wrong_thickness = next(t for t in ThicknessSpec if t != ep.required_thickness)
    snap, safety = _make_nominal_passing_snapshot(ep)

    # Swap: keep required pad on tray, put wrong-thickness peeled pad on target site
    site = ep.target_site
    updated = []
    for pad in snap.fresh_pads:
        slot = next(s for s in ep.tray_slots if s.pad_id == pad.pad_id)
        if pad.thickness == wrong_thickness:
            updated.append(
                PadObservation(
                    pad_id=pad.pad_id,
                    thickness=pad.thickness,
                    pose=BodyPose(
                        pos=(site.world_xy[0], site.world_xy[1], site.surface_z + 0.5 * pad.thickness.thickness_m),
                        yaw_rad=site.world_yaw_rad,
                    ),
                    liner_pose=BodyPose(pos=(ep.scrap_bin_xy[0], ep.scrap_bin_xy[1], 0.01), yaw_rad=0.0),
                    liner_state=LinerFilmState.DISCARDED,
                    peel_progress=1.0,
                )
            )
        else:
            updated.append(
                PadObservation(
                    pad_id=pad.pad_id,
                    thickness=pad.thickness,
                    pose=BodyPose(
                        pos=(slot.world_xy[0], slot.world_xy[1], slot.surface_z + 0.5 * slot.thickness.thickness_m),
                        yaw_rad=slot.world_yaw_rad,
                    ),
                    liner_pose=pad.liner_pose,
                    liner_state=LinerFilmState.ATTACHED,
                    peel_progress=0.0,
                )
            )
    bad_snap = SceneSnapshot(**{**snap.__dict__, "fresh_pads": tuple(updated)})
    report = evaluate_rubric(bad_snap, ep, RubricCfg(), safety)

    assert report.passed is False
    assert "thickness_match" in report.failure_reasons
    assert report.criterion("thickness_match").passed is False


def test_rubric_fails_on_unpeeled_release_liner() -> None:
    ep = sample_episode_spec(seed=7, cfg=TaskCfg())
    snap, safety = _make_nominal_passing_snapshot(ep)

    updated = []
    for pad in snap.fresh_pads:
        if pad.thickness == ep.required_thickness:
            updated.append(
                PadObservation(
                    pad_id=pad.pad_id,
                    thickness=pad.thickness,
                    pose=pad.pose,
                    liner_pose=BodyPose(
                        pos=(pad.pose.pos[0], pad.pose.pos[1], pad.pose.pos[2] + 0.0012),
                        yaw_rad=pad.pose.yaw_rad,
                    ),
                    liner_state=LinerFilmState.ATTACHED,
                    peel_progress=0.0,
                )
            )
        else:
            updated.append(pad)
    bad_snap = SceneSnapshot(**{**snap.__dict__, "fresh_pads": tuple(updated)})
    report = evaluate_rubric(bad_snap, ep, RubricCfg(), safety)

    assert report.passed is False
    assert "film_peeled" in report.failure_reasons


def test_rubric_fails_on_misaligned_and_low_coverage_placement() -> None:
    ep = sample_episode_spec(seed=7, cfg=TaskCfg())
    snap, safety = _make_nominal_passing_snapshot(ep)

    updated = []
    for pad in snap.fresh_pads:
        if pad.thickness == ep.required_thickness:
            updated.append(
                PadObservation(
                    pad_id=pad.pad_id,
                    thickness=pad.thickness,
                    pose=BodyPose(
                        pos=(pad.pose.pos[0] + 0.014, pad.pose.pos[1] + 0.009, pad.pose.pos[2]),
                        yaw_rad=pad.pose.yaw_rad + math.radians(28.0),
                    ),
                    liner_pose=pad.liner_pose,
                    liner_state=LinerFilmState.DISCARDED,
                    peel_progress=1.0,
                )
            )
        else:
            updated.append(pad)
    bad_snap = SceneSnapshot(**{**snap.__dict__, "fresh_pads": tuple(updated)})
    report = evaluate_rubric(bad_snap, ep, RubricCfg(), safety)

    assert report.passed is False
    assert "coverage" in report.failure_reasons
    assert "alignment" in report.failure_reasons


def test_rubric_fails_when_damaged_pad_remains_or_die_is_struck() -> None:
    ep = sample_episode_spec(seed=7, cfg=TaskCfg())
    snap, safety = _make_nominal_passing_snapshot(ep)

    site = ep.target_site
    unremoved_snap = SceneSnapshot(
        **{
            **snap.__dict__,
            "damaged_pad_pose": BodyPose(pos=(site.world_xy[0], site.world_xy[1], site.surface_z + 0.001), yaw_rad=0.0),
        }
    )
    bad_safety = SafetyTelemetry(
        peak_die_contact_force_n=12.5,
        peak_vrm_contact_force_n=0.0,
        peak_seating_force_n=4.2,
    )
    report = evaluate_rubric(unremoved_snap, ep, RubricCfg(), bad_safety)

    assert report.passed is False
    assert "damaged_pad_removed" in report.failure_reasons
    assert "no_die_damage" in report.failure_reasons
