"""
Tests for the beatmap fixer and quality gate, on synthetic dance-music-like
predictions (Gaussian logit bumps at the true beat/downbeat times, 50 fps),
passed through the real peak-picking postprocessing.
"""

import json

import numpy as np
import pytest
import torch

from beat_this.model.beatmap_fix import fix_beatmap
from beat_this.model.postprocessor import Postprocessor

FPS = 50


def make_logits(beat_times, downbeat_times, duration=None, base=-8.0, amp=14.0):
    duration = duration or (max(beat_times) + 2.0)
    frames = np.arange(int(duration * FPS))

    def bumps(times):
        logits = np.full(len(frames), base)
        for t in times:
            logits = np.maximum(
                logits, base + amp * np.exp(-0.5 * (frames - t * FPS) ** 2)
            )
        return torch.tensor(logits, dtype=torch.float32)

    return bumps(beat_times), bumps(downbeat_times)


def steady(n, bpm=124.0, start=1.0):
    return start + np.arange(n) * 60.0 / bpm


def run(beat_times, downbeat_times, duration=None, **kw):
    beat_logits, downbeat_logits = make_logits(beat_times, downbeat_times, duration)
    pp = Postprocessor(clean=True, **kw)
    beats, downbeats = pp(beat_logits, downbeat_logits)
    raw = Postprocessor(clean=False)(beat_logits, downbeat_logits)
    return beats, downbeats, pp.last_report, raw


def assert_strict_44(beats, downbeats):
    assert beats[0] == downbeats[0]
    np.testing.assert_array_equal(downbeats, beats[::4])
    assert np.all(np.diff(beats) > 0)


def assert_matches(found, truth, tol=0.011):
    assert len(found) == len(truth)
    assert np.max(np.abs(np.asarray(found) - truth)) <= tol


@pytest.mark.parametrize("pickup", [0, 1, 2, 3])
def test_pickup_dropped_and_starts_on_one(pickup):
    t = steady(160)
    beats, downbeats, report, _ = run(t, t[pickup::4])
    assert report["status"] == "ok", report
    assert report["dropped_pickup"] == pickup
    assert_strict_44(beats, downbeats)
    assert_matches(beats, t[pickup:])
    json.dumps(report)  # serializable


def test_breakdown_without_beats_is_bridged():
    t = steady(200)
    keep = np.ones(len(t), bool)
    keep[80:112] = False  # 32 beats (8 bars) without any activation
    beats, downbeats, report, _ = run(t[keep], t[::4][keep[::4]])
    assert report["status"] == "ok", report
    assert report["bridged"] == 32
    assert_strict_44(beats, downbeats)
    assert_matches(beats, t)


def test_tempo_change_across_breakdown_is_rejected():
    a = steady(80, bpm=120.0)
    b = a[-1] + 16.0 + np.arange(80) * 60.0 / 128.0
    t = np.concatenate([a, b])
    beats, downbeats, report, raw = run(t, t[::4])
    assert report["status"] == "rejected"
    assert "unfixed_gaps" in report["reasons"]
    np.testing.assert_array_equal(beats, raw[0])
    np.testing.assert_array_equal(downbeats, raw[1])


def test_drifting_tempo_keeps_all_beats():
    k = np.arange(256)
    ioi = 60.0 / (112.0 * (1 + 0.03 * np.sin(2 * np.pi * k / 64)))
    t = 1.0 + np.concatenate([[0], np.cumsum(ioi[:-1])])
    beats, downbeats, report, _ = run(t, t[::4])
    assert report["status"] == "ok", report
    assert report["doubles"] == report["filled"] == report["bridged"] == 0
    assert_matches(beats, t)


def test_double_hit_and_missing_beat_are_repaired():
    t = steady(256)
    observed = np.sort(np.concatenate([np.delete(t, 101), [t[50] + 0.12]]))
    beats, downbeats, report, _ = run(observed, t[::4])
    assert report["status"] == "ok", report
    assert report["doubles"] == 1
    assert report["filled"] == 1
    assert_strict_44(beats, downbeats)
    assert_matches(beats, t)


def test_scattered_intro_hits_are_dropped():
    t = steady(160, start=15.0)
    intro = np.array([0.3, 1.1, 2.6, 3.0])
    beats, downbeats, report, _ = run(np.concatenate([intro, t]), t[::4])
    assert report["status"] == "ok", report
    assert report["dropped_leading"] == 4
    assert_matches(beats, t)


def test_missing_raw_downbeat_is_not_irregular():
    t = steady(160)
    db = np.delete(t[::4], 20)  # one downbeat peak missing -> raw gap of 8 beats
    beats, downbeats, report, _ = run(t, db)
    assert report["status"] == "ok", report
    assert report["irregular_bar_share"] == 0.0
    assert_matches(downbeats, t[::4])


def test_double_next_to_downbeat_makes_no_false_bar():
    t = steady(160)
    observed = np.sort(np.concatenate([t, [t[40] + 0.12]]))
    beats, downbeats, report, _ = run(observed, t[::4])
    assert report["status"] == "ok", report
    assert report["irregular_bar_share"] == 0.0
    assert_matches(beats, t)


@pytest.mark.parametrize("edit_at", [128, 192])
def test_edit_breaking_bar_phase_is_rejected(edit_at):
    t = steady(256)
    db = np.concatenate([t[0:edit_at:4], t[edit_at + 1 :: 4]])  # phase jumps a beat
    _, _, report, _ = run(t, db)
    assert report["status"] == "rejected"
    assert "low_phase_agreement" in report["reasons"]


def test_three_four_is_rejected():
    t = steady(192)
    _, _, report, _ = run(t, t[::3])
    assert report["status"] == "rejected"
    assert "non_4_4_meter" in report["reasons"]


def test_half_tempo_is_rejected():
    t = steady(128, bpm=64.0)
    _, _, report, _ = run(t, t[::4])
    assert report["status"] == "rejected"
    assert "tempo_octave_suspect" in report["reasons"]


def test_no_downbeats_is_rejected():
    t = steady(160)
    _, _, report, _ = run(t, [])
    assert report["status"] == "rejected"
    assert "no_downbeats" in report["reasons"]


def test_too_short_is_rejected():
    t = steady(40)
    _, _, report, _ = run(t, t[::4])
    assert report["status"] == "rejected"
    assert "too_few_beats" in report["reasons"]


def test_clean_false_has_no_report_and_batched_reports():
    t = steady(160)
    bl, dl = make_logits(t, t[2::4])
    pp = Postprocessor(clean=False)
    pp(bl, dl)
    assert pp.last_report is None
    pp = Postprocessor()
    beats, downbeats = pp(torch.stack([bl, bl]), torch.stack([dl, dl]))
    assert isinstance(pp.last_report, list) and len(pp.last_report) == 2
    assert all(r["status"] == "ok" for r in pp.last_report)
    np.testing.assert_array_equal(beats[0], beats[1])


def test_unknown_gate_argument():
    with pytest.raises(TypeError):
        Postprocessor(min_beatz=3)


def test_fix_beatmap_direct_numpy():
    t = steady(160)
    bl, dl = make_logits(t, t[::4])
    raw_b, raw_d = Postprocessor(clean=False)(bl, dl)
    beats, downbeats, report = fix_beatmap(raw_b, raw_d, bl.numpy(), dl.numpy())
    assert report["status"] == "ok"
    assert_strict_44(beats, downbeats)


def test_half_beat_subdivision_stretch_is_repaired():
    t = steady(256, bpm=120.0)
    sub = t[80:112] + 0.25  # 32 eighth-note subdivisions (0.24s / 0.26s at 50 fps)
    bl, dl = make_logits(t, t[::4])
    bl_sub, _ = make_logits(sub, [], duration=max(t) + 2.0, amp=11.0)
    bl = torch.maximum(bl, bl_sub)
    pp = Postprocessor(clean=True)
    beats, downbeats = pp(bl, dl)
    report = pp.last_report
    assert report["status"] == "ok", report
    assert report["unfixed_gaps"] == 0
    assert report["doubles"] == 32
    assert_strict_44(beats, downbeats)
    assert_matches(beats, t)


def test_consecutive_downbeat_double_triggers_are_suppressed():
    t = steady(160, bpm=120.0)
    bl, dl = make_logits(t, t[::4], amp=14.0)
    # Secondary downbeat peaks on beat 2 of every second bar
    _, dl_sec = make_logits(t, t[1::8], duration=max(t) + 2.0, amp=10.5)
    dl = torch.maximum(dl, dl_sec)
    pp = Postprocessor(clean=True)
    beats, downbeats = pp(bl, dl)
    report = pp.last_report
    assert report["status"] == "ok", report
    assert report["irregular_bar_share"] == 0.0
    assert_strict_44(beats, downbeats)
    assert_matches(downbeats, t[::4])
