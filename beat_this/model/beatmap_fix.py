"""
Beatmap fixing and quality gating for Beat This! predictions.

Turns the beat and downbeat times produced by the peak-picking (or DBN)
postprocessing into a strict 4/4 beatmap tuned for dance music (house, techno,
disco, funk, ...):

- the first beat is a downbeat,
- every beat is present exactly once (doubled hits and subdivisions removed,
  missing beats and beatless breakdowns bridged), tempo drift allowed,
- downbeats fall on every 4th beat with a single consistent bar phase.

Beat times are never shifted: beats are only removed (double hits / subdivisions)
or inserted (gaps). Tracks that do not fit the 4/4 dance-music model (odd meters,
edits that break the bar phase, beatless or badly tracked material) are not
repaired: the input is returned unchanged and the report says why it was rejected.

This module only depends on numpy, so it can be copied into other projects.
"""

import numpy as np

LOCAL_WINDOW = 8  # beats on either side used for the local inter-onset interval
DOUBLE_RATIO = 0.68  # IOI below this fraction of the local IOI -> double hit / subdivision
GAP_RATIO = 1.65  # IOI above this multiple of the local IOI -> missing-beat gap
GAP_TOL_BEATS = 0.25  # tolerance to the nearest whole number of beats
BRIDGE_TEMPO_TOL = 0.03  # max relative tempo change across a bridged breakdown
FRAGMENT_BEATS = 8  # leading/trailing fragments shorter than this are dropped
ISO_HEAL_WINDOW = 4.0  # beats: removed peaks closer than this form a subdivision stretch
PHASE_WINDOW = 16  # beats per window for the local phase agreement
PHASE_STRIDE = 4  # window stride in beats
PHASE_WINDOW_MIN_MARGIN = 0.1  # nats per bar for a window to count
PHASE_EDIT_MIN_WINDOWS = 4  # min confident windows on each side of a phase-breaking edit
PHASE_EDIT_ACC = 0.95  # two-segment accuracy indicating a phase-breaking edit
PHASE_EDIT_GAIN = 0.20  # min accuracy gain of a two-segment edit over a single phase
NEUTRAL_Q = 0.25  # prior downbeat probability for a beat in 4/4

GATE_DEFAULTS = dict(
    min_beats=64,
    ioi_range=(0.30, 0.80),
    max_bridge_beats=64,
    max_unfixed_gaps=0,
    max_isolated_heals=0.03,
    min_phase_margin=0.5,
    min_phase_agreement=0.40,
    max_irregular_bar_share=0.50,
)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _inlier_mean(vals):
    med = float(np.median(vals))
    inliers = vals[np.abs(vals - med) <= 0.12 * med]
    return float(np.mean(inliers)) if len(inliers) else med


def _estimate_local_ioi(times, ioi_range=GATE_DEFAULTS["ioi_range"], window=LOCAL_WINDOW):
    """Estimate the local single-beat IOI at each beat position, robust to
    subdivisions (half/quarter-beat peaks) and multi-beat gaps."""
    ioi = np.diff(times)
    if len(ioi) == 0:
        return np.array([0.5])
    in_range = ioi[(ioi >= ioi_range[0]) & (ioi <= ioi_range[1])]
    if len(in_range) and np.sum(in_range) >= 0.25 * (times[-1] - times[0]):
        global_med = float(np.median(in_range))
    else:
        global_med = float(np.median(ioi))
    single_mask = (ioi >= 0.80 * global_med) & (ioi <= 1.25 * global_med)
    single_idx = np.where(single_mask)[0]
    if len(single_idx) == 0:
        return np.full(len(times), global_med)
    single_vals = ioi[single_idx]
    local_m = np.empty(len(times), dtype=np.float64)
    pos = np.searchsorted(single_idx, np.arange(len(times)))
    for i in range(len(times)):
        c = pos[i]
        lo = max(0, c - window)
        hi = min(len(single_vals), c + window + 1)
        local_m[i] = _inlier_mean(single_vals[lo:hi])
    return local_m


def _remove_doubles(
    times,
    beat_logits=None,
    fps=50,
    ioi_range=GATE_DEFAULTS["ioi_range"],
    max_bridge_beats=GATE_DEFAULTS["max_bridge_beats"],
):
    """Remove double hits and off-beat subdivisions; returns the cleaned times
    and the removed times."""
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    if n < 3:
        return list(times), []
    local_m = _estimate_local_ioi(times, ioi_range=ioi_range)
    ioi = np.diff(times)
    if np.all(ioi >= DOUBLE_RATIO * local_m[:-1]):
        return list(times), []

    if beat_logits is not None and len(beat_logits) > 0:
        frames = np.clip(np.round(times * fps).astype(int), 0, len(beat_logits) - 1)
        logits = np.clip(np.asarray(beat_logits, dtype=np.float64)[frames], -30.0, 30.0)
        p_beat = 1.0 / (1.0 + np.exp(-logits))
        bonus = 0.20 * p_beat + 0.02 * np.clip(logits, 0.0, 12.0)
    else:
        bonus = np.zeros(n, dtype=np.float64)

    reward = 1.0 + bonus
    score = np.full(n, -np.inf, dtype=np.float64)
    back = np.full(n, -1, dtype=int)

    score[0] = reward[0]
    for i in range(1, min(n, FRAGMENT_BEATS)):
        if ioi[i - 1] < DOUBLE_RATIO * local_m[i - 1]:
            score[i] = reward[i] - i * 0.4
        else:
            break

    for i in range(n):
        s_i = score[i]
        if not np.isfinite(s_i):
            continue
        m = local_m[i]
        t_i = times[i]
        max_dt = (max_bridge_beats + 0.5) * m
        found_clean_1 = False
        for j in range(i + 1, n):
            dt = times[j] - t_i
            m_avg = 0.5 * (m + local_m[j])
            r = dt / m_avg
            if j > i + 1 and dt > max_dt:
                break
            if r < DOUBLE_RATIO:
                continue
            k = int(round(r))
            dev = abs(r - k)
            if k == 1 and dev <= 0.22:
                trans_cost = 12.0 * (dev**2)
                if dev < 0.08:
                    found_clean_1 = True
            elif (
                2 <= k <= max_bridge_beats
                and dev <= GAP_TOL_BEATS
                and (k < 3 or abs(m - local_m[j]) / m_avg <= BRIDGE_TEMPO_TOL)
            ):
                trans_cost = 0.20 * (k - 1) + 12.0 * (dev**2)
            elif r <= GAP_RATIO:
                trans_cost = 70.0 + 4.0 * ((r - 1.0) ** 2)
            elif j == i + 1:
                trans_cost = 70.0
            else:
                continue
            cand = s_i - trans_cost + reward[j]
            if cand > score[j]:
                score[j] = cand
                back[j] = i
            if found_clean_1 and r > 2.5:
                break

    best_end = n - 1
    best_end_score = score[n - 1]
    for i in range(n - 2, max(-1, n - 1 - FRAGMENT_BEATS), -1):
        if ioi[i] < DOUBLE_RATIO * local_m[i]:
            cand = score[i] - (n - 1 - i) * 0.4
            if cand > best_end_score:
                best_end_score = cand
                best_end = i
        else:
            break

    path = []
    cur = best_end
    while cur != -1:
        path.append(cur)
        cur = back[cur]
    path = path[::-1]
    path_set = set(path)
    kept = [float(times[i]) for i in path]
    removed = [float(times[i]) for i in range(n) if i not in path_set]
    return kept, removed


def _bridge_gaps(times, max_bridge_beats, ioi_range=GATE_DEFAULTS["ioi_range"]):
    """
    Fill gaps with evenly spaced beats. Returns a list of segments separated by
    gaps that could not be bridged. Each segment is a dict with the beat times,
    an `inserted` flag per beat, and the number of filled (single missing beat)
    and bridged (longer gap) beats.
    """
    times = np.asarray(times, dtype=np.float64)
    ioi = np.diff(times)
    local_m = _estimate_local_ioi(times, ioi_range=ioi_range)
    global_med = float(np.median(local_m))
    single_idx = np.where((ioi >= 0.80 * global_med) & (ioi <= 1.25 * global_med))[0]
    single_vals = ioi[single_idx]
    segments = []
    seg = dict(times=[float(times[0])], inserted=[False], filled=0, bridged=0)
    for i, gap in enumerate(ioi):
        local = float(local_m[i])
        if gap > GAP_RATIO * local:
            c_left = int(np.searchsorted(single_idx, i, side="left"))
            c_right = int(np.searchsorted(single_idx, i, side="right"))
            left_s = single_vals[max(0, c_left - LOCAL_WINDOW) : c_left]
            right_s = single_vals[c_right : min(len(single_vals), c_right + LOCAL_WINDOW)]
            left_raw = ioi[max(0, i - LOCAL_WINDOW) : i]
            right_raw = ioi[i + 1 : i + 1 + LOCAL_WINDOW]
            refs = []
            for s_vals, r_vals in ((left_s, left_raw), (right_s, right_raw)):
                if len(s_vals) >= 2:
                    refs.append(float(np.median(s_vals)))
                elif len(r_vals):
                    refs.append(float(np.median(r_vals)))
            r = gap / local
            k = int(round(r))
            ok = 2 <= k <= max_bridge_beats and abs(r - k) <= GAP_TOL_BEATS
            if ok and k >= 3 and len(refs) == 2:
                # a tempo change across a long breakdown cannot be placed
                ok = abs(refs[0] - refs[1]) / local <= BRIDGE_TEMPO_TOL
            if ok:
                prev = float(times[i])
                for j in range(1, k):
                    seg["times"].append(prev + gap * j / k)
                    seg["inserted"].append(True)
                if k == 2:
                    seg["filled"] += 1
                else:
                    seg["bridged"] += k - 1
            else:
                segments.append(seg)
                seg = dict(times=[], inserted=[], filled=0, bridged=0)
        seg["times"].append(float(times[i + 1]))
        seg["inserted"].append(False)
    segments.append(seg)
    return segments


def _count_isolated_doubles(removed, median_ioi):
    """Count removed peaks that are isolated rather than part of a subdivision stretch."""
    if len(removed) <= 1 or not median_ioi or median_ioi <= 0:
        return int(len(removed))
    rem = np.sort(np.asarray(removed, dtype=np.float64))
    gaps = np.diff(rem)
    left_gap = np.concatenate([[np.inf], gaps])
    right_gap = np.concatenate([gaps, [np.inf]])
    return int(np.sum(np.minimum(left_gap, right_gap) > ISO_HEAL_WINDOW * median_ioi))


def _downbeat_evidence(times, inserted, beat_logits, downbeat_logits, fps):
    """Probability-like evidence q that each beat is a downbeat."""
    p_beat = _sigmoid(np.asarray(beat_logits, dtype=np.float64))
    dl_arr = np.asarray(downbeat_logits, dtype=np.float64)
    p_down = _sigmoid(dl_arr)
    n_frames = len(p_beat)
    n = len(times)
    q = np.full(n, NEUTRAL_Q)
    if n_frames == 0 or n == 0:
        return q
    frames = np.clip(np.round(np.asarray(times) * fps).astype(int), 0, n_frames - 1)
    dl_beat = np.full(n, -100.0)
    for i, f in enumerate(frames):
        if inserted[i]:
            continue
        lo, hi = max(0, f - 1), min(n_frames, f + 2)
        pb = float(p_beat[lo:hi].max())
        pd = float(p_down[lo:hi].max())
        dl_beat[i] = float(dl_arr[lo:hi].max())
        w = min(max(pb / 0.5, 0.0), 1.0)
        c = pd / max(pb, 1e-9)
        q[i] = w * c + (1 - w) * NEUTRAL_Q
    # Within any 4/4 bar, a secondary peak within +-2 beats of a stronger downbeat is not a downbeat
    for i in range(n):
        if inserted[i]:
            continue
        lo, hi = max(0, i - 2), min(n, i + 3)
        if dl_beat[i] < np.max(dl_beat[lo:hi]):
            q[i] = 0.05
    return np.clip(q, 0.05, 0.95)


def _rotation_scores(e_down, e_other, idx):
    """Score of each 4/4 rotation r (downbeats where idx % 4 == r)."""
    total_other = e_other.sum()
    scores = np.empty(4)
    for r in range(4):
        m = idx % 4 == r
        scores[r] = e_down[m].sum() + total_other - e_other[m].sum()
    return scores


def _margin(scores):
    s = np.sort(scores)
    return float(s[-1] - s[-2])


def _phase_agreement(e_down, e_other, global_rot):
    """Share of confident 4-bar windows agreeing with the global phase, and
    whether a single permanent phase-breaking edit explains the track."""
    n = len(e_down)
    idx = np.arange(n)
    winners = []
    for s in range(0, n - PHASE_WINDOW + 1, PHASE_STRIDE):
        sl = slice(s, s + PHASE_WINDOW)
        scores = _rotation_scores(e_down[sl], e_other[sl], idx[sl])
        if _margin(scores) / (PHASE_WINDOW / 4) <= PHASE_WINDOW_MIN_MARGIN:
            continue
        winners.append(int(np.argmax(scores)))
    if not winners:
        return 0.0, False
    w = np.asarray(winners)
    nw = len(w)
    agreement = float(np.mean(w == global_rot))
    has_phase_edit = False
    if nw >= 2 * PHASE_EDIT_MIN_WINDOWS:
        best_two_seg = 0.0
        for sp in range(PHASE_EDIT_MIN_WINDOWS, nw - PHASE_EDIT_MIN_WINDOWS + 1):
            r1 = int(np.bincount(w[:sp], minlength=4).argmax())
            r2 = int(np.bincount(w[sp:], minlength=4).argmax())
            if r1 != r2:
                acc = float(np.sum(w[:sp] == r1) + np.sum(w[sp:] == r2)) / nw
                if acc > best_two_seg:
                    best_two_seg = acc
        if best_two_seg >= PHASE_EDIT_ACC and (best_two_seg - agreement) >= PHASE_EDIT_GAIN:
            has_phase_edit = True
    return agreement, has_phase_edit


def _meter_signals(times, raw_downbeats, q=None):
    """Meter mode and share of irregular bars from the raw model downbeats,
    indexed on the healed beats."""
    times = np.asarray(times)
    if len(times) < 2 or len(raw_downbeats) == 0:
        return None, 0.0
    half = 0.5 * float(np.median(np.diff(times)))
    db = np.asarray(raw_downbeats, dtype=np.float64)
    db = db[(db >= times[0] - half) & (db <= times[-1] + half)]
    if len(db) < 2:
        return None, 0.0
    pos = np.searchsorted(times, db).clip(1, len(times) - 1)
    nearest = np.where(
        np.abs(times[pos - 1] - db) <= np.abs(times[pos] - db), pos - 1, pos
    )
    nearest = np.unique(nearest)
    # Consecutive or 2-beat-apart raw downbeat triggers are within-bar double fires, not 1/4 or 2/4 bars
    if q is not None and len(nearest) >= 2:
        kept = [int(nearest[0])]
        for idx in nearest[1:]:
            idx = int(idx)
            if idx - kept[-1] < 3:
                if q[idx] > q[kept[-1]]:
                    kept[-1] = idx
            else:
                kept.append(idx)
        nearest = np.asarray(kept, dtype=int)
    gaps = np.diff(nearest)
    if len(gaps) == 0:
        return None, 0.0
    meter_mode = int(np.bincount(gaps).argmax())
    irregular = float(np.mean((gaps <= 0) | (gaps % 4 != 0)))
    return meter_mode, irregular


def fix_beatmap(
    beats,
    downbeats,
    beat_logits,
    downbeat_logits,
    fps=50,
    *,
    min_beats=GATE_DEFAULTS["min_beats"],
    ioi_range=GATE_DEFAULTS["ioi_range"],
    max_bridge_beats=GATE_DEFAULTS["max_bridge_beats"],
    max_unfixed_gaps=GATE_DEFAULTS["max_unfixed_gaps"],
    max_isolated_heals=GATE_DEFAULTS["max_isolated_heals"],
    min_phase_margin=GATE_DEFAULTS["min_phase_margin"],
    min_phase_agreement=GATE_DEFAULTS["min_phase_agreement"],
    max_irregular_bar_share=GATE_DEFAULTS["max_irregular_bar_share"],
):
    """
    Fix a beatmap to strict 4/4 starting on a downbeat, or reject it.

    Args:
        beats (array): beat times in seconds (from the postprocessor).
        downbeats (array): downbeat times in seconds (from the postprocessor).
        beat_logits (array): framewise beat logits of the piece (unpadded).
        downbeat_logits (array): framewise downbeat logits of the piece (unpadded).
        fps (int): frame rate of the logits.
        Remaining keyword arguments are the quality gates, see GATE_DEFAULTS.

    Returns:
        beats (np.ndarray), downbeats (np.ndarray), report (dict).
        If report["status"] == "rejected", beats and downbeats are the
        unchanged inputs and report["reasons"] lists the failed gates.
    """
    raw_beats = np.asarray(beats, dtype=np.float64)
    raw_downbeats = np.asarray(downbeats, dtype=np.float64)
    report = dict(
        status="ok",
        reasons=[],
        n_beats=0,
        n_bars=0,
        dropped_leading=0,
        dropped_trailing=0,
        dropped_pickup=0,
        doubles=0,
        filled=0,
        bridged=0,
        unfixed_gaps=0,
        median_ioi=None,
        phase_margin=0.0,
        phase_agreement=0.0,
        meter_mode=None,
        irregular_bar_share=0.0,
    )

    def reject(*reasons):
        report["status"] = "rejected"
        report["reasons"] = list(dict.fromkeys(report["reasons"] + list(reasons)))
        return raw_beats, raw_downbeats, report

    if len(raw_downbeats) == 0:
        report["reasons"].append("no_downbeats")
    times = np.unique(raw_beats)
    if len(times) < 4:
        report["n_beats"] = int(len(times))
        return reject("too_few_beats")

    # 1+2. remove double hits / subdivisions, bridge gaps, trim short leading/trailing fragments
    deduped, removed = _remove_doubles(
        times,
        beat_logits=beat_logits,
        fps=fps,
        ioi_range=ioi_range,
        max_bridge_beats=max_bridge_beats,
    )
    segments = _bridge_gaps(deduped, max_bridge_beats, ioi_range=ioi_range)
    # scattered hits in a beatless intro/outro can form several tiny fragments
    while len(segments) > 1 and len(segments[0]["times"]) < FRAGMENT_BEATS:
        report["dropped_leading"] += len(segments.pop(0)["times"])
    while len(segments) > 1 and len(segments[-1]["times"]) < FRAGMENT_BEATS:
        report["dropped_trailing"] += len(segments.pop(-1)["times"])
    report["unfixed_gaps"] = len(segments) - 1
    healed = np.array([t for s in segments for t in s["times"]])
    inserted = np.array([f for s in segments for f in s["inserted"]], dtype=bool)
    report["filled"] = sum(s["filled"] for s in segments)
    report["bridged"] = sum(s["bridged"] for s in segments)
    removed = np.asarray(removed, dtype=np.float64)
    in_span_removed = (
        removed[(removed >= healed[0]) & (removed <= healed[-1])]
        if len(healed)
        else np.array([], dtype=np.float64)
    )
    report["doubles"] = int(len(in_span_removed))
    if len(healed) < 4:
        report["n_beats"] = int(len(healed))
        return reject("too_few_beats")

    # 3+4. downbeat evidence and a single global 4/4 phase
    q = _downbeat_evidence(healed, inserted, beat_logits, downbeat_logits, fps)
    e_down = np.log(q / NEUTRAL_Q)
    e_other = np.log((1 - q) / (1 - NEUTRAL_Q))
    idx = np.arange(len(healed))
    scores = _rotation_scores(e_down, e_other, idx)
    rot = int(np.argmax(scores))
    report["phase_margin"] = _margin(scores) / max(1.0, len(healed) / 4.0)

    # 5. consistency checks
    agreement, has_phase_edit = _phase_agreement(e_down, e_other, rot)
    report["phase_agreement"] = agreement
    meter_mode, irregular = _meter_signals(healed, raw_downbeats, q)
    report["meter_mode"] = meter_mode
    report["irregular_bar_share"] = irregular

    # 6. start on a downbeat
    report["dropped_pickup"] = rot
    out_beats = healed[rot:]
    out_downbeats = out_beats[::4]
    n_beats = len(out_beats)
    report["n_beats"] = int(n_beats)
    report["n_bars"] = int(len(out_downbeats))
    median_ioi = float(np.median(np.diff(out_beats))) if n_beats > 1 else 0.0
    report["median_ioi"] = median_ioi
    iso_doubles = _count_isolated_doubles(in_span_removed, median_ioi)

    # 7. hardgate
    reasons = []
    if n_beats < min_beats:
        reasons.append("too_few_beats")
    if not ioi_range[0] <= median_ioi <= ioi_range[1]:
        reasons.append("tempo_octave_suspect")
    if report["unfixed_gaps"] > max_unfixed_gaps:
        reasons.append("unfixed_gaps")
    if (iso_doubles + report["filled"]) / max(n_beats, 1) > max_isolated_heals:
        reasons.append("too_many_heals")
    if report["phase_margin"] < min_phase_margin:
        reasons.append("low_phase_margin")
    if agreement < min_phase_agreement or has_phase_edit:
        reasons.append("low_phase_agreement")
    if meter_mode is not None and meter_mode % 4 != 0:
        reasons.append("non_4_4_meter")
    if irregular > max_irregular_bar_share:
        reasons.append("irregular_bars")
    if reasons or report["reasons"]:
        return reject(*reasons)
    return out_beats, out_downbeats, report
