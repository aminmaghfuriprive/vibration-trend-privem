"""Vibration trend classification + onset estimation (make.fun, program/v1).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) and
writes {"label": ..., "onset_time": ...} to the matching .out in
MAKEFUN_OUTPUT_DIR (default /output). Stdlib only, deterministic.
"""
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    ys = [math.log10(max(v, 1e-12)) for v in vs]

    # ---- active readings: drop the low inactive-floor cluster ----------
    # Candidate splits are the gaps in sorted log-values, tried largest
    # first. A low side is floor when it is tiny in absolute terms (all
    # example floors are <= 0.16 while active baselines are >= 0.3) or the
    # gap is huge and active readings surround the low cluster in time
    # (a genuine step's low regime sits at the start, unsurrounded).
    order = sorted(range(n), key=lambda i: ys[i])
    sy = [ys[i] for i in order]
    gaps = sorted(((sy[k + 1] - sy[k], k) for k in range(n - 1)),
                  reverse=True)
    active = list(range(n))
    for gap, k in gaps[:8]:
        if gap < 0.15:
            break
        low_idx = order[:k + 1]
        high_idx = order[k + 1:]
        if not high_idx:
            continue
        low_max_v = max(vs[i] for i in low_idx)
        t_lo_min = min(ts[i] for i in low_idx)
        t_lo_max = max(ts[i] for i in low_idx)
        surrounded = (any(ts[i] < t_lo_min for i in high_idx)
                      and any(ts[i] > t_lo_max for i in high_idx))
        if low_max_v <= 0.2 or (gap >= 0.5 and surrounded):
            keep = [False] * n
            for i in high_idx:
                keep[i] = True
            active = [i for i in range(n) if keep[i]]
            break

    at = [ts[i] for i in active]
    ay = [ys[i] for i in active]
    na = len(active)
    # ---- rules A / B (glitches still count as active) -------------------
    if na < 15 or (na and at[-1] - at[0] < 14.0):
        return "insufficient_data", None

    # ---- drop isolated glitches (shape analysis only) -------------------
    clean = []
    m = len(active)
    for j in range(m):
        y = ay[j]
        prevs = ay[max(0, j - 3):j]
        nexts = ay[j + 1:j + 4]
        if prevs and nexts:
            pm, nm = median(prevs), median(nexts)
            if abs(pm - nm) <= 0.30 and abs(y - pm) > 0.5 and abs(y - nm) > 0.5:
                continue
        elif prevs and len(prevs) >= 2:
            if abs(y - median(prevs)) > 0.6:
                continue
        elif nexts and len(nexts) >= 2:
            if abs(y - median(nexts)) > 0.6:
                continue
        clean.append(j)
    if len(clean) < 10:  # too aggressive; fall back to all active
        clean = list(range(m))
    ct = [at[j] for j in clean]
    cy = [ay[j] for j in clean]
    nc = len(clean)
    span = ct[-1] - ct[0]

    # ---- binned time profile -------------------------------------------
    width = max(3.0, min(10.0, span / 12.0)) if span > 0 else 3.0

    def make_prof(ys):
        bins = {}
        for t, y in zip(ct, ys):
            b = int((t - ct[0]) // width)
            bins.setdefault(b, []).append(y)
        pr = []
        for k in sorted(bins):
            if len(bins[k]) >= 2:
                pr.append((ct[0] + (k + 0.5) * width, median(bins[k]),
                           len(bins[k])))
        if len(pr) < 3:  # very sparse: use the whole series as one profile
            pr = [(ct[0], median(ys), nc)]
        return pr

    prof = make_prof(cy)
    levels = [p[1] for p in prof]

    # ---- normalize alternating operating levels -----------------------
    # Two recurring operating levels (gap ~0.3-0.5 dex) make the high
    # blocks look like a change: they inflate b0, fire the onset trigger
    # at the first high block, and then fail confirmation, so a real
    # change on top of the levels is lost (probe: step-2lev, rise-2lev,
    # rise-2lev-strong, 6/6 across two seeds). Detect the alternation in
    # the profile (several large successive jumps that keep changing
    # sign — a single step or spike only makes one or two); if present,
    # estimate the level gap and subtract it from the high-phase
    # readings, then rebuild the profile from the normalized series.
    # Phase comes from the interpolated low track (local minima of the
    # profile), which follows the genuine change, so a high-phase reading
    # stays high-phase and a low-phase reading stays low-phase even
    # after a step or during a rise. No alternation -> nothing changes.
    diffs = [levels[i + 1] - levels[i] for i in range(len(levels) - 1)]
    big = [d for d in diffs if abs(d) >= 0.18]
    alts = sum(1 for a, b in zip(big, big[1:]) if (a > 0) != (b > 0))
    # A second, reading-level detector: consecutive readings (<= 3 days
    # apart) that jump by >= 0.18 dex. Level boundaries make several such
    # jumps that keep changing sign; a single step or spike makes one or
    # two. (The profile detector above can miss the alternation when
    # random reading placement makes some bins mostly one phase, as in
    # rise-2lev seed 777: profile diffs only alternate twice, but the
    # reading jumps alternate four times.)
    jumps = [cy[i + 1] - cy[i] for i in range(nc - 1)
             if 0 < ct[i + 1] - ct[i] <= 3.0 and abs(cy[i + 1] - cy[i]) >= 0.18]
    alts_j = sum(1 for a, b in zip(jumps, jumps[1:]) if (a > 0) != (b > 0))
    # The median jump must be clearly gap-sized (>= 0.25 dex): a noisy
    # spike makes several small jumps (~0.2 dex) that alternate, but its
    # median is below a real level gap (0.34/0.48 dex). (dev-7: five
    # jumps of 0.19-0.24 dex, median 0.21 — a spike, not levels.)
    jump_med = median([abs(x) for x in jumps]) if jumps else 0.0
    if len(levels) >= 6 and ((len(big) >= 4 and alts >= 3)
                             or (len(jumps) >= 4 and alts_j >= 3
                                 and jump_med >= 0.25)):
        low_i = [i for i in range(len(levels))
                 if (i == 0 or levels[i] <= levels[i - 1])
                 and (i == len(levels) - 1 or levels[i] <= levels[i + 1])]
        if len(low_i) >= 3:
            lt = [prof[i][0] for i in low_i]
            ll = [levels[i] for i in low_i]
            lev_max = max(levels)

            def low_track(t):
                if t <= lt[0]:
                    return ll[0]
                if t >= lt[-1]:
                    if len(lt) >= 2 and lt[-1] > lt[-2]:
                        s = (ll[-1] - ll[-2]) / (lt[-1] - lt[-2])
                        return min(ll[-1] + s * (t - lt[-1]), lev_max)
                    return ll[-1]
                for j in range(len(lt) - 1):
                    if lt[j] <= t <= lt[j + 1]:
                        f = (t - lt[j]) / (lt[j + 1] - lt[j])
                        return ll[j] + f * (ll[j + 1] - ll[j])
                return ll[-1]

            d = [cy[j] - low_track(ct[j]) for j in range(nc)]
            up = [x for x in d if x > 0.15]
            gap = median(up) if len(up) >= 10 else 0.0
            if not 0.20 <= gap <= 0.80:
                gap = median([abs(x) for x in big])
            # Confirm the two-level structure before touching anything:
            # a substantial share of readings must sit in the upper
            # cluster. (A plain step or spike can fake a few large jumps,
            # but only ~20% of its readings sit above the low track,
            # versus ~50% for a real two-level series.)
            if 0.20 <= gap <= 0.80 and len(up) >= 0.25 * nc:
                cy = [cy[j] - gap if d[j] > gap / 2.0 else cy[j]
                      for j in range(nc)]
                prof = make_prof(cy)
                levels = [p[1] for p in prof]
    # baseline: median of the lowest half of bins (robust to cycle troughs
    # and to a change occupying most of the series), refined to the bins
    # before the first departure bin / biggest jump.
    half = sorted(levels)[:max(1, (len(levels) + 1) // 2)]
    b0a = median(half)
    first_dep_i = next((i for i, lv in enumerate(levels)
                        if lv > b0a + 0.05), len(levels))
    if first_dep_i >= len(levels):
        jump_i = max(range(len(levels) - 1),
                     key=lambda i: levels[i + 1] - levels[i],
                     default=-1)
        if jump_i >= 0 and levels[jump_i + 1] - levels[jump_i] >= 0.08:
            first_dep_i = jump_i + 1
    if 2 <= first_dep_i < len(levels):
        b0 = median(levels[:first_dep_i])
    elif first_dep_i == len(levels) and len(levels) >= 2:
        b0 = median(levels)
    else:
        b0 = b0a
    bpeak = max(levels)
    bend = median(levels[-2:]) if len(levels) >= 2 else levels[-1]
    peak_i = levels.index(bpeak)
    up1 = max((levels[i + 1] - levels[i] for i in range(len(levels) - 1)),
              default=0.0)
    up2 = max((levels[i + 2] - levels[i] for i in range(len(levels) - 2)),
              default=0.0)
    # rolling 5-reading median: catches short spikes a time bin dilutes
    roll = []
    for i in range(nc):
        roll.append(median(cy[max(0, i - 2):i + 3]))
    rpeak = max(roll)
    rpeak_i = roll.index(rpeak)
    rpeak_t = ct[rpeak_i]
    depart = (up1 >= 0.08 or up2 >= 0.10 or bend - b0 >= 0.15
              or bpeak - b0 >= 0.20 or rpeak - b0 >= 0.15)

    # ---- rule C: clear upward departure only at the very end -----------
    def rule_c():
        # elevated tail readings (consecutive from the end, glitch-free)
        cnt = 0
        while cnt < nc and cy[nc - 1 - cnt] > b0 + 0.12:
            cnt += 1
        if cnt < 2 or cnt > 5:
            return False
        first = ct[nc - cnt]
        pre_i = nc - cnt - 1
        if pre_i < 0:
            return False
        t_pre = ct[pre_i]
        tail_level = median(cy[nc - cnt:])
        # a return to an earlier high regime does not trigger C
        if tail_level <= max(levels[:-1]) + 0.05 and len(levels) > 1:
            return False
        # active timestamps (glitches included) for the time math
        t_last = at[-1]
        ai = [i for i, t in enumerate(at) if t <= t_pre]
        a_first = [i for i, t in enumerate(at) if t >= first]
        if not ai or not a_first:
            return False
        t_pre_a = at[ai[-1]]
        t_first_a = at[a_first[0]]
        tail_time = t_last - 0.5 * (t_pre_a + t_first_a)
        return tail_time < 7.0

    if not depart:
        return ("insufficient_data", None) if rule_c() else ("no_change", None)

    # ---- fit step vs hinge (linear rise) around the departure ----------
    dep_i = next((i for i, lv in enumerate(levels) if lv > b0 + 0.08),
                 peak_i)
    t_dep = prof[dep_i][0]
    w0 = max(ct[0], t_dep - 20.0)
    w1 = min(ct[-1], t_dep + 30.0)
    reg = [j for j in range(nc) if w0 <= ct[j] <= w1]
    if len(reg) < 8:
        reg = list(range(nc))

    def subsample(seq, lo, hi, k):
        # up to k evenly spaced entries of seq[lo:hi], without copying it
        m = hi - lo
        if m <= k:
            return list(seq[lo:hi])
        step = m / float(k)
        return [seq[lo + int(i * step)] for i in range(k)]

    def fit_step(cands):
        # cands are positions p into reg; pre = reg[:p], post = reg[p:]
        best = None
        nr = len(reg)
        for p in cands:
            if p < 3 or nr - p < 3:
                continue
            pre = subsample(reg, 0, p, 40)
            post = subsample(reg, p, nr, 40)
            l1, l2 = median([cy[j] for j in pre]), median([cy[j] for j in post])
            loss = (sum(abs(cy[j] - l1) for j in pre)
                    + sum(abs(cy[j] - l2) for j in post)) / (len(pre) + len(post))
            if best is None or loss < best[0]:
                best = (loss, ct[reg[p]], reg[p])
        return best

    def fit_hinge(cands):
        best = None
        nr = len(reg)
        for p in cands:
            if p < 3 or nr - p < 3:
                continue
            pre = subsample(reg, 0, p, 40)
            post = subsample(reg, p, nr, 40)
            l1 = median([cy[j] for j in pre])
            num = den = 0.0
            for j in post:
                d = ct[j] - ct[reg[p]]
                num += d * (cy[j] - l1)
                den += d * d
            s = max(0.0, num / den) if den > 0 else 0.0
            tau = ct[reg[p]]
            loss = (sum(abs(cy[j] - l1) for j in pre)
                    + sum(abs(cy[j] - (l1 + s * (ct[j] - tau)))
                          for j in post)) / (len(pre) + len(post))
            if best is None or loss < best[0]:
                best = (loss, tau, reg[p])
        return best

    # coarse candidate positions only (<= 60): the fit only compares the
    # step vs hinge models, it does not need sub-day tau precision
    cand_all = list(range(len(reg)))
    step_idx = max(1, len(cand_all) // 60)
    coarse = cand_all[::step_idx]
    fs = fit_step(coarse)
    fh = fit_hinge(coarse)
    if fs is None or fh is None:
        return ("insufficient_data", None) if rule_c() else ("no_change", None)

    # ---- spike? sustained peak level, then recovery toward baseline -----
    # peak_level is the median rolling level around the peak (a single noise
    # excursion does not count); the elevation must last >= 1.5 days (a
    # restart transient of ~1 day is not a spike).
    pk = [r for t, r in zip(ct, roll) if rpeak_t - 2.0 <= t <= rpeak_t + 2.0]
    peak_level = median(pk) if pk else rpeak
    lo_i = rpeak_i
    while lo_i - 1 >= 0 and roll[lo_i - 1] > b0 + 0.08:
        lo_i -= 1
    hi_i = rpeak_i
    while hi_i + 1 < nc and roll[hi_i + 1] > b0 + 0.08:
        hi_i += 1
    elev_days = ct[hi_i] - ct[lo_i] if hi_i > lo_i else 0.0
    # Recovery, measured at the END of the series: a real spike peaks and
    # comes back down, so the last readings sit clearly below the peak.
    # Two conditions, both required:
    #  (a) it declined by at least 0.12 dex from the peak — more than the
    #      daily/weekly cycle can fake (cycle amp ~0.05 dex, so a crest-
    #      to-trough artefact is at most ~0.10 dex); a small step whose
    #      "peak" is just a cycle crest on a flat plateau declines less.
    #  (b) the end level sits below 75% of the peak elevation — the
    #      elevation has fallen by at least a quarter. A rule-C tail stays
    #      elevated to the last reading (end ~ peak) and fails this.
    # Together they replace the old 85% peak-position cutoff (which threw
    # away real spikes peaking in the last 15% of the series) and the old
    # post-peak median test (which stayed high when the recovery was slow,
    # and fell back to a baseline-dominated median when the peak was very
    # late, so a rule-C tail passed it).
    end_level = median(roll[-3:]) if nc >= 3 else roll[-1]
    recovered = (peak_level - end_level >= 0.12
                 and end_level - b0 < 0.75 * (peak_level - b0))
    spike = (peak_level - b0 >= 0.12 and elev_days >= 1.5 and recovered)

    if spike:
        label = "spike_recovery"
    elif fs[0] <= fh[0] * 1.03:
        label = "step_stable"
    else:
        label = "sustained_rise"

    # ---- onset: first 3-reading median above baseline + 0.08 dex -------
    # searched from one bin before the first departure bin; the next triple
    # must also exceed it (a lone cycle peak / brief transient must not
    # trigger). The trigger triple starts at the last pre-change reading.
    def onset_cross():
        thr = b0 + 0.08
        start_t = prof[max(0, first_dep_i - 1)][0] if first_dep_i < len(prof) \
            else ct[0]
        start = next((i for i in range(nc) if ct[i] >= start_t), 0)
        for k in range(start, nc - 2):
            if median(cy[k:k + 3]) > thr and median(cy[k + 1:k + 4]) > thr:
                return k, start
        return None, start

    def strict_ok(k):
        # the elevation must persist without dipping back: the next 5
        # readings above baseline, and in the next 5 days the median stays
        # above baseline with at most 2 readings below it (the trigger
        # reading itself is pre-change, so it counts as one). A smooth cycle
        # peak declines back below the line within days and fails this;
        # a step or spike does not.
        if k + 5 > nc:
            return False
        if median(cy[k:k + 5]) <= b0 + 0.08:
            return False
        ahead = [y for t, y in zip(ct, cy) if ct[k] <= t <= ct[k] + 5.0]
        if len(ahead) < 2:
            return True
        below = sum(1 for y in ahead if y <= b0 + 0.08)
        return median(ahead) > b0 + 0.08 and below <= 2

    def hinge_local(tc):
        # flat-then-linear fit over a short window around the crossing: a
        # long window lets an accelerating rise pull tau early and a
        # slowing rise pull it late; locally the hinge anchors the onset.
        w0, w1 = tc - 15.0, tc + 12.0
        reg2 = [j for j in range(nc) if w0 <= ct[j] <= w1]
        if len(reg2) < 8:
            return None
        nr2 = len(reg2)
        step = max(1, nr2 // 40)
        best = None
        for p in range(0, nr2, step):
            if p < 3 or nr2 - p < 3:
                continue
            pre = subsample(reg2, 0, p, 40)
            post = subsample(reg2, p, nr2, 40)
            l1 = median([cy[j] for j in pre])
            num = den = 0.0
            for j in post:
                d = ct[j] - ct[reg2[p]]
                num += d * (cy[j] - l1)
                den += d * d
            s = max(0.0, num / den) if den > 0 else 0.0
            tau = ct[reg2[p]]
            loss = (sum(abs(cy[j] - l1) for j in pre)
                    + sum(abs(cy[j] - (l1 + s * (ct[j] - tau)))
                          for j in post)) / (len(pre) + len(post))
            if best is None or loss < best[0]:
                best = (loss, tau)
        return best

    k, start = onset_cross()
    tau = None
    onset = None
    if label == "sustained_rise" and k is not None:
        tc = ct[k]
        hl = hinge_local(tc)
        if hl is not None:
            # the hinge may run early on a slowing rise; never trust it
            # more than 7 days before the observed crossing
            tau = max(hl[1], tc - 7.0)
        else:
            tau = tc
        kk = next((i for i in range(nc) if ct[i] >= tau), nc - 1)
        onset = ct[kk] if kk == 0 else 0.5 * (ct[kk - 1] + ct[kk])
    elif k is not None:
        # step / spike: first trigger that also passes the strict check
        while k is not None and not strict_ok(k):
            k = next((j for j in range(k + 1, nc - 2)
                      if median(cy[j:j + 3]) > b0 + 0.08
                      and median(cy[j + 1:j + 4]) > b0 + 0.08), None)
        if k is not None and k + 1 < nc:
            tau = ct[k]
            onset = 0.5 * (ct[k] + ct[k + 1])
        if (label == "step_stable" and tau is not None
                and abs(tau - fs[1]) > 7.0):
            # Cross-check trigger vs step fit: correlated (AR(1)) noise
            # can wander above the threshold for days and fire the
            # trigger long before the real step (probe step-corrnoise:
            # trigger 34.57, fit 51.13, true onset 50.0), while the L1
            # step fit — computed over the whole departure window — stays
            # on the real change. When they disagree by more than 7 days
            # the trigger is the unreliable one: re-anchor tau on the fit.
            # Scoped to step_stable only (the fit model that defines the
            # label); rise uses its own local hinge and spike onsets are
            # left alone. The persistence + confirmation checks below
            # still have to pass with the new tau, so a bad fit fails
            # safe to no_change instead of a wrong step.
            tau = fs[1]
            kk = next((i for i in range(nc) if ct[i] >= tau), nc - 1)
            onset = ct[kk] if kk == 0 else 0.5 * (ct[kk - 1] + ct[kk])
    if tau is None:
        tau = fs[1] if label != "sustained_rise" else fh[1]
        kk = next((i for i in range(nc) if ct[i] >= tau), nc - 1)
        onset = ct[kk] if kk == 0 else 0.5 * (ct[kk - 1] + ct[kk])

    if label != "spike_recovery":
        # persistence: the level after tau must stay above baseline, else
        # the "departure" was a brief transient, not a change
        post = [y for t, y in zip(ct, cy) if tau + 2.0 <= t <= tau + 25.0]
        if len(post) < 4:
            post = [y for t, y in zip(ct, cy) if t > tau][:8]
        if not post or median(post) - b0 < 0.06:
            return "no_change", None

    # ---- confirmation criteria (active readings incl. glitches) ---------
    pre_a = [t for t in at if t < tau]
    post_a = [t for t in at if t >= tau]
    confirmed = (len(pre_a) >= 6 and len(post_a) >= 7
                 and pre_a and post_a
                 and pre_a[-1] - pre_a[0] >= 10.0
                 and post_a[-1] - post_a[0] >= 14.0)
    if not confirmed:
        return ("insufficient_data", None) if rule_c() else ("no_change", None)
    if label == "spike_recovery":
        # spike must show elevation and recovery in the post-onset group
        post_y = [y for t, y in zip(ct, cy) if t >= tau]
        if len(post_y) < 7 or max(post_y) - b0 < 0.12:
            return "no_change", None
        tail = median(post_y[len(post_y) // 2:])
        # the tail must have fallen to below 60% of the peak excursion:
        # a slow partial recovery still counts (its tail sits well below
        # the peak), while a step misread as a spike keeps its tail near
        # the peak. (Was 50%; a late partial spike whose tail is still
        # ~55% of the peak is a genuine spike, not a step.)
        if tail - b0 >= 0.6 * (max(post_y) - b0):
            # No recovery: the elevation is SUSTAINED, not a spike — the
            # spike test stole a step. Correlated noise does this two
            # ways: an early noise wander fires the trigger and shapes a
            # fake peak (probe step-corrnoise seed 20261203 variants:
            # trigger 14.49, fit 47.25), or a late noise dip fakes the
            # recovery (seed 20261203: trigger 48.27, fit 50.18). Demote
            # to step_stable ONLY when the step fit wins the model
            # comparison, re-anchor tau on the fit, and re-run the
            # persistence + confirmation checks with the new tau — a
            # genuine no-change case fails those and stays no_change.
            # (If the hinge wins instead, the shape is a rise, whose
            # onset needs the local hinge — out of scope here, stay
            # no_change as before.)
            if fs[0] > fh[0] * 1.03:
                return "no_change", None
            label = "step_stable"
            tau = fs[1]
            kk = next((i for i in range(nc) if ct[i] >= tau), nc - 1)
            onset = ct[kk] if kk == 0 else 0.5 * (ct[kk - 1] + ct[kk])
            post = [y for t, y in zip(ct, cy) if tau + 2.0 <= t <= tau + 25.0]
            if len(post) < 4:
                post = [y for t, y in zip(ct, cy) if t > tau][:8]
            if not post or median(post) - b0 < 0.06:
                return "no_change", None
            pre_a = [t for t in at if t < tau]
            post_a = [t for t in at if t >= tau]
            if not (len(pre_a) >= 6 and len(post_a) >= 7
                    and pre_a and post_a
                    and pre_a[-1] - pre_a[0] >= 10.0
                    and post_a[-1] - post_a[0] >= 14.0):
                return "no_change", None

    onset = min(max(onset, ts[0]), ts[-1])
    return label, round(onset, 4)


def process(text):
    d = json.loads(text)
    label, onset = classify(d["timestamps"], d["values"])
    return json.dumps({"label": label, "onset_time": onset},
                      separators=(",", ":")) + "\n"


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as f:
            out = process(f.read())
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(out)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            text = f.read()
        try:
            out = process(text)
        except Exception:
            out = json.dumps({"label": "no_change", "onset_time": None},
                             separators=(",", ":")) + "\n"
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
