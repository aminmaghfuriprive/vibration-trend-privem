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
    bins = {}
    for t, y in zip(ct, cy):
        b = int((t - ct[0]) // width)
        bins.setdefault(b, []).append(y)
    keys = sorted(bins)
    prof = []
    for k in keys:
        if len(bins[k]) >= 2:
            prof.append((ct[0] + (k + 0.5) * width, median(bins[k]),
                         len(bins[k])))
    if len(prof) < 3:  # very sparse: use the whole series as one profile
        prof = [(ct[0], median(cy), nc)]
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
    rend = median(roll[int(nc * 0.8):]) if nc >= 5 else roll[-1]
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
    # excursion does not count); post_level the median rolling level from 5
    # days after the peak on; the elevation must last >= 1.5 days (a restart
    # transient of ~1 day is not a spike).
    pk = [r for t, r in zip(ct, roll) if rpeak_t - 2.0 <= t <= rpeak_t + 2.0]
    peak_level = median(pk) if pk else rpeak
    post_r = [r for t, r in zip(ct, roll) if t >= rpeak_t + 5.0]
    post_level = median(post_r) if len(post_r) >= 4 else rend
    lo_i = rpeak_i
    while lo_i - 1 >= 0 and roll[lo_i - 1] > b0 + 0.08:
        lo_i -= 1
    hi_i = rpeak_i
    while hi_i + 1 < nc and roll[hi_i + 1] > b0 + 0.08:
        hi_i += 1
    elev_days = ct[hi_i] - ct[lo_i] if hi_i > lo_i else 0.0
    spike = (peak_level - b0 >= 0.12 and elev_days >= 1.5
             and rpeak_t < ct[0] + 0.85 * span
             and post_level - b0 < 0.5 * (peak_level - b0))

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
        if tail - b0 >= 0.5 * (max(post_y) - b0):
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
