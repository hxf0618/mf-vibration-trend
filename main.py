#!/usr/bin/env python3
"""Classify a vibration series and estimate the onset of any change.

Approach (stdlib only):
  * log-transform values; split off low inactive (floor) readings by the
    largest log-gap in the sorted values.
  * drop isolated glitches (a point far from both neighbours while the
    neighbours agree), then rolling-median smooth (window 5).
  * rules A/B (too few active readings / active span < 14 days).
  * change point: best two-line (log value vs time) split by least squares
    via prefix sums; a real change must cut the residual a lot.
  * onset refined by walking back from the split while the smoothed series
    stays above the pre-change baseline.
  * spike vs step vs sustained rise from early/late/peak post levels.
  * rule C: a clear departure confined to the last 2-5 readings.
"""
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
DEBUG = bool(os.environ.get("MAKEFUN_DEBUG"))


def dbg(*a):
    if DEBUG:
        print(*a, file=sys.stderr)


def med(xs):
    return statistics.median(xs)


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    f = pos - lo
    return s[lo] * (1 - f) + s[hi] * f


def floor_threshold(vals):
    """Return a value threshold separating low floor readings, or None.

    1-D 2-means on log values: the floor cluster must be tight, clearly
    separated from the active cluster by a real gap, and a minority-or-half
    block.  A continuous rise must not be split: its two halves have no
    gap between them, so this returns None there.
    """
    lg = sorted(math.log10(v) for v in vals)
    n = len(lg)
    if n < 8:
        return None
    c_lo = lg[n // 10]
    c_hi = lg[(9 * n) // 10]
    if c_hi - c_lo < 0.2:
        return None
    for _ in range(50):
        lo = [x for x in lg if abs(x - c_lo) <= abs(x - c_hi)]
        hi = [x for x in lg if abs(x - c_lo) > abs(x - c_hi)]
        if not lo or not hi:
            return None
        nlo = sum(lo) / len(lo)
        nhi = sum(hi) / len(hi)
        if abs(nlo - c_lo) < 1e-12 and abs(nhi - c_hi) < 1e-12:
            break
        c_lo, c_hi = nlo, nhi
    if len(lo) < 2 or len(lo) > int(0.85 * n):
        return None
    if len(hi) < 2:
        return None
    # A step's lower plateau is not a floor: the low cluster must sit
    # well below the series' overall level (true floors are 0.01-0.26x
    # the global median; a 3x step's lower half is ~0.5x).
    if lg[n // 2] - c_lo < 0.49:
        return None
    # tight low cluster?
    mlo = sum(lo) / len(lo)
    sd = math.sqrt(sum((x - mlo) ** 2 for x in lo) / len(lo))
    if sd > 0.35:
        return None
    gap_ratio = 10 ** (min(hi) - max(lo))
    if gap_ratio < 1.4:
        return None
    return 10 ** ((max(lo) + min(hi)) / 2.0)


def remove_glitches(t, y):
    """Drop isolated points whose neighbours agree with each other but
    not with the point.  y is log10 values, aligned with t."""
    n = len(y)
    if n < 5:
        return t, y
    keep = [True] * n
    for i in range(1, n - 1):
        left = y[max(0, i - 2):i]
        right = y[i + 1:i + 3]
        if not left or not right:
            continue
        lm = med(left)
        rm = med(right)
        if abs(lm - rm) < 0.18:  # neighbours agree (factor < ~1.5)
            ref = (lm + rm) / 2.0
            if abs(y[i] - ref) > 0.34:  # point off by factor > ~2.2
                keep[i] = False
    return [v for v, k in zip(t, keep) if k], [v for v, k in zip(y, keep) if k]


def smooth(y, w=5):
    n = len(y)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(med(y[lo:hi]))
    return out


def seg_sse(px, pxx, py, pxy, pyy, a, b):
    """SSE of the best line over indices [a, b).  Prefix sums given."""
    n = b - a
    if n < 2:
        return 0.0
    sx = px[b] - px[a]
    sxx = pxx[b] - pxx[a]
    sy = py[b] - py[a]
    sxy = pxy[b] - pxy[a]
    syy = pyy[b] - pyy[a]
    # SSE = Syy - 2*beta*Sxy ... via centred sums
    mx = sx / n
    my = sy / n
    sxxc = sxx - n * mx * mx
    sxyc = sxy - n * mx * my
    syyc = syy - n * my * my
    if sxxc <= 1e-12:
        return max(syyc, 0.0)
    sse = syyc - sxyc * sxyc / sxxc
    return max(sse, 0.0)


def best_split(t, s):
    """Best two-line split; returns (k, sse1, sse2) or None."""
    n = len(t)
    px = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pxy = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        px[i + 1] = px[i] + t[i]
        pxx[i + 1] = pxx[i] + t[i] * t[i]
        py[i + 1] = py[i] + s[i]
        pxy[i + 1] = pxy[i] + t[i] * s[i]
        pyy[i + 1] = pyy[i] + s[i] * s[i]
    sse1 = seg_sse(px, pxx, py, pxy, pyy, 0, n)
    best = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 14.0:
            continue
        sse2 = (seg_sse(px, pxx, py, pxy, pyy, 0, k)
                + seg_sse(px, pxx, py, pxy, pyy, k, n))
        if best is None or sse2 < best[1]:
            best = (k, sse2)
    if best is None:
        return None, sse1, sse1
    return best[0], sse1, best[1]


def classify(t_in, v_in):
    n = len(t_in)
    if n < 4:
        return "insufficient_data", None
    order = sorted(range(n), key=lambda i: t_in[i])
    t = [t_in[i] for i in order]
    v = [v_in[i] for i in order]
    thr = floor_threshold(v)
    if thr is None:
        act_t, act_v = list(t), list(v)
    else:
        act_t = [ti for ti, vi in zip(t, v) if vi > thr]
        act_v = [vi for vi in v if vi > thr]
    dbg("floor thr", thr, "active", len(act_t))
    # Rules A / B use the full active set (glitches included).
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None
    # Glitch removal, then work in log space with a smoothed series.
    y = [math.log10(x) for x in act_v]
    ct, cy = remove_glitches(act_t, y)
    if len(ct) < 15:
        return "insufficient_data", None
    s = smooth(cy)
    m = len(ct)

    # ---- spike detection: a clear elevated run that later recovers ----
    spike = detect_spike(ct, cy, s)
    if spike is not None:
        dbg("spike onset", spike)
        return "spike_recovery", spike

    # ---- two-line change point ----
    k, sse1, sse2 = best_split(ct, s)
    dbg("split", k, "sse1", round(sse1, 4), "sse2", round(sse2, 4))
    if k is None or sse1 <= 1e-9:
        return tail_or_none(act_t, act_v, ct, cy, s)
    improvement = 1.0 - sse2 / sse1
    # residual scale of the two-line fit
    resid = math.sqrt(max(sse2, 0.0) / max(m - 4, 1))
    dbg("improvement", round(improvement, 3), "resid", round(resid, 4))
    if improvement < 0.30:
        return tail_or_none(act_t, act_v, ct, cy, s)
    # The post segment must actually sit higher than the pre segment.
    pre_level = med(s[:k])
    post_level = med(s[k:])
    if post_level - pre_level < max(0.05, 2.0 * resid):
        return tail_or_none(act_t, act_v, ct, cy, s)
    # Refine onset with a local scan: earliest index near the split where
    # the next few readings sit clearly above their own local baseline
    # and stay up for the next 14 days (adapts to slow pre-change drift).
    onset_idx = refine_onset(ct, s, k)
    if onset_idx is None:
        onset_idx = k
    # Confirmation at the refined onset.
    if onset_idx < 6 or m - onset_idx < 7:
        onset_idx = k
    if ct[onset_idx - 1] - ct[0] < 10.0 or ct[-1] - ct[onset_idx] < 14.0:
        # refined onset too early/late to confirm; keep the split point
        onset_idx = k
    onset_time = ct[onset_idx]
    label = classify_shape(ct, cy, s, onset_idx, pre_level)
    dbg("label", label, "onset", onset_time)
    return label, onset_time


def refine_onset(t, s, k):
    """Earliest index at or before the split k whose following readings
    are clearly above their local (preceding) baseline and stay up.
    Returns None if no such index qualifies."""
    m = len(t)
    # Search near the split first (the split lands close to the true
    # onset); only widen if nothing near it qualifies, so slow pre-change
    # drift and operating-level bumps far from the split cannot win.
    for start, stop in ((max(6, k - 15), min(m - 7, k + 15)),
                        (max(6, k - 40), min(m - 7, k + 40))):
        found = _refine_scan(t, s, start, stop)
        if found is not None:
            return found
    return None


def _refine_scan(t, s, start, stop):
    m = len(t)
    for j in range(start, stop + 1):
        # Confirmation must hold at this onset itself.
        if t[j - 1] - t[0] < 10.0 or t[-1] - t[j] < 14.0:
            continue
        pre = s[max(0, j - 25):j]
        if len(pre) < 10:
            continue
        base = med(pre)
        spread = med([abs(x - base) for x in pre])
        # The departure must clear the baseline's own spread: a bimodal
        # operating level (low/high runs) must not read as an onset.
        need = max(0.06, 1.5 * spread,
                   0.4 * (quantile(pre, 0.9) - quantile(pre, 0.1)))
        post = s[j:j + 5]
        if len(post) < 3:
            continue
        if med(post) - base < need:
            continue
        # The post level must also clear the pre window's own upper
        # level: sitting at the high operating level is not a departure.
        p90 = quantile(pre, 0.9)
        if med(post) - p90 < 0.03:
            continue
        # persistence: median over the next 14 days must stay above base
        end_t = t[j] + 14.0
        win = [s[q] for q in range(j, m) if t[q] <= end_t]
        if len(win) < 7:
            continue
        if med(win) - base < 0.03 or med(win) - p90 < 0.02:
            continue
        return j
    return None


def classify_shape(t, y, s, o, pre_level):
    post = s[o:]
    if len(post) < 7:
        return "step_stable"
    third = max(1, len(post) // 3)
    # Compare the middle third with the late third: a step's ramp
    # pollutes the early third, a rise keeps climbing after it.
    mid = med(post[third:2 * third])
    late = med(post[-third:])
    peak = max(post)
    # Recovery check (a spike that slipped past detect_spike).
    if peak - pre_level > 0.12 and late - pre_level < 0.35 * (peak - pre_level):
        return "spike_recovery"
    if late - mid > 0.10:
        return "sustained_rise"
    # Also check the fitted slope over the post segment after the
    # transition settles (skip the first third).
    if len(post) >= 10:
        tt = t[o + third:]
        ss = s[o + third:]
        mt = sum(tt) / len(tt)
        ms = sum(ss) / len(ss)
        num = sum((a - mt) * (b - ms) for a, b in zip(tt, ss))
        den = sum((a - mt) ** 2 for a in tt)
        slope = num / den if den > 0 else 0.0
        span = tt[-1] - tt[0]
        if slope * span > 0.12:
            return "sustained_rise"
    return "step_stable"


def detect_spike(t, y, s):
    """Return onset time of a genuine multi-reading elevation that
    recovers, else None."""
    m = len(s)
    if m < 20:
        return None
    base_all = quantile(s, 0.25)
    # Peak must be clearly above the low level.
    peak_i = max(range(m), key=lambda i: s[i])
    if s[peak_i] - base_all < 0.15:
        return None
    thr = base_all + 0.5 * (s[peak_i] - base_all)
    # Elevated run around the peak (consecutive smoothed above thr).
    lo = peak_i
    while lo > 0 and s[lo - 1] > thr:
        lo -= 1
    hi = peak_i
    while hi < m - 1 and s[hi + 1] > thr:
        hi += 1
    run_len = hi - lo + 1
    if run_len < 3:
        return None
    if t[hi] - t[lo] < 2.0:
        return None
    # Baseline from the readings just before the run.
    pre = s[max(0, lo - 20):lo] if lo >= 6 else s[:lo]
    if len(pre) < 3:
        return None
    base = med(pre)
    if s[peak_i] - base < 0.15:
        return None
    # Recovery: late segment back near baseline.
    tail = s[-max(7, m // 4):]
    late = med(tail)
    if late - base > 0.35 * (s[peak_i] - base):
        return None
    # Onset: first index of the elevated run, walked back to where the
    # series first leaves the baseline.
    j = lo
    while j > 0 and s[j - 1] > base + 0.05:
        j -= 1
    if j < 6 or m - j < 7:
        return None
    if t[j - 1] - t[0] < 10.0 or t[-1] - t[j] < 14.0:
        return None
    return t[j]


def tail_or_none(act_t, act_v, ct, cy, s):
    """Rule C: clear departure confined to the last 2-5 active readings."""
    m = len(ct)
    if m < 20:
        return "no_change", None
    base = med(cy[:m - 5])
    base_p90 = quantile(cy[:m - 5], 0.9)
    for k in range(2, 6):
        tail = cy[m - k:]
        if med(tail) - base < 0.08:
            continue
        if sum(1 for x in tail if x > base_p90) < k - 1:
            continue
        # Time condition on full active timestamps (glitches included).
        # Tail readings here are the last k cleaned readings; map back
        # approximately with the last k active timestamps.
        first_tail_t = act_t[-k]
        last_pre_t = act_t[-k - 1]
        mid = (last_pre_t + first_tail_t) / 2.0
        if act_t[-1] - mid < 7.0:
            return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.loads(fh.read())
            label, onset = classify(data["timestamps"], data["values"])
        except Exception as exc:  # never crash a case outright
            dbg("error", exc)
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
