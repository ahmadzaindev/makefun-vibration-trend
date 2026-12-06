# Vibration Trend Classification and Onset Estimation
# Reads JSON {"timestamps": [...], "values": [...]} from each .in file in
# MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
# matching .out file in MAKEFUN_OUTPUT_DIR. Python 3.13, stdlib only.
import os
import json
import math
import bisect
import statistics


def med(xs):
    return statistics.median(xs)


def quantile_sorted(sx, q):
    if not sx:
        return 0.0
    pos = q * (len(sx) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sx) - 1)
    return sx[lo] * (1.0 - (pos - lo)) + sx[hi] * (pos - lo)


def rolling_median(y, w):
    n = len(y)
    if w % 2 == 0:
        w += 1
    h = w // 2
    out = [0.0] * n
    sl = []
    lo = hi = 0
    for i in range(n):
        while hi < n and hi <= i + h:
            bisect.insort(sl, y[hi])
            hi += 1
        while lo < i - h:
            del sl[bisect.bisect_left(sl, y[lo])]
            lo += 1
        m = len(sl)
        out[i] = sl[m // 2] if m % 2 else 0.5 * (sl[m // 2 - 1] + sl[m // 2])
    return out


def rolling_time_median(t, y, hw=6.0):
    """Median over a +-hw day window: suppresses cycles shorter than the
    window while preserving step edges."""
    n = len(t)
    out = [0.0] * n
    sl = []
    lo = hi = 0
    for i in range(n):
        while hi < n and t[hi] <= t[i] + hw:
            bisect.insort(sl, y[hi])
            hi += 1
        while t[lo] < t[i] - hw:
            del sl[bisect.bisect_left(sl, y[lo])]
            lo += 1
        m = len(sl)
        out[i] = sl[m // 2] if m % 2 else 0.5 * (sl[m // 2 - 1] + sl[m // 2])
    return out


def rolling_time_quantile(t, y, hw, q):
    n = len(t)
    out = [0.0] * n
    sl = []
    lo = hi = 0
    for i in range(n):
        while hi < n and t[hi] <= t[i] + hw:
            bisect.insort(sl, y[hi])
            hi += 1
        while t[lo] < t[i] - hw:
            del sl[bisect.bisect_left(sl, y[lo])]
            lo += 1
        out[i] = quantile_sorted(sl, q)
    return out


def rolling_quantile(y, w, q):
    n = len(y)
    h = w // 2
    out = []
    for i in range(n):
        seg = sorted(y[max(0, i - h):min(n, i + h + 1)])
        out.append(quantile_sorted(seg, q))
    return out


def mad_sigma(xs, center=None):
    if not xs:
        return 0.0
    c = med(xs) if center is None else center
    return 1.4826 * med([abs(x - c) for x in xs])


# ---------------------------------------------------------------- floor ----
def active_indices(t, y):
    """Indices of active readings, excluding a low inactive floor cluster
    when one is clearly present (a wide empty gap in log space, far below
    the operating readings, interleaved with them or a short prefix)."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    best_gap, best_j = 0.0, -1
    for j in range(n - 1):
        g = sy[j + 1] - sy[j]
        if g > best_gap:
            best_gap, best_j = g, j
    if best_j < 0 or best_gap < 1.0:
        return list(range(n))
    low, up = order[:best_j + 1], order[best_j + 1:]
    if len(low) < 2 or len(up) < 3:
        return list(range(n))
    if med([y[i] for i in up]) - med([y[i] for i in low]) < 1.6:
        return list(range(n))
    tlow = [t[i] for i in low]
    tup = [t[i] for i in up]
    if max(tup) < min(tlow):
        return list(range(n))  # low cluster is a suffix: downward move
    if max(tlow) < min(tup):
        # Pure prefix: a genuine pre-step baseline if both sides are long.
        if (len(up) >= 7 and max(tup) - min(tup) >= 14.0
                and len(low) >= 6 and max(tlow) - min(tlow) >= 10.0):
            return list(range(n))
        return sorted(up)
    return sorted(up)


# --------------------------------------------------------------- glitches ----
def glitch_filter(t, y):
    """Drop isolated readings that lie far outside the range of a wide
    neighbourhood (sensor glitches). Readings belonging to a recurring
    operating level stay inside the neighbourhood range and are kept."""
    n = len(y)
    keep = []
    for i in range(n):
        lo = max(0, i - 6)
        hi = min(n, i + 7)
        neigh = y[lo:i] + y[i + 1:hi]
        if len(neigh) < 3:
            keep.append(i)
            continue
        outside = y[i] > max(neigh) + 0.4 or y[i] < min(neigh) - 0.4
        jump = True
        if 0 < i < n - 1:
            jump = abs(y[i] - y[i - 1]) > 0.4 and abs(y[i] - y[i + 1]) > 0.4
        if outside and jump:
            continue
        keep.append(i)
    return keep


# ---------------------------------------------------------------- levels ----
def kmedians2(vals):
    """Deterministic 2-medians clustering; returns (centers, assign, cost).
    Works on the sorted order: assignment is a split point, centers are
    range medians, so each iteration is O(log n)."""
    sv = sorted(vals)
    n = len(vals)
    centers = [quantile_sorted(sv, 0.25), quantile_sorted(sv, 0.75)]
    split = n // 2
    for _ in range(30):
        mid = 0.5 * (centers[0] + centers[1])
        new_split = bisect.bisect_left(sv, mid)
        new_split = min(max(new_split, 1), n - 1)
        c0 = quantile_sorted(sv[:new_split], 0.5)
        c1 = quantile_sorted(sv[new_split:], 0.5)
        if new_split == split and [c0, c1] == centers:
            split = new_split
            break
        split = new_split
        centers = [c0, c1]
    boundary = sv[split]
    assign = [0 if v < boundary else 1 for v in vals]
    cost = sum(abs(vals[i] - centers[assign[i]]) for i in range(n))
    return centers, assign, cost


def adjust_levels(t, y):
    """Remove recurring operating-level offsets so the trend can be read
    directly. Levels are absolute offsets: when the trend range is small
    relative to the level separation, cluster the values globally; when
    the trend dominates, cluster residuals from a smooth trend instead.
    A level must recur in both the first and last parts of the span."""
    n = len(y)
    if n < 12:
        return list(y)
    span = t[-1] - t[0]

    def recurring(assign, j):
        ct = [t[i] for i in range(n) if assign[i] == j]
        if len(ct) < max(3, 0.06 * n):
            return False
        early = sum(1 for x in ct if x <= t[0] + 0.4 * span)
        late = sum(1 for x in ct if x >= t[0] + 0.6 * span)
        # Substantial presence on both sides (a few noise-tail points
        # leaking across a step must not count as recurrence).
        return (early >= 3 and late >= 3
                and early >= 0.10 * len(ct) and late >= 0.10 * len(ct))

    def apply(vals, centers, assign):
        ref = max(centers)
        return [vals[i] - (centers[assign[i]] - ref) for i in range(n)]

    def try_global():
        a = list(y)
        done = False
        for _ in range(2):
            centers, assign, cost2 = kmedians2(a)
            ma = med(a)
            cost1 = sum(abs(v - ma) for v in a)
            if abs(centers[1] - centers[0]) < 0.35 or cost2 >= 0.75 * cost1:
                break
            if not (recurring(assign, 0) and recurring(assign, 1)):
                break
            a = apply(a, centers, assign)
            done = True
        return a if done else None

    def try_trend():
        # Cluster residuals from a smooth trend tracking the upper
        # operating level (a plain median would shift with the mix).
        a = list(y)
        done = False
        for _ in range(3):
            trend = rolling_time_quantile(t, a, 10.0, 0.8)
            r = [a[i] - trend[i] for i in range(n)]
            centers, assign, cost2 = kmedians2(r)
            mr = med(r)
            cost1 = sum(abs(v - mr) for v in r)
            if abs(centers[1] - centers[0]) < 0.35 or cost2 >= 0.75 * cost1:
                break
            if not (recurring(assign, 0) and recurring(assign, 1)):
                break
            a = apply(a, centers, assign)
            done = True
        return a if done else None

    def score(a):
        trend = rolling_time_median(t, a, 10.0)
        return sum(abs(a[i] - trend[i]) for i in range(n))

    cands = [c for c in (try_global(), try_trend()) if c is not None]
    if not cands:
        return list(y)
    return min(cands, key=score)


# ------------------------------------------------------------------ fits ----
def l1_const(a, lo, hi):
    if hi <= lo:
        return 0.0, 0.0
    seg = a[lo:hi]
    m = med(seg)
    return sum(abs(x - m) for x in seg), m


def fit_line(ts, ys):
    n = len(ts)
    if n < 2:
        return (ys[0] if ys else 0.0), 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    sxx = sum((x - mt) ** 2 for x in ts)
    if sxx <= 0:
        return my, 0.0
    slope = sum((ts[i] - mt) * (ys[i] - my) for i in range(n)) / sxx
    return my - slope * mt, slope


def robust_line(ts, ys):
    if len(ts) < 3:
        return fit_line(ts, ys)
    b, s = fit_line(ts, ys)
    res = [ys[i] - (b + s * ts[i]) for i in range(len(ts))]
    sig = max(mad_sigma(res), 1e-6)
    wts = [1.0 if abs(r) <= 2.5 * sig else 2.5 * sig / abs(r) for r in res]
    sw = sum(wts)
    mt = sum(wts[i] * ts[i] for i in range(len(ts))) / sw
    my = sum(wts[i] * ys[i] for i in range(len(ts))) / sw
    sxx = sum(wts[i] * (ts[i] - mt) ** 2 for i in range(len(ts)))
    if sxx <= 0:
        return b, s
    s2 = sum(wts[i] * (ts[i] - mt) * (ys[i] - my)
             for i in range(len(ts))) / sxx
    return my - s2 * mt, s2


def winsorized(a):
    m = rolling_median(a, 7)
    return [min(max(a[i], m[i] - 0.7), m[i] + 0.7) for i in range(len(a))]


def step_search(t, a):
    n = len(a)
    w = winsorized(a)
    ps, ps2 = [0.0], [0.0]
    for x in w:
        ps.append(ps[-1] + x)
        ps2.append(ps2[-1] + x * x)
    best_k, best_sse = -1, None
    for k in range(4, n - 3):
        s1, s2 = ps[k], ps[n] - ps[k]
        sse = (ps2[k] - s1 * s1 / k) + ((ps2[n] - ps2[k]) - s2 * s2 / (n - k))
        if best_sse is None or sse < best_sse:
            best_sse, best_k = sse, k
    return best_k


def rise_search(t, a):
    n = len(a)
    w = winsorized(a)
    pt = [0.0]; pt2 = [0.0]; pa = [0.0]; pa2 = [0.0]; pta = [0.0]
    for i in range(n):
        pt.append(pt[-1] + t[i]); pt2.append(pt2[-1] + t[i] * t[i])
        pa.append(pa[-1] + w[i]); pa2.append(pa2[-1] + w[i] * w[i])
        pta.append(pta[-1] + t[i] * w[i])
    best_k, best_sse = -1, None
    for k in range(4, n - 4):
        sse1 = pa2[k] - pa[k] * pa[k] / k
        nn = n - k
        st, st2 = pt[n] - pt[k], pt2[n] - pt2[k]
        sa, sa2, sta = pa[n] - pa[k], pa2[n] - pa2[k], pta[n] - pta[k]
        det = nn * st2 - st * st
        if det <= 0:
            continue
        slope = (nn * sta - st * sa) / det
        if slope <= 0:
            continue
        inter = (sa - slope * st) / nn
        sse2 = (sa2 - 2 * inter * sa - 2 * slope * sta + nn * inter * inter
                + 2 * inter * slope * st + slope * slope * st2)
        sse = sse1 + max(sse2, 0.0)
        if best_sse is None or sse < best_sse:
            best_sse, best_k = sse, k
    return best_k


def walkback_crossing(t, s, level, i_anchor, floor_level):
    """From an anchor index known to be past the crossing, walk back to the
    start of the run above `level` (one dip above floor_level tolerated),
    then interpolate the crossing."""
    i = i_anchor
    dips = 0
    start = i_anchor
    while i > 0:
        if s[i - 1] > level:
            start = i - 1
            dips = 0
        elif s[i - 1] > floor_level and dips == 0:
            dips = 1
        else:
            break
        i -= 1
    if start == 0:
        return t[0]
    if s[start] == s[start - 1]:
        return t[start]
    f = (level - s[start - 1]) / (s[start] - s[start - 1])
    f = min(max(f, 0.0), 1.0)
    return t[start - 1] + f * (t[start] - t[start - 1])


def _solve3(m, v):
    # Gaussian elimination for a 3x3 system; returns None if singular.
    a = [row[:] + [v[i]] for i, row in enumerate(m)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(a[r][c]))
        if abs(a[piv][c]) < 1e-12:
            return None
        a[c], a[piv] = a[piv], a[c]
        for r in range(3):
            if r != c:
                f = a[r][c] / a[c][c]
                for cc in range(c, 4):
                    a[r][cc] -= f * a[c][cc]
    return [a[i][3] / a[i][i] for i in range(3)]


def cycle_rise_onset(t, a, sT, k, b0, el):
    """Onset of a rise riding on a cyclic baseline: fit a sinusoid to the
    pre-rise segment, extrapolate it, and find where the smoothed series
    departs above the cycle prediction for good. Returns None when no
    usable cycle is present."""
    n = len(t)
    pre_end = min(t[k] + 10.0, t[0] + 0.5 * (t[-1] - t[0]))
    pre = [i for i in range(n) if t[i] <= pre_end]
    if len(pre) > 700:
        pre = pre[::(len(pre) // 700 + 1)]
    if len(pre) < 10 or t[pre[-1]] - t[0] < 15.0:
        return None
    w = sT
    const_cost = sum(abs(w[i] - b0) for i in pre)

    pre_span = max(t[pre[-1]] - t[0], 1.0)

    def fit_period(period):
        om = 2.0 * math.pi / period
        m = [[0.0] * 3 for _ in range(3)]
        v = [0.0] * 3
        for i in pre:
            # Weight recent pre points more: their cycle phase governs
            # the extrapolation into the rise.
            wt = 0.5 + (t[i] - t[0]) / pre_span
            basis = (1.0, math.sin(om * t[i]), math.cos(om * t[i]))
            for r in range(3):
                v[r] += wt * basis[r] * w[i]
                for c in range(3):
                    m[r][c] += wt * basis[r] * basis[c]
        sol = _solve3(m, v)
        if sol is None:
            return None
        c0, ca, cb = sol
        cost = sum(abs(w[i] - (c0 + ca * math.sin(om * t[i])
                               + cb * math.cos(om * t[i]))) for i in pre)
        return cost, om, c0, ca, cb, math.hypot(ca, cb)

    best = None
    best_p = None
    for period in (7, 8.5, 10, 11.5, 13, 15, 17, 19, 21, 23, 26, 29, 32,
                   36, 40, 45):
        got = fit_period(period)
        if got and (best is None or got[0] < best[0]):
            best, best_p = got, period
    if best is not None:
        for f in (0.94, 0.97, 0.985, 1.015, 1.03, 1.06):
            got = fit_period(best_p * f)
            if got and got[0] < best[0]:
                best, best_p = got, best_p * f
    if best is None:
        return None
    cost, om, c0, ca, cb, amp = best
    # The cycle must also beat a plain line on the pre segment (a rising
    # pre segment is a rise, not a cycle) and fit at least 1.3 periods.
    li, ls = fit_line([t[i] for i in pre], [w[i] for i in pre])
    line_cost = sum(abs(w[i] - (li + ls * t[i])) for i in pre)
    if amp < 0.07 or cost > 0.92 * min(const_cost, line_cost):
        return None
    if t[pre[-1]] - t[0] < 1.3 * (2.0 * math.pi / om):
        return None

    def pred(tt):
        return c0 + ca * math.sin(om * tt) + cb * math.cos(om * tt)

    margin = max(0.09, 0.05 * (el - b0))
    d = [sT[i] - pred(t[i]) for i in range(n)]
    start_i = next(i for i in range(n) if t[i] >= t[k] - 5.0)
    for i in range(start_i, n):
        if d[i] > margin:
            ahead = [d[j] for j in range(i, n) if t[j] <= t[i] + 10.0]
            if ahead and med(ahead) > margin:
                lvl = 1.0 * margin
                if i == 0 or d[i] == d[i - 1]:
                    return t[i]
                f = (lvl - d[i - 1]) / (d[i] - d[i - 1])
                f = min(max(f, 0.0), 1.0)
                return t[i - 1] + f * (t[i] - t[i - 1])
    return None


def rise_onset(t, a, k_rise, b0):
    """Broken-stick onset: constant baseline until tau, then quadratic
    departure. The baseline is refit per tau (median of the pre-tau
    window) so an inflated pre median cannot push tau late."""
    n = len(t)
    w = winsorized(a)
    lo_i = max(3, k_rise - 35)
    hi_i = min(n - 5, k_rise + 20)
    win_lo = max(0, k_rise - 40)
    # Subsample the fit window so the tau search stays fast at n=30000.
    stride = max(1, (n - win_lo) // 700)
    idxs = list(range(win_lo, n, stride))
    tau_cands = [i for i in idxs if lo_i <= i <= hi_i] or [k_rise]
    best_tau, best_cost = t[k_rise], None
    for tau_i in tau_cands:
        tau = t[tau_i]
        b_tau = med(a[win_lo:tau_i:stride]) if tau_i > win_lo else b0
        # Two-slope departure: slope c1, then c1 + c2 after a kink at
        # 35% of the remaining span. Covers linear, accelerating and
        # two-stage rises; c1 is constrained non-negative.
        h = 0.35 * max(t[-1] - tau, 1.0)
        b1s = []
        b2s = []
        ds = []
        for i in idxs:
            x = max(0.0, t[i] - tau)
            b1s.append(x)
            b2s.append(max(0.0, x - h))
            ds.append(w[i] - b_tau)
        s11 = sum(x * x for x in b1s)
        s12 = sum(b1s[i] * b2s[i] for i in range(len(b1s)))
        s22 = sum(x * x for x in b2s)
        r1 = sum(b1s[i] * ds[i] for i in range(len(b1s)))
        r2 = sum(b2s[i] * ds[i] for i in range(len(b1s)))
        det = s11 * s22 - s12 * s12
        if det <= 0 or s11 <= 0:
            continue
        c1 = (r1 * s22 - r2 * s12) / det
        c2 = (s11 * r2 - s12 * r1) / det
        if c1 < 0:
            c1 = 0.0
            c2 = r2 / s22 if s22 > 0 else 0.0
        if c1 + c2 <= 0:
            continue
        cost = 0.0
        for i in idxs:
            x = max(0.0, t[i] - tau)
            cost += abs(a[i] - (b_tau + c1 * x + c2 * max(0.0, x - h)))
        if best_cost is None or cost < best_cost:
            best_cost, best_tau = cost, tau
    return best_tau


# ----------------------------------------------------------------- solve ----
def solve(t_in, v_in):
    if len(t_in) < 4:
        return "insufficient_data", None
    y = [math.log(max(v, 1e-12)) for v in v_in]
    act = active_indices(t_in, y)
    ta = [t_in[i] for i in act]
    ya = [y[i] for i in act]
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    keep = glitch_filter(ta, ya)
    t = [ta[i] for i in keep]
    ys = [ya[i] for i in keep]
    if len(t) < 8:
        return "insufficient_data", None
    a = adjust_levels(t, ys)
    n = len(t)
    span = t[-1] - t[0]
    diffs = [a[i + 1] - a[i] for i in range(n - 1)]
    sigma = max(mad_sigma(diffs) / math.sqrt(2.0), 0.01)
    s = rolling_median(a, 5)
    s7 = rolling_median(a, 7)
    sT = rolling_time_median(t, a, 6.0)

    def sig_thresh(n1, n2):
        return 5.6 * sigma * math.sqrt(1.0 / max(n1, 1) + 1.0 / max(n2, 1))

    def confirmed(k):
        return (k >= 5 and n - k >= 7 and t[k - 1] - t[0] >= 8.0
                and t[-1] - t[k] >= 12.0)

    def end_level():
        width = max(7.0, 0.12 * span)
        seg = [a[i] for i in range(n) if t[i] >= t[-1] - width]
        if len(seg) < 5:
            seg = a[max(0, n - 5):]
        return med(seg)

    k_step = step_search(t, a)
    k_rise = rise_search(t, a)

    result = None
    if k_step > 0:
        result = classify_departure(t, a, s, s7, sT, k_step, k_rise,
                                    sigma, sig_thresh, confirmed,
                                    end_level)
    if result is None:
        result = spike_scan(t, a, s, s7, sigma, sig_thresh, confirmed,
                            end_level)
    if result is not None:
        label, onset = result
        return label, min(max(onset, t_in[0]), t_in[-1])
    if rule_c(ta, t, a, s, sigma):
        return "insufficient_data", None
    return "no_change", None


def recovery_segment(t, a, s7, i_pk, b0, pk):
    """End of the contiguous high run containing the peak, and whether a
    sustained recovery follows it."""
    n = len(t)
    rec_level = b0 + 0.5 * (pk - b0)
    dip_level = b0 + 0.35 * (pk - b0)
    i = i_pk
    dips = 0
    while i < n - 1:
        if s7[i + 1] > rec_level:
            i += 1
            dips = 0
        elif s7[i + 1] > dip_level and dips == 0:
            i += 1
            dips = 1
        else:
            break
    rec_n = n - 1 - i
    if rec_n < 4 or t[-1] - t[i] < 4.0:
        return i, False
    rec_med = med(a[i + 1:])
    return i, rec_med <= b0 + 0.52 * (pk - b0)


def classify_departure(t, a, s, s7, sT, k, k_rise, sigma, sig_thresh,
                       confirmed, end_level):
    n = len(t)
    _, b0 = l1_const(a, 0, k)
    _, plat = l1_const(a, k, n)
    el = end_level()
    post_s7 = s7[k:]
    pk = max(post_s7)
    i_pk = k + post_s7.index(pk)
    departure = max(plat, el) - b0
    if departure < max(0.16, sig_thresh(k, n - k)):
        # maybe the step split missed a rise; try the rise split
        if k_rise > 0 and k_rise != k:
            _, b0r = l1_const(a, 0, k_rise)
            if el - b0r >= max(0.2, sig_thresh(k_rise, n - k_rise)) \
                    and confirmed(k_rise):
                return finish_rise(t, a, sT, k_rise, b0r, el)
        return None
    if not confirmed(k):
        return None

    # spike_recovery: strong peak, end back near baseline
    if pk - b0 >= 0.24 and el - b0 <= 0.45 * (pk - b0) and pk - el >= 0.18:
        spike_n = sum(1 for i in range(k, n) if a[i] > b0 + 0.3 * (pk - b0))
        _, recovered = recovery_segment(t, a, s7, i_pk, b0, pk)
        if recovered and spike_n >= 3:
            sQ = rolling_time_quantile(t, a, 3.0, 0.75)
            pk_q = max(sQ[k:])
            onset = walkback_crossing(t, sQ, b0 + 0.35 * (pk_q - b0), i_pk,
                                      b0 + 0.15 * (pk_q - b0))
            return "spike_recovery", onset

    # sustained_rise vs step_stable
    inter, slope = robust_line(t[k:], a[k:])
    rise_total = slope * max(t[-1] - t[k], 0.0)
    mid_i = k + int(0.3 * (n - k))
    _, slope_mid = robust_line(t[mid_i:], a[mid_i:])
    rise_mid = slope_mid * max(t[-1] - t[mid_i], 0.0)
    # End plateau: the smoothed series reached the end level at least
    # 12 days before the end and stayed there (a finite ramp = step).
    end_plateau = False
    if el - b0 >= 0.2:
        t_plat = None
        for i in range(n - 1, k - 1, -1):
            if sT[i] >= el - 0.06:
                t_plat = t[i]
            else:
                break
        if t_plat is not None and t[-1] - t_plat >= max(
                12.0, 0.18 * (t[-1] - t[k])):
            end_plateau = True
    c_step = l1_const(a, 0, k)[0] + l1_const(a, k, n)[0]
    rise_better = False
    if k_rise > 0:
        cr_pre, b0r = l1_const(a, 0, k_rise)
        ir, sr = robust_line(t[k_rise:], a[k_rise:])
        cr_post = sum(abs(a[i] - (ir + sr * t[i])) for i in range(k_rise, n))
        rise_better = (cr_pre + cr_post) < c_step - 0.02 * n * sigma
    if el - b0 >= 0.2 and rise_total >= 0.15 and rise_mid >= 0.1 \
            and rise_better and not end_plateau:
        kk = k_rise if k_rise > 0 else k
        _, b0r = l1_const(a, 0, kk)
        return finish_rise(t, a, sT, kk, b0r, el)

    if plat - b0 < max(0.16, sig_thresh(k, n - k)):
        return None
    delta = plat - b0
    sT3 = rolling_time_median(t, a, 3.0)
    onset = walkback_crossing(t, sT3, b0 + 0.42 * delta, k,
                              b0 + 0.18 * delta)
    return "step_stable", onset


def finish_rise(t, a, sT, k, b0, el):
    onset = cycle_rise_onset(t, a, sT, k, b0, el)
    if onset is None:
        onset = rise_onset(t, a, k, b0)
    return "sustained_rise", onset


def spike_scan(t, a, s, s7, sigma, sig_thresh, confirmed, end_level):
    """Backup spike detector: smoothed peak well above both the early and
    late baselines, with a sustained recovery afterwards."""
    n = len(t)
    i_pk = max(range(n), key=lambda i: s7[i])
    pk = s7[i_pk]
    if i_pk < 4 or n - i_pk < 4:
        return None
    _, b0 = l1_const(a, 0, i_pk)
    el = end_level()
    if pk - b0 < max(0.24, sig_thresh(i_pk, n - i_pk)):
        return None
    if el - b0 > 0.45 * (pk - b0) or pk - el < 0.18:
        return None
    thr = b0 + 0.3 * (pk - b0)
    k = i_pk
    while k > 0 and s[k - 1] > thr:
        k -= 1
    if not confirmed(k):
        return None
    spike_n = sum(1 for i in range(k, n) if a[i] > thr)
    _, recovered = recovery_segment(t, a, s7, i_pk, b0, pk)
    if spike_n < 3 or not recovered:
        return None
    sQ = rolling_time_quantile(t, a, 3.0, 0.75)
    pk_q = max(sQ[k:])
    onset = walkback_crossing(t, sQ, b0 + 0.35 * (pk_q - b0), i_pk,
                              b0 + 0.15 * (pk_q - b0))
    return "spike_recovery", onset


def rule_c(ta, t, a, s, sigma):
    n = len(t)
    span = t[-1] - t[0]
    if span <= 0:
        return False
    cut = t[0] + 0.7 * span
    pre = [a[i] for i in range(n) if t[i] <= cut]
    if len(pre) < 6:
        return False
    b0 = med(pre)
    thr = b0 + max(0.13, 2.5 * sigma)
    start = n
    dips = 0
    i = n - 1
    while i >= 0:
        if s[i] > thr:
            start = i
            dips = 0
        else:
            dips += 1
            if dips > 1 or start == n:
                break
        i -= 1
    if start >= n - 1:
        return False
    tail = [i for i in range(start, n) if a[i] > thr]
    cnt = len(tail)
    if cnt < 2 or cnt > 8:
        return False
    tail_level = med([a[i] for i in tail])
    if tail_level - b0 < max(0.18, 3.0 * sigma):
        return False
    first_elev_t = t[tail[0]]
    last_pre_t = None
    for tt in ta:
        if tt < first_elev_t:
            last_pre_t = tt
        else:
            break
    if last_pre_t is None:
        return False
    mid = 0.5 * (last_pre_t + first_elev_t)
    if ta[-1] - mid >= 7.0:
        return False
    if cnt > 5 and ta[-1] - mid >= 3.5:
        return False
    if len(tail) >= 3:
        first_v = a[tail[0]]
        last_v = med([a[i] for i in tail[-2:]])
        if first_v - last_v > 0.55 * (tail_level - b0) \
                and first_v > tail_level + 0.1:
            return False  # decaying restart transient
    w = 5
    for j in range(0, max(0, start - w)):
        if t[j + w - 1] - t[j] >= 5.0 and med(a[j:j + w]) >= tail_level - 0.12:
            return False  # return to an earlier high regime
    return True


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = solve(t, v)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
