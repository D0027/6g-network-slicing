"""Digital twin kernels of one 6G cell (exported from the Kaggle notebook).

numba is optional: with it the kernels are compiled, without it they run as plain Python (slower, same maths).
Set DELTA_NO_NUMBA=1 to force the pure-Python path.
"""
import os
import numpy as np

try:
    if os.environ.get("DELTA_NO_NUMBA"):
        raise ImportError
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

T = 1000            # TTIs (1 ms) per decision window -> 1 s
QMAX = 384          # max queued batches per slice
BITS_PER_SE = 1e5   # bits per TTI per unit spectral efficiency for a 100 MHz carrier (share = 1.0)
BIG = 5000.0

# columns of the slice parameter table
(P_KIND, P_PERIOD, P_FRAME, P_SIG, P_HAP, P_CHUNK, P_PKT, P_RPD, P_MCS, P_FIXED, P_SLA,
 P_RHO, P_FSIG, P_BLER, P_HARQ, P_SEMAX, P_SLEN) = range(17)


@njit
def gen_slice(sp, n, mu, storm_frac, storm_start, bw, seed):
    '''Allocation-independent randomness of one slice in one window: arrivals, HARQ extras, channel.'''
    np.random.seed(seed)
    arr_bits = np.zeros(T)
    arr_w = np.zeros(T)
    arr_x = np.zeros(T)
    capu = np.zeros(T)
    kind = int(sp[P_KIND])
    base_bits = 0.0
    storm_bits = 0.0
    ni = int(n + 0.5)
    if kind == 0:
        period = int(sp[P_PERIOD])
        cnt = np.zeros(period)
        for j in range(ni):
            cnt[np.random.randint(0, period)] += 1.0
        for t in range(T):
            k = int(cnt[t % period])
            b = 0.0
            for _ in range(k):
                b += sp[P_FRAME] * np.exp(sp[P_SIG] * np.random.randn() - 0.5 * sp[P_SIG] * sp[P_SIG])
            w = float(k)
            if sp[P_HAP] > 0.0 and ni > 0:
                b += sp[P_HAP] * ni
                w += ni
            arr_bits[t] = b
            arr_w[t] = w
    elif kind == 1:
        lam = n * sp[P_CHUNK] / T
        for t in range(T):
            k = np.random.poisson(lam) if lam > 0 else 0
            b = 0.0
            for _ in range(k):
                b += sp[P_FRAME] * np.exp(sp[P_SIG] * np.random.randn() - 0.5 * sp[P_SIG] * sp[P_SIG])
            arr_bits[t] = b
            arr_w[t] = float(k)
    else:
        lam = n * sp[P_RPD] / T
        slen = int(sp[P_SLEN])
        lam_s = n * storm_frac / slen if storm_frac > 0.0 else 0.0
        s0 = int(storm_start)
        for t in range(T):
            k = np.random.poisson(lam) if lam > 0 else 0
            ks = 0
            if lam_s > 0.0 and t >= s0 and t < s0 + slen:
                ks = np.random.poisson(lam_s)
            arr_bits[t] = (k + ks) * sp[P_PKT]
            arr_w[t] = float(k + ks)
            base_bits += k * sp[P_PKT]
            storm_bits += ks * sp[P_PKT]
    if kind != 2:
        base_bits = arr_bits.sum()
    for t in range(T):
        if arr_bits[t] > 0.0 and np.random.random() < sp[P_BLER]:
            arr_x[t] = sp[P_HARQ]
    f = sp[P_FSIG] * np.random.randn()
    r = sp[P_RHO]
    q = np.sqrt(1.0 - r * r) * sp[P_FSIG]
    ssum = 0.0
    for t in range(T):
        f = r * f + q * np.random.randn()
        s_db = mu + f
        ssum += s_db
        se = sp[P_MCS] * 0.75 * np.log2(1.0 + 10.0 ** (s_db / 10.0))
        if se > sp[P_SEMAX]:
            se = sp[P_SEMAX]
        capu[t] = bw * BITS_PER_SE * se
    return arr_bits, arr_w, arr_x, capu, base_bits, storm_bits, ssum / T


@njit
def queue_sim(arr_bits, arr_w, arr_x, capu, a, sla, fixed, qb, qt, qw, qx, qc, ptr):
    '''FIFO queue of a slice for one window with share `a`. Mutates the queue state. Returns 10 stats.'''
    head = ptr[0]
    cnt = ptr[1]
    for i in range(cnt):
        qt[(head + i) % QMAX] -= T
    lat = np.empty(T + 2 * QMAX + 8)
    lw = np.empty(T + 2 * QMAX + 8)
    nl = 0
    dropped_w = 0.0
    served = 0.0
    cap_tot = 0.0
    for t in range(T):
        if arr_bits[t] > 0.0:
            if cnt >= QMAX:
                dropped_w += arr_w[t]
            else:
                idx = (head + cnt) % QMAX
                qb[idx] = arr_bits[t]
                qt[idx] = float(t)
                qw[idx] = arr_w[t]
                qx[idx] = arr_x[t]
                qc[idx] = 0.0
                cnt += 1
        cap = a * capu[t]
        cap_tot += cap
        while cap > 0.0 and cnt > 0:
            take = cap if cap < qb[head] else qb[head]
            qb[head] -= take
            cap -= take
            served += take
            if qb[head] <= 1e-6:
                if qc[head] < 0.5:               # not yet counted as overdue
                    lat[nl] = (t - qt[head] + 1.0) + fixed + qx[head]
                    lw[nl] = qw[head]
                    nl += 1
                head = (head + 1) % QMAX
                cnt -= 1
    # Batches still queued are judged now (exactly once): if, at the current service rate, they cannot finish
    # within the SLA, they are counted as violations immediately. This removes the censoring that would make
    # starving a slice look free in the window in which the damage is done.
    rate = cap_tot / T                       # bits per TTI at the share used in this window
    cum = 0.0
    for i in range(cnt):
        idx = (head + i) % QMAX
        cum += qb[idx]
        if qc[idx] < 0.5:
            wait = (T - qt[idx]) + fixed + qx[idx]
            proj = wait + (cum / rate if rate > 0.0 else BIG)
            if proj > sla:
                qc[idx] = 1.0
                lat[nl] = min(proj, BIG)
                lw[nl] = qw[idx]
                nl += 1
    tot_w = dropped_w
    for i in range(nl):
        tot_w += lw[i]
    out = np.zeros(10)
    if tot_w > 0.0:
        vw = dropped_w
        for i in range(nl):
            if lat[i] > sla:
                vw += lw[i]
        out[3] = vw / tot_w
        p50 = -1.0
        p95 = -1.0
        p99 = -1.0
        if nl > 0:
            order = np.argsort(lat[:nl])
            cw = 0.0
            for j in range(nl):
                i = order[j]
                cw += lw[i]
                fr = cw / tot_w
                if p50 < 0.0 and fr >= 0.5:
                    p50 = lat[i]
                if p95 < 0.0 and fr >= 0.95:
                    p95 = lat[i]
                if p99 < 0.0 and fr >= 0.99:
                    p99 = lat[i]
        out[0] = BIG if p50 < 0.0 else min(p50, BIG)
        out[1] = BIG if p95 < 0.0 else min(p95, BIG)
        out[2] = BIG if p99 < 0.0 else min(p99, BIG)
        out[5] = dropped_w / tot_w
    out[4] = served / 1e6
    bl = 0.0
    for i in range(cnt):
        bl += qb[(head + i) % QMAX]
    out[6] = bl
    out[7] = served / cap_tot if cap_tot > 0.0 else 0.0
    out[8] = tot_w
    out[9] = (T - qt[head]) if cnt > 0 else 0.0
    ptr[0] = head
    ptr[1] = cnt
    return out


@njit(parallel=True)
def sweep_slice(arr_bits, arr_w, arr_x, capu, avals, sla, fixed, qb, qt, qw, qx, qc, ptr):
    K = avals.shape[0]
    res = np.zeros((K, 10))
    for k in prange(K):
        b2 = qb.copy()
        t2 = qt.copy()
        w2 = qw.copy()
        x2 = qx.copy()
        c2 = qc.copy()
        p2 = ptr.copy()
        res[k, :] = queue_sim(arr_bits, arr_w, arr_x, capu, avals[k], sla, fixed, b2, t2, w2, x2, c2, p2)
    return res


@njit
def dp_alloc(cost, total_units):
    '''Exact minimum-cost split of `total_units` resource units (>=1 per slice). cost: [E, S, U] for 1..U units.'''
    E, S, U = cost.shape
    out = np.zeros((E, S), np.int64)
    INF = 1e18
    for e in range(E):
        V = np.full((S + 1, total_units + 1), INF)
        B = np.zeros((S + 1, total_units + 1), np.int64)
        V[0, 0] = 0.0
        for s in range(S):
            for j in range(total_units + 1):
                if V[s, j] >= INF:
                    continue
                for u in range(1, U + 1):
                    jj = j + u
                    if jj > total_units:
                        break
                    c = V[s, j] + cost[e, s, u - 1]
                    if c < V[s + 1, jj]:
                        V[s + 1, jj] = c
                        B[s + 1, jj] = u
        j = total_units
        for s in range(S - 1, -1, -1):
            u = B[s + 1, j]
            out[e, s] = u
            j -= u
    return out

