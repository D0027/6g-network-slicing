import numpy as np
from .twin_core import *
from .twin_core import P_KIND, P_PERIOD, P_FRAME, P_SIG, P_HAP, P_CHUNK, P_PKT, P_RPD, P_MCS, P_FIXED, P_SLA, P_RHO, P_FSIG, P_BLER, P_HARQ, P_SEMAX, P_SLEN

S = 5
SLICES = [
    dict(name="Remote surgery", short="Surgery", kind=0, period=33, frame=320e3, sig=0.12, hap=4000, mcs=0.7, fixed=2, sla=10, rho=0.995, fsig=1.5, bler=1e-4, harq=4, semax=4.0, mu0=20.0, w=100.0),
    dict(name="XR / VR gaming", short="VR", kind=0, period=11, frame=112e3, sig=0.25, hap=0, mcs=0.85, fixed=5, sla=20, rho=0.99, fsig=2.5, bler=1e-3, harq=4, semax=5.0, mu0=16.0, w=10.0),
    dict(name="Video streaming", short="Streaming", kind=1, chunk=0.5, frame=4e6, sig=0.4, mcs=1.0, fixed=20, sla=1500, rho=0.995, fsig=3.0, bler=0.1, harq=8, semax=5.5, mu0=14.0, w=6.0),
    dict(name="Massive IoT", short="IoT", kind=2, rpd=1 / 30, pkt=1600, slen=300, mcs=0.8, fixed=10, sla=300, rho=0.99, fsig=2.0, bler=0.05, harq=8, semax=4.0, mu0=8.0, w=6.0),
    dict(name="Autonomous driving (V2X)", short="V2X", kind=0, period=33, frame=60e3, sig=0.2, hap=0, mcs=0.75, fixed=3, sla=15, rho=0.9, fsig=5.0, bler=5e-4, harq=4, semax=4.5, mu0=12.0, w=40.0),
]
SP = np.zeros((S, 17))
for i, d in enumerate(SLICES):
    SP[i, P_KIND] = d["kind"]; SP[i, P_PERIOD] = d.get("period", 1); SP[i, P_FRAME] = d.get("frame", 0); SP[i, P_SIG] = d.get("sig", 0)
    SP[i, P_HAP] = d.get("hap", 0); SP[i, P_CHUNK] = d.get("chunk", 0); SP[i, P_PKT] = d.get("pkt", 0); SP[i, P_RPD] = d.get("rpd", 0)
    SP[i, P_MCS] = d["mcs"]; SP[i, P_FIXED] = d["fixed"]; SP[i, P_SLA] = d["sla"]; SP[i, P_RHO] = d["rho"]; SP[i, P_FSIG] = d["fsig"]
    SP[i, P_BLER] = d["bler"]; SP[i, P_HARQ] = d["harq"]; SP[i, P_SEMAX] = d["semax"]; SP[i, P_SLEN] = d.get("slen", 1)
WEIGHTS = np.array([d["w"] for d in SLICES])
SLA = SP[:, P_SLA].copy()
FIXED = SP[:, P_FIXED].copy()


def ar1(rng, W, rho, sd):
    x = np.zeros(W)
    z = rng.normal(0, sd * np.sqrt(1 - rho ** 2), W)
    x[0] = rng.normal(0, sd)
    for t in range(1, W):
        x[t] = rho * x[t - 1] + z[t]
    return x


def make_episode(seed, W, load_scale=1.0, sinr_shift=0.0):
    rng = np.random.default_rng(seed)
    n = np.zeros((S, W)); mu = np.zeros((S, W))
    t = rng.exponential(40.0)
    while t < W:
        d = rng.uniform(40, 200)
        n[0, int(t):int(min(W, t + d))] += 1
        t += rng.exponential(60.0)
    n[0] = np.minimum(n[0], 6)
    vr = rng.uniform(3, 6) + ar1(rng, W, 0.95, 0.6)
    for _ in range(rng.poisson(max(1.0, W / 200))):
        t0 = int(rng.integers(0, W)); up = int(rng.integers(8, 25)); hold = int(rng.integers(15, 60)); dn = int(rng.integers(10, 30))
        prof = np.concatenate([np.linspace(0, 1, up), np.ones(hold), np.linspace(1, 0, dn)])
        e = min(W - t0, len(prof))
        vr[t0:t0 + e] += rng.uniform(4, 9) * prof[:e]
    n[1] = np.clip(vr, 0, 20)
    P = rng.uniform(150, 400); ph = rng.uniform(0, 2 * np.pi)
    n[2] = np.clip(rng.uniform(12, 20) * (1 + 0.45 * np.sin(2 * np.pi * np.arange(W) / P + ph)) + ar1(rng, W, 0.9, 1.0), 0, 45)
    n[3] = np.clip(rng.uniform(12000, 24000) + ar1(rng, W, 0.99, 300), 1000, 40000)
    storm_frac = np.zeros(W); storm_start = np.zeros(W)
    phase = int(rng.integers(0, 30))
    for w in range(W):
        if (w + phase) % 30 == 0:
            storm_frac[w] = rng.uniform(0.10, 0.22); storm_start[w] = rng.integers(0, 600)
    n[4] = np.clip(rng.uniform(5, 14) * (1 + 0.5 * np.sin(2 * np.pi * np.arange(W) / rng.uniform(120, 300) + rng.uniform(0, 6.28))) + ar1(rng, W, 0.93, 1.5), 0, 40)
    for s in range(S):
        mu[s] = SLICES[s]["mu0"] + rng.normal(0, 1.0) + ar1(rng, W, 0.97, 0.7)
    for _ in range(rng.poisson(max(1.0, W / 150))):
        t0 = int(rng.integers(0, W)); ln = int(rng.integers(8, 25))
        mu[4, t0:t0 + ln] -= rng.uniform(6, 9)
    n = n * load_scale
    mu = mu + sinr_shift
    return dict(seed=int(seed), n=n, mu=mu, storm_frac=storm_frac * (1.0), storm_start=storm_start, W=W)


def wseed(ep_seed, w, s):
    return int((ep_seed * 1_000_003 + w * 17 + s * 131) % 2_147_483_647)


def gen_window(ep, w, s, bw=1.0):
    sf = ep["storm_frac"][w] if s == 3 else 0.0
    return gen_slice(SP[s], ep["n"][s, w], ep["mu"][s, w], sf, ep["storm_start"][w], bw, wseed(ep["seed"], w, s))


def observe(ep, bw=1.0):
    '''Realised offered load (Mbps: base, storm) and mean SINR per slice and window: [S, W, 3].'''
    W = ep["W"]
    obs = np.zeros((S, W, 3))
    for w in range(W):
        for s in range(S):
            g = gen_window(ep, w, s, bw)
            obs[s, w] = (g[4] / 1e6, g[5] / 1e6, g[6])
    return obs

