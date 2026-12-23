"""EPW-shaped cuts of real space photometry. All times are relative days."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from . import ground


@dataclass(frozen=True)
class Template:
    donor: str
    night: str
    start: float
    stop: float
    scatter: float
    beta: float
    zero: float
    slope: float
    curve: float
    role: str
    correlation: float


def generator(seed, star, source_file, row, mode):
    """No shared state or dependence on worker scheduling or Python hash randomization."""
    key = f"{seed}/{star}/{source_file}/{row}/{mode}".encode()
    return np.random.default_rng(int.from_bytes(sha256(key).digest()[:16], "little"))


def template(donor, night, eph):
    q = ground.night_quality(night, eph)
    if not (0 < q["scatter"] < 1 and np.isfinite(q["beta"])):
        return None
    t = night.time
    centre = eph.t0 + round((np.median(t) - eph.t0) / eph.period) * eph.period
    oot = ground._out_of_transit(ground._phase_offset(t, eph), eph.duration_days)
    if t[0] >= centre or t[-1] <= centre or oot.sum() < 5:
        return None
    x = 2 * (t - t[0]) / np.ptp(t) - 1
    # A quadratic in hour angle approximates the airmass curve near culmination.
    # Do not extrapolate a fit made on only one side of a transit.
    zero = np.median(night.flux[oot])
    slope = curve = 0.0
    if min(sum(oot & (t < centre)), sum(oot & (t > centre))) >= 3:
        coeff = np.polynomial.polynomial.polyfit(x[oot], night.flux[oot], 2)
        if np.all(np.isfinite(coeff)) and max(abs(coeff[1:])) < 0.2:
            zero, slope, curve = coeff
    # Estimate serial correlation only from nearby out-of-transit pairs.
    residual = ground.detrend_night(night, eph) - 1
    adjacent = oot[1:] & oot[:-1] & (np.diff(t) < 6 / 1440)
    correlation = 0.0
    if adjacent.sum() >= 8:
        left, right = residual[:-1][adjacent], residual[1:][adjacent]
        if np.std(left) > 0 and np.std(right) > 0:
            correlation = float(np.corrcoef(left, right)[0, 1])
    return Template(
        donor,
        night.identifier,
        t[0] - centre,
        t[-1] - centre,
        q["scatter"],
        q["beta"],
        zero,
        slope,
        curve,
        q["role"],
        correlation,
    )


def observed_epochs(time, eph):
    """Use only epochs with real samples in transit, without conditioning on flux."""
    cycles = np.rint((time - eph.t0) / eph.period).astype(int)
    offset = time - (eph.t0 + cycles * eph.period)
    return np.unique(cycles[abs(offset) < eph.duration_days / 2])


def bin_window(t, y):
    """Keep slow products native. Average finer samples in three-minute cells."""
    if len(t) < 2 or np.median(np.diff(t)) * 1440 >= 2.99:
        return t, y
    _, inv = np.unique(np.floor((t - t[0]) * 480), return_inverse=True)
    count = np.bincount(inv)
    return np.bincount(inv, weights=t) / count, np.bincount(inv, weights=y) / count


def inject(t, y, centre, draw, rng):
    """Inject correlated and independent noise plus an empirical nightly baseline."""
    lo, hi = np.searchsorted(t, centre + np.array([draw.start, draw.stop]))
    times, flux = bin_window(t[lo:hi], y[lo:hi])
    native = np.diff(t[lo:hi])
    x = 2 * (times - centre - draw.start) / (draw.stop - draw.start) - 1
    airmass = 1 + x * x
    trend = draw.zero + draw.slope * x + draw.curve * x * x
    # Variance of the mean of ten 3-minute points under 15-minute exponential
    # correlation, relative to independent samples. Cap at 80% red variance.
    k = np.arange(1, 10)
    excess = 2 * np.sum((1 - k / 10) * np.exp(-k / 5))
    red_fraction = np.clip(
        max(draw.correlation / np.exp(-1 / 5), (draw.beta**2 - 1) / excess), 0, 0.8
    )
    white = draw.scatter * np.sqrt(1 - red_fraction)
    red = draw.scatter * np.sqrt(red_fraction)
    z = rng.normal(size=len(times))
    for i, rho in enumerate(np.exp(-np.diff(times) * 1440 / 15), 1):
        z[i] = rho * z[i - 1] + np.sqrt(1 - rho * rho) * z[i]
    noisy = trend * (flux + red * z + white * rng.normal(size=len(times)))
    night = ground.Night(f"{draw.donor}/{draw.night}", times, noisy, trend * white, airmass)
    params = asdict(draw)
    params["native_min"] = float(np.median(native) * 1440) if len(native) else np.nan
    for name in ("night", "role", "scatter", "beta"):
        params["donor_" + name] = params.pop(name)
    return night, dict(white_sigma=white, red_sigma=red, **params)


def simulate(time, flux, eph, star, draws, rng, *, epochs=None):
    if epochs is None:
        epochs = observed_epochs(time, eph)
        rng.shuffle(epochs)
    quality = []
    good = []
    noise = []
    for i, (cycle, draw) in enumerate(zip(epochs, draws, strict=False)):
        night, params = inject(time, flux, eph.t0 + cycle * eph.period, draw, rng)
        q = ground.night_quality(night, eph)
        # Quality exits early for sparse nights. Still record the observed cadence.
        spacing = np.diff(night.time)
        params["window_min"] = float(np.median(spacing) * 1440) if len(spacing) else np.nan
        quality.append({**params, "cycle": cycle, "sequence": i, **q})
        if q["role"] == "qualifying":
            good.append((i, night))
        if q["role"] == "noise":
            noise.append((i, night))
    results = []
    if good:
        results.append(
            (
                "qualifying",
                [i for i, _ in good],
                ground.extract_at_ephemeris([n for _, n in good], eph, star),
            )
        )
    for i, night in noise:
        results.append(("noise", [i], ground.extract_at_ephemeris([night], eph, star)))
    return quality, results
