import argparse
import numpy as np
import matplotlib.pyplot as plt
from astropy.timeseries import BoxLeastSquares


def clean_flux(time, flux, window=401):
    """Normalize the flux and remove slow trends with a running median.

    Returns time, detrended flux (median ~ 1). The window is in data points
    and should be much longer than a transit.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    mask = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[mask], flux[mask]
    flux = flux / np.median(flux)

    window = min(window, len(flux) // 2 * 2 - 1)
    half = window // 2
    trend = np.empty_like(flux)
    for i in range(len(flux)):
        lo, hi = max(0, i - half), min(len(flux), i + half + 1)
        trend[i] = np.median(flux[lo:hi])
    return time, flux / trend


def find_transits(time, flux, min_period=0.5, max_period=20.0, n_periods=5000):
    """Run Box Least Squares and return the best period, duration, depth, t0."""
    if len(time) < 100:
        raise ValueError("Not enough data points")
    periods = np.linspace(min_period, max_period, n_periods)
    durations = np.array([0.04, 0.08, 0.12, 0.2])
    bls = BoxLeastSquares(time, flux)
    result = bls.power(periods, durations)
    best = np.argmax(result.power)
    return {
        "period": float(result.period[best]),
        "duration": float(result.duration[best]),
        "depth": float(result.depth[best]),
        "t0": float(result.transit_time[best]),
        "periods": result.period,
        "power": result.power,
    }


def planet_radius_ratio(depth):
    """Rp / Rstar from the transit depth: depth ~ (Rp / Rstar)^2."""
    if depth < 0:
        raise ValueError("Depth must be non-negative")
    return float(np.sqrt(depth))


def synthetic_light_curve(period=3.0, depth=0.01, duration=0.1, t0=1.0,
                          days=30.0, noise=0.001, seed=0):
    """Fake light curve with box-shaped transits, for tests and demos."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, days, 0.02)
    flux = np.ones_like(time)
    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    flux[np.abs(phase) < duration / 2] -= depth
    flux += rng.normal(0, noise, len(time))
    return time, flux


def plot_results(time, flux, found, output=None):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10))

    ax1.plot(time, flux, ".", markersize=2)
    ax1.set_xlabel("Time (days)")
    ax1.set_ylabel("Normalized flux")
    ax1.set_title("Light curve")

    ax2.plot(found["periods"], found["power"])
    ax2.axvline(found["period"], color="r", alpha=0.4)
    ax2.set_xlabel("Period (days)")
    ax2.set_ylabel("BLS power")
    ax2.set_title(f"Periodogram (best period: {found['period']:.3f} d)")

    p = found["period"]
    phase = (time - found["t0"] + 0.5 * p) % p - 0.5 * p
    ax3.plot(phase, flux, ".", markersize=2)
    ax3.set_xlim(-0.5, 0.5)
    ax3.set_xlabel("Days from mid-transit")
    ax3.set_ylabel("Normalized flux")
    ax3.set_title("Phase-folded light curve")

    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output}")
    else:
        plt.show()


def load_real_data(target, mission="Kepler"):
    """Download a light curve with lightkurve (needs internet)."""
    import lightkurve as lk
    search = lk.search_lightcurve(target, mission=mission)
    if len(search) == 0:
        raise ValueError(f"No data found for {target}")
    lc = search.download_all().stitch()
    return lc.time.value, lc.flux.value


def main():
    parser = argparse.ArgumentParser(description="Find transiting exoplanets with BLS")
    parser.add_argument("--target", help="Star name, e.g. 'Kepler-10' (downloads real data)")
    parser.add_argument("--mission", default="Kepler", help="Kepler, K2 or TESS")
    parser.add_argument("--max-period", type=float, default=20.0)
    parser.add_argument("-o", "--output", help="Save the plot to a file")
    args = parser.parse_args()

    try:
        if args.target:
            time, flux = load_real_data(args.target, args.mission)
        else:
            print("No target given: using a synthetic light curve (period 3.0 d)")
            time, flux = synthetic_light_curve()
        time, flux = clean_flux(time, flux)
        found = find_transits(time, flux, max_period=args.max_period)
    except ValueError as e:
        print(f"Error: {e}")
        return

    print(f"Best period:   {found['period']:.4f} days")
    print(f"Duration:      {found['duration']:.3f} days")
    print(f"Depth:         {found['depth']:.5f}")
    print(f"Rp / R_star:   {planet_radius_ratio(found['depth']):.3f}")

    plot_results(time, flux, found, args.output)


if __name__ == "__main__":
    main()