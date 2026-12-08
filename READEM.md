# Exoplanet Finder

A Python tool that searches a star's light curve for periodic dips in brightness caused by a transiting planet. It uses the Box Least Squares (BLS) algorithm from Astropy and can download real Kepler, K2 or TESS data with Lightkurve.

## Features

- Cleaning: NaN removal, normalization and detrending with a running median
- BLS period search with a periodogram
- Estimates of period, transit duration, depth and planet-to-star radius ratio
- Phase-folded plot of the transit
- Built-in synthetic light curve for testing without internet
- Unit tests with `pytest`

## Requirements

- Python 3.9 or newer
- `numpy`, `matplotlib`, `astropy`, `lightkurve`, and `pytest` for tests

```
pip install -r requirements.txt
```

## Usage

```
python finder.py
python finder.py --target "Kepler-10" --mission Kepler -o kepler10.png
python finder.py --target "TOI-700" --mission TESS --max-period 40
```

![Result](kepler10.png)

## How it works

When a planet crosses in front of its star, the star's flux drops by about (R_planet / R_star)². BLS slides a box-shaped dip over many trial periods and finds the period where the data fits best. Folding the light curve at that period stacks all the transits on top of each other, making the dip clear.

## Running the tests

```
pytest
```

## Limitations

- BLS assumes box-shaped transits and a single planet
- The running-median detrending is simple and slow for very long light curves
- Real data may need stronger cleaning (outliers, stellar variability)

## Possible improvements

- Mask the found planet and search for a second one
- Fit a proper transit model (e.g. with `batman`)
- Faster detrending with a Savitzky-Golay or spline filter

## License

MIT