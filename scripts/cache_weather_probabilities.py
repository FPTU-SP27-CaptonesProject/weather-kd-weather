"""Precompute calibrated weather probabilities for every fixed student manifest.

    python scripts/cache_weather_probabilities.py --config configs/weather-v4.yaml
"""
import sys

from wkd_weather.cli import parse
from wkd_weather.pipeline import WeatherContext, cache_probabilities


def main() -> int:
    cfg = parse(__doc__)
    print(cache_probabilities(WeatherContext(cfg)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
