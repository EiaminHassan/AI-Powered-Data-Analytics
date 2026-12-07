"""Country name -> ISO-3 code mapping for the 18 countries in the dataset (used by the country map)."""

from __future__ import annotations

import pandas as pd

COUNTRY_TO_ISO3: dict[str, str] = {
    "USA": "USA",
    "Canada": "CAN",
    "Mexico": "MEX",
    "UK": "GBR",
    "Germany": "DEU",
    "France": "FRA",
    "Italy": "ITA",
    "Spain": "ESP",
    "China": "CHN",
    "India": "IND",
    "Japan": "JPN",
    "Singapore": "SGP",
    "South Korea": "KOR",
    "Egypt": "EGY",
    "Jordan": "JOR",
    "Kuwait": "KWT",
    "Saudi Arabia": "SAU",
    "UAE": "ARE",
}


def to_iso3(countries: pd.Series) -> pd.Series:
    """Map country names to ISO-3 codes.

    Args:
        countries: Country names as written in the dataset (str or category dtype).

    Returns:
        A str Series of ISO-3 codes with the same index.

    Raises:
        ValueError: If any country is not in COUNTRY_TO_ISO3 (all unmapped names are listed).
    """
    names = countries.astype("str")
    unknown = sorted(set(names) - set(COUNTRY_TO_ISO3))
    if unknown:
        raise ValueError(f"No ISO-3 code for: {', '.join(unknown)}")
    return names.map(COUNTRY_TO_ISO3).astype("str")
