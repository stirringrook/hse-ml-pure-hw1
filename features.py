import re

import numpy as np
import pandas as pd


TARGET = "selling_price"
NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power"]
CATEGORICAL = ["fuel", "seller_type", "transmission", "owner"]
FEATURES = NUMERIC + ["seats"] + CATEGORICAL
UNITS = {"mileage": r"kmpl|km/kg", "engine": "cc", "max_power": "bhp"}


def parse_numbers(series):
    """Convert dataset values such as '1248 CC' and '74 bhp' to floats."""
    values = series.astype("string").str.strip()
    if series.name in UNITS:
        values = values.str.replace(
            rf"\s*(?:{UNITS[series.name]})$", "", regex=True, flags=re.IGNORECASE
        ).str.strip()
    values = values.replace("", pd.NA)
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    return numbers, values


def prediction_features(frame):
    """Select the input columns and validate values before calling the pipeline."""
    missing = [column for column in FEATURES if column not in frame]
    if missing:
        raise ValueError(f"В CSV нет столбцов: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("В CSV нет строк с автомобилями.")

    parsed = frame[FEATURES].copy()
    for column in NUMERIC + ["seats"]:
        numbers, original = parse_numbers(parsed[column])
        invalid = original.notna() & (~np.isfinite(numbers) | numbers.lt(0))
        if column in {"year", "seats"}:
            invalid |= numbers.notna() & (numbers.lt(1) | numbers.mod(1).ne(0))
        if invalid.any():
            lines = ", ".join(str(position + 1) for position in np.flatnonzero(invalid)[:5])
            raise ValueError(f"Проверьте значения «{column}» в строках данных: {lines}.")
        parsed[column] = numbers
    for column in CATEGORICAL:
        values = parsed[column].astype("string").str.strip().replace("", pd.NA)
        parsed[column] = values.to_numpy(dtype=object, na_value=np.nan)
    return parsed
