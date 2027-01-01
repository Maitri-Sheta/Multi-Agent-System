"""F01. Produce the shared profile entirely in memory."""

import re
from collections.abc import Sequence
from typing import TypedDict

import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


class Profile(TypedDict):
    rows: int
    duplicates: int
    numeric: list[str]
    identifiers: list[str]
    missing: dict[str, int]


# Match id, employee_id, CustomerID and orderId, but not "paid" or "valid".
_ID_SUFFIX = re.compile(r"(?:^|[^a-zA-Z0-9])(?i:id|uuid|guid)$|(?<=[a-z0-9])(?:ID|Id|UUID|Guid)$")


def profile_dataframe(frame: pd.DataFrame, *, id_columns: Sequence[str] = ()) -> Profile:
    """Profile one parsed CSV without changing its rows, column order, or types.

    Use id_columns for additional identifiers whose names follow another convention.
    Uniqueness alone says nothing about whether a column is a measurement.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Expected at least one row and one column.")
    if not frame.columns.is_unique or any(
        not isinstance(name, str) or not name.strip() for name in frame
    ):
        raise ValueError("Column names must be unique nonblank strings.")
    if isinstance(id_columns, str) or not isinstance(id_columns, Sequence) or any(
        not isinstance(name, str) or name not in frame for name in id_columns
    ):
        raise ValueError("id_columns must be a sequence of existing column names.")

    excluded = set(id_columns)
    identifiers = []
    numeric = []
    for name, dtype in frame.dtypes.items():
        if name in excluded or _ID_SUFFIX.search(name.strip()):
            identifiers.append(name)
        elif is_numeric_dtype(dtype) and not is_bool_dtype(dtype) and not is_complex_dtype(dtype):
            numeric.append(name)

    return {
        "rows": len(frame),
        "duplicates": int(frame.duplicated().sum()),
        "numeric": numeric,
        "identifiers": identifiers,
        "missing": {name: int(count) for name, count in frame.isna().sum().items()},
    }
