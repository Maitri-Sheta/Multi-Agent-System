from io import StringIO

import pandas as pd
import pytest

from profiling import profile_dataframe


def test_shared_profile_contract():
    data = pd.read_csv(StringIO("employee_id,years,salary\n1,1,100\n2,2,200\n3,3,300\n4,4,\n"))
    assert profile_dataframe(data) == {
        "rows": 4,
        "duplicates": 0,
        "numeric": ["years", "salary"],
        "identifiers": ["employee_id"],
        "missing": {"employee_id": 0, "years": 0, "salary": 1},
    }


def test_repeated_rows_nulls_and_non_measurements():
    data = pd.DataFrame({
        "CustomerID": [5, 5, 5, 5],
        "paid": [True, True, True, False],
        "cost": pd.array([None, None, None, 4], dtype="Int64"),
        "state": ["NY", "NY", "NY", "WA"],
    })
    before = data.copy(deep=True)
    assert profile_dataframe(data) == {
        "rows": 4,
        "duplicates": 2,
        "numeric": ["cost"],
        "identifiers": ["CustomerID"],
        "missing": {"CustomerID": 0, "paid": 0, "cost": 3, "state": 0},
    }
    pd.testing.assert_frame_equal(data, before)


def test_identifier_tokens_and_explicit_identifier_preserve_order():
    data = pd.DataFrame({"ID": [1], "order no": [2], "paid": [3], "store-id": [4], "orderId": [5]})
    result = profile_dataframe(data, id_columns=["order no"])
    assert result["identifiers"] == ["ID", "order no", "store-id", "orderId"]
    assert result["numeric"] == ["paid"]
    with pytest.raises(ValueError, match="id_columns"):
        profile_dataframe(data, id_columns=["absent"])


@pytest.mark.parametrize("frame", [
    pd.DataFrame(), pd.DataFrame(columns=["a"]), pd.DataFrame([[1, 2]], columns=["x", "x"]),
    pd.DataFrame({" ": [1]}), pd.DataFrame({0: [1]}),
])
def test_reject_ambiguous_or_empty_inputs(frame):
    with pytest.raises(ValueError):
        profile_dataframe(frame)
