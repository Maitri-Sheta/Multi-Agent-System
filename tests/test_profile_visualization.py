"""Integration checks using the actual profile produced on each upload."""
from io import StringIO
from unittest.mock import Mock

import pandas as pd
import pytest

from profiling import profile_dataframe
from visualization import choose_chart, prepare_chart, render_chart


def test_profile_to_scatter_with_missing_salary():
    frame = pd.read_csv(StringIO("employee_id,years,salary\n1,1,100\n2,2,200\n3,3,300\n4,4,\n"))
    profile = profile_dataframe(frame)
    ask = Mock(return_value='{"kind":"scatter","x":"years","y":"salary"}')
    choice = choose_chart(profile, ask)
    assert "employee_id" not in ask.call_args.args[0]
    points = render_chart(frame, profile, choice).axes[0].collections[0].get_offsets()
    assert points.tolist() == [[1, 100], [2, 200], [3, 300]]
    assert profile["rows"] == len(frame) == 4
    assert profile["missing"]["salary"] == 1
    with pytest.raises(ValueError):
        choose_chart(profile, lambda _: '{"kind":"histogram","x":"employee_id"}')


def test_profile_to_histogram_and_reject_stale_choice():
    frame = pd.DataFrame({"badge": [10, 11, 12], "score": [3, None, 7]})
    profile = profile_dataframe(frame, id_columns=["badge"])
    choice = choose_chart(profile, lambda _: '{"kind":"histogram","x":"score"}')
    assert prepare_chart(frame, profile, choice)["score"].tolist() == [3, 7]
    other = pd.DataFrame({"age": [21, 22]})
    with pytest.raises(ValueError):
        prepare_chart(other, profile_dataframe(other), choice)


def test_identifier_only_profile_skips_llm():
    profile = profile_dataframe(pd.DataFrame({"user_id": [1, 2]}))
    ask = Mock()
    with pytest.raises(ValueError, match="No numeric measurements"):
        choose_chart(profile, ask)
    ask.assert_not_called()
