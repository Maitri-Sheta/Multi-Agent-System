"""Exercise F09 through F10 with real CrewAI and scripted model replies."""

from copy import deepcopy

import pytest

from orchestration import parse_csv, run_csv
from demo_model import DemoModel
from profiling import profile_dataframe
from results import ActiveRun, prepare_results

DATA = b"employee_id,years,salary\n1,1,100\n2,2,200\n3,3,300\n4,4,\n"
OTHER = DATA.replace(b"100", b"150").replace(b"300", b"250")


def analyze(data=DATA, target="salary", benchmark=None, search=None):
    model = DemoModel(profile_dataframe(parse_csv(data)), target, benchmark)
    if search is None:
        source = "mean-01" if benchmark is None else "comparison-01"
        search = lambda query: [{"source_id": source, "text": "Count recorded values."}]
    return run_csv(data, llm=model, measurement=target, benchmark=benchmark, search=search, defer_chart=True)


@pytest.fixture(scope="module")
def original():
    return analyze()


def test_same_mean_and_profile_cannot_substitute_an_upload(original):
    other = parse_csv(OTHER)
    assert profile_dataframe(other) == original["profile"]
    assert other.salary.mean() == original["results"][0]["finding"]["value"] == 200
    with pytest.raises(ValueError):
        prepare_results(other, original["profile"], original["results"],
                        original["report"], [original["chart"]])


def session(run, data=DATA, target="salary", benchmark=None):
    return ActiveRun(data, (target, benchmark, "Offline replay"), run, [])


SETTINGS = ("salary", None, "Offline replay")


def test_verified_download_and_single_chart(original):
    active = session(original)
    with pytest.raises(ValueError):
        active.download()
    output = active.prepare(DATA, SETTINGS, parse_csv(DATA))
    assert len(output["figures"]) == 1
    assert output["figures"][0].axes[0].collections[0].get_offsets()[:, 1].tolist() == [100, 200, 300]
    assert active.download() == original["report"]["markdown"].encode()
    assert b"mean-01" in active.download() and b"_origin" not in active.download()


@pytest.mark.parametrize("field", ["run_id", "claim", "markdown", "citation", "chart", "origin", "row"])
def test_wrong_evidence_revokes_download(original, field):
    run = deepcopy({k: v for k, v in original.items() if k != "figure"})
    active = session(run)
    frame = parse_csv(DATA)
    active.prepare(DATA, SETTINGS, frame)
    old_link = active.download
    if field == "run_id":
        run["run_id"] = "another-run"
    elif field == "claim":
        run["report"]["claims"][0]["text"] = "Average salary was 999."
    elif field == "markdown":
        run["report"]["markdown"] += "Salary was 999."
    elif field == "citation":
        run["results"][0]["finding"]["source_ids"] = ["invented"]
        run["results"][0]["guidance"]["source_id"] = "invented"
        run["report"]["markdown"] = run["report"]["markdown"].replace("mean-01", "invented")
    elif field == "chart":
        run["chart"] = {"kind": "histogram", "x": "years"}
    elif field == "origin":
        run["report"].pop("_origin")
    else:
        frame = parse_csv(OTHER)
    with pytest.raises(ValueError):
        active.prepare(DATA, SETTINGS, frame)
    with pytest.raises(ValueError):
        old_link()


def test_independent_sessions_same_filename_and_replacement(original):
    # File names are deliberately discarded at the upload boundary.
    first = {"salaries.csv": DATA}
    second = {"salaries.csv": OTHER}
    a, b = first["salaries.csv"], second["salaries.csv"]
    left = session(original, a)
    right = session(analyze(b), b)
    left.prepare(a, SETTINGS, parse_csv(a))
    right.prepare(b, SETTINGS, parse_csv(b))
    old_link = left.download
    assert left.download() != right.download()
    with pytest.raises(ValueError):
        left.prepare(b, SETTINGS, parse_csv(b))
    with pytest.raises(ValueError):
        old_link()
    assert right.download() == right.run["report"]["markdown"].encode()
    right.clear()
    with pytest.raises(ValueError):
        right.download()


def test_exchange_even_with_identical_inputs(original):
    later = analyze()
    assert later["run_id"] != original["run_id"]
    active = session(later)
    active.run = original
    with pytest.raises(ValueError):
        active.prepare(DATA, SETTINGS, parse_csv(DATA))
    with pytest.raises(ValueError):
        prepare_results(parse_csv(DATA), original["profile"], original["results"],
                        original["report"], [original["chart"]], expected_run_id=later["run_id"])


@pytest.mark.parametrize("settings", [
    ("years", None, "Offline replay"), ("salary", 100, "Offline replay"), ("salary", None, "Live Groq")
])
def test_setting_change_invalidates_download(original, settings):
    active = session(original)
    active.prepare(DATA, SETTINGS, parse_csv(DATA))
    with pytest.raises(ValueError):
        active.prepare(DATA, settings, parse_csv(DATA))
    with pytest.raises(ValueError):
        active.download()


@pytest.mark.parametrize("data,target,benchmark,expected", [
    (DATA, "salary", 100, b"comparison-01"),
    (b"id,name\n1,Ann\n2,Bo", None, None, b"No eligible numeric measurements"),
    (b"cost\n5\n5\n5", "cost", 100, b"nonzero variance"),
])
def test_comparison_and_skips(data, target, benchmark, expected):
    run = analyze(data, target, benchmark)
    active = session(run, data, target, benchmark)
    output = active.prepare(data, (target, benchmark, "Offline replay"), parse_csv(data))
    assert expected in active.download()
    assert len(output["figures"]) == int(target is not None)


def test_unavailable_search():
    def unavailable(query):
        raise RuntimeError("private")

    active = session(analyze(search=unavailable))
    active.prepare(DATA, SETTINGS, parse_csv(DATA))
    assert b"guidance search unavailable" in active.download()
    assert b"private" not in active.download()
