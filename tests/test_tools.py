import json

import numpy as np
import pandas as pd
import pytest

import tools


def test_load_csv_supports_delimiters_and_dates():
    raw = b"id;score;day\n1;10.5;2026-01-01\n2;;2026-01-02\n"
    df = tools.load_csv(raw, "sample.csv", delimiter=";")

    assert list(df.columns) == ["id", "score", "day"]
    assert pd.api.types.is_datetime64_any_dtype(df["day"])
    schema = tools.dataset_schema(df)
    assert [col["kind"] for col in schema] == ["numeric", "numeric", "datetime"]


@pytest.mark.parametrize(
    ("raw", "filename", "delimiter", "match"),
    [
        (b"a,b\n1,2", "data.xlsx", ",", r"\.csv"),
        (b"", "empty.csv", ",", "empty"),
        (b"a,a\n1,2", "dup.csv", ",", "unique"),
        (b"a, \n1,2", "blank.csv", ",", "non-empty"),
        (b"a,b\n1,\xff", "bad_utf8.csv", ",", "UTF-8"),
        (b"a,b\n1,2", "bad_delim.csv", "::", "single character"),
    ],
)
def test_load_csv_rejects_invalid_inputs(raw, filename, delimiter, match):
    with pytest.raises(ValueError, match=match):
        tools.load_csv(raw, filename, delimiter=delimiter)


def test_profile_and_column_statistics():
    df = pd.DataFrame({
        "team": ["secret_alpha", "secret_beta", "secret_alpha", None],
        "score": [2.0, 4.0, 6.0, np.inf],
        "flag": [True, False, True, False],
    })
    profile, _ = tools.profile_dataset(df)
    assert profile["rows"] == 4
    assert profile["columns"] == 3
    assert profile["missing_cells"] == 1
    assert "secret_alpha" not in json.dumps(profile)

    stats, warnings = tools.column_statistics(df, "score")
    assert stats["mean"] == 4.0
    assert stats["median"] == 4.0
    assert stats["count"] == 3
    assert warnings

    flag_stats, _ = tools.column_statistics(df, "flag")
    assert flag_stats["kind"] == "boolean"
    assert "mean" not in flag_stats


def test_query_table_filters_groups_and_aggregates():
    df = pd.DataFrame({
        "country": ["UK", "UK", "FR", None],
        "qty": [-2, 5, -1, 3],
        "active": [True, False, True, True],
    })
    filtered = tools.execute_tool(df, "query_table", {
        "aggregation": "count",
        "filters": [
            {"column": "country", "operator": "eq", "value": "UK"},
            {"column": "qty", "operator": "lt", "value": 0},
        ],
    })["data"]
    assert filtered["rows"] == [{"value": 1}]

    grouped = tools.execute_tool(df, "query_table", {
        "aggregation": "sum",
        "column": "qty",
        "group_by": "country",
        "sort_by": "value",
        "descending": True,
    })["data"]
    assert grouped["rows"][0] == {"group": "UK", "value": 3}

    null_rows = tools.execute_tool(df, "query_table", {
        "filters": [{"column": "country", "operator": "eq", "value": None}],
    })["data"]
    assert len(null_rows["rows"]) == 1
    assert null_rows["rows"][0]["qty"] == 3

    bool_rows = tools.execute_tool(df, "query_table", {
        "filters": [{"column": "active", "operator": "eq", "value": True}],
    })["data"]
    assert bool_rows["rows_matched"] == 3


def test_correlation_and_outliers():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 100], "y": [2, 4, 6, 8, 200], "const": [5, 5, 5, 5, 5]})

    pearson = tools.execute_tool(df, "correlation", {"x": "x", "y": "y"})["data"]
    assert pearson["coefficient"] == pytest.approx(1.0)

    spearman = tools.execute_tool(df, "correlation", {"x": "x", "y": "y", "method": "spearman"})["data"]
    assert spearman["coefficient"] == pytest.approx(1.0)

    const_corr = tools.execute_tool(df, "correlation", {"x": "const", "y": "y"})
    assert const_corr["data"]["coefficient"] is None
    assert const_corr["warnings"]

    outliers = tools.execute_tool(df, "detect_outliers", {"column": "x"})["data"]
    assert outliers["count"] == 1
    assert outliers["q1"] == 2.0
    assert outliers["q3"] == 4.0


def test_charts_and_build_figure():
    df = pd.DataFrame({
        "group": ["a", "a", "b"],
        "x": [1, 2, 3],
        "y": [10.0, 20.0, 30.0],
    })
    for args in [
        {"kind": "bar", "x": "group"},
        {"kind": "bar", "x": "group", "y": "y"},
        {"kind": "line", "x": "x", "y": "y"},
        {"kind": "scatter", "x": "x", "y": "y"},
        {"kind": "histogram", "x": "y"},
    ]:
        res = tools.execute_tool(df, "create_chart", args)
        fig = tools.build_figure(res["data"])
        assert len(fig.data) == 1


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("drop_table", {}),
        ("column_statistics", {"column": "missing"}),
        ("column_statistics", {"column": "x", "extra": 1}),
        ("correlation", {"x": "flag", "y": "x"}),
        ("detect_outliers", {"column": "name"}),
        ("query_table", {"filters": [{"column": "x", "operator": "eq", "value": "bad"}]}),
        ("create_chart", {"kind": "pie", "x": "name"}),
    ],
)
def test_execute_tool_rejects_invalid_calls(name, args):
    df = pd.DataFrame({"x": [1, 2], "flag": [True, False], "name": ["a", "b"]})
    with pytest.raises(ValueError):
        tools.execute_tool(df, name, args)
