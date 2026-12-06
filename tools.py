"""CSV loading, schema inspection, validated Pandas tools, and Plotly charts."""

import csv
import io
import json
import math
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go


MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_ROWS = 200_000
MAX_COLUMNS = 100
MAX_TABLE_ROWS = 20
MAX_CHART_POINTS = 500
MAX_CHART_GROUPS = 30
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$")


def _is_numeric(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and not pd.api.types.is_complex_dtype(series)
    )


def _column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if _is_numeric(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def _clean_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value if isinstance(value, str) else str(value)


def _require_column(df: pd.DataFrame, name: str) -> pd.Series:
    if not isinstance(name, str) or name not in df.columns:
        raise ValueError(f"Unknown column: {name!r}.")
    return df[name]


def _require_numeric(df: pd.DataFrame, name: str) -> pd.Series:
    series = _require_column(df, name)
    if not _is_numeric(series):
        raise ValueError(f"Column {name!r} must be numeric.")
    return series


def _finite_numeric(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric[np.isfinite(numeric)]


def _frame_to_rows(df: pd.DataFrame) -> tuple[list[str], list[dict]]:
    cols = [str(c) for c in df.columns]
    rows = [
        {col: _clean_value(row[i]) for i, col in enumerate(cols)}
        for row in df.itertuples(index=False, name=None)
    ]
    return cols, rows


def load_csv(raw_bytes: bytes, filename: str, delimiter: str = ",") -> pd.DataFrame:
    """Load and validate an arbitrary UTF-8 CSV file using Pandas."""
    if not isinstance(filename, str) or not filename.lower().endswith(".csv"):
        raise ValueError("Please upload a .csv file.")
    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB limit.")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in '\r\n"':
        raise ValueError("CSV delimiter must be a single character other than a quote or newline.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("The CSV file must be valid UTF-8 text.") from exc

    header = next(csv.reader(io.StringIO(text), delimiter=delimiter), [])
    if not header or any(not name.strip() for name in header):
        raise ValueError("The first row must contain non-empty column names.")
    if len(header) > MAX_COLUMNS:
        raise ValueError(f"Dataset exceeds {MAX_COLUMNS} columns.")
    if len(set(header)) != len(header):
        raise ValueError("Column names must be unique.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=delimiter, encoding="utf-8-sig")
    except Exception as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc
    if len(df) > MAX_ROWS:
        raise ValueError(f"Dataset exceeds {MAX_ROWS:,} rows.")

    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            non_null = df[col].dropna().astype(str)
            if not non_null.empty and non_null.str.match(_ISO_DATE_RE).all():
                parsed = pd.to_datetime(df[col], format="ISO8601", errors="coerce")
                if parsed.loc[non_null.index].notna().all():
                    df[col] = parsed
    return df


def dataset_schema(df: pd.DataFrame) -> list[dict]:
    """Return column names, analytical kinds, and Pandas dtypes."""
    return [{"name": str(c), "kind": _column_kind(df[c]), "dtype": str(df[c].dtype)} for c in df.columns]


def column_statistics(df: pd.DataFrame, column: str) -> tuple[dict, list[str]]:
    """Compute descriptive statistics for one named column."""
    series = _require_column(df, column)
    kind = _column_kind(series)
    missing = int(series.isna().sum())
    stats = {"column": column, "kind": kind, "dtype": str(series.dtype),
             "count": int(len(series) - missing), "missing": missing,
             "unique": int(series.nunique(dropna=True))}
    warnings = []
    if kind == "numeric":
        valid = _finite_numeric(series)
        non_finite = int(len(series.dropna()) - len(valid))
        if non_finite:
            warnings.append(f"Excluded {non_finite} non-finite value(s).")
        stats["count"] = int(len(valid))
        if not valid.empty:
            stats.update({
                "min": _clean_value(valid.min()), "max": _clean_value(valid.max()),
                "mean": _clean_value(valid.mean()), "median": _clean_value(valid.median()),
                "std": _clean_value(valid.std()) if len(valid) > 1 else None,
                "q1": _clean_value(valid.quantile(0.25)), "q3": _clean_value(valid.quantile(0.75)),
            })
    elif kind == "datetime":
        valid = series.dropna()
        if not valid.empty:
            stats.update({"min": _clean_value(valid.min()), "max": _clean_value(valid.max())})
    return stats, warnings


def profile_dataset(df: pd.DataFrame) -> tuple[dict, list[str]]:
    """Return dataset dimensions, quality counts, and per-column summaries."""
    summaries = []
    for col in df.columns:
        stats, _ = column_statistics(df, str(col))
        stats["name"] = stats.pop("column")
        stats["non_null"] = int(df[col].notna().sum())
        stats.pop("q1", None)
        stats.pop("q3", None)
        summaries.append(stats)
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_summary": summaries,
    }, []


def _apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    if not isinstance(filters, list):
        raise ValueError("filters must be a list.")
    ops = {"eq": lambda s, v: s == v, "ne": lambda s, v: s != v, "lt": lambda s, v: s < v,
           "lte": lambda s, v: s <= v, "gt": lambda s, v: s > v, "gte": lambda s, v: s >= v}
    mask = pd.Series(True, index=df.index)
    for item in filters:
        if not isinstance(item, dict):
            raise ValueError("Each filter must be an object.")
        col_name, op_name, value = item.get("column"), item.get("operator"), item.get("value")
        if op_name not in ops:
            raise ValueError(f"Unsupported filter operator: {op_name!r}.")
        series = _require_column(df, col_name)
        if value is None:
            if op_name not in {"eq", "ne"}:
                raise ValueError("Null filters only support 'eq' and 'ne'.")
            mask &= series.isna() if op_name == "eq" else series.notna()
            continue
        kind = _column_kind(series)
        if kind == "boolean" and (not isinstance(value, bool) or op_name not in {"eq", "ne"}):
            raise ValueError(f"Boolean column {col_name!r} requires boolean value with eq/ne.")
        elif kind == "numeric" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError(f"Numeric column {col_name!r} requires a finite number.")
        elif kind == "datetime":
            if not isinstance(value, str):
                raise ValueError(f"Datetime column {col_name!r} requires an ISO date string.")
            value = pd.to_datetime(value, format="ISO8601")
        elif kind == "categorical" and not isinstance(value, str):
            raise ValueError(f"Categorical column {col_name!r} requires a text filter value.")
        mask &= ops[op_name](series, value).fillna(False)
    return df[mask]


def query_table(
    df: pd.DataFrame, columns: list[str] | None = None, filters: list[dict] | None = None,
    group_by: str | None = None, column: str | None = None, aggregation: str | None = None,
    sort_by: str | None = None, descending: bool = False, limit: int = MAX_TABLE_ROWS,
) -> tuple[dict, list[str]]:
    """Filter, group, aggregate, sort, and project table rows safely."""
    if type(descending) is not bool:
        raise ValueError("descending must be a boolean.")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer between 1 and 100.")
    if aggregation is not None and aggregation not in {"count", "sum", "mean", "min", "max", "median"}:
        raise ValueError(f"Unsupported aggregation: {aggregation!r}.")

    filtered = _apply_filters(df, filters or [])
    warnings, data = [], {"rows_matched": int(len(filtered))}
    if aggregation is None:
        if column is not None or group_by is not None:
            raise ValueError("column and group_by require an aggregation.")
        result_df = filtered
        if sort_by is not None:
            _require_column(result_df, sort_by)
            result_df = result_df.sort_values(sort_by, ascending=not descending, kind="stable")
        if columns is not None:
            if not isinstance(columns, list) or not columns:
                raise ValueError("columns must be a non-empty list.")
            for name in columns:
                _require_column(result_df, name)
            result_df = result_df[columns]
        row_cap = min(limit, MAX_TABLE_ROWS)
    else:
        if columns is not None:
            raise ValueError("columns projection cannot be combined with aggregation.")
        if aggregation != "count" and column is None:
            raise ValueError(f"Aggregation {aggregation!r} requires a target column.")
        if column is not None:
            target = _require_column(filtered, column)
            if aggregation != "count":
                _require_numeric(filtered, column)
                filtered = filtered.assign(**{column: target.where(np.isfinite(pd.to_numeric(target, errors="coerce")))})
        data.update({"aggregation": aggregation, "column": column, "group_by": group_by})
        if group_by is None:
            val = (int(filtered[column].notna().sum()) if column else int(len(filtered))) if aggregation == "count" \
                else _clean_value(getattr(filtered[column].dropna(), aggregation)())
            result_df = pd.DataFrame([{"value": val}])
        else:
            _require_column(filtered, group_by)
            grouped = filtered.groupby(group_by, dropna=False, sort=False)
            series = (grouped[column].count() if column else grouped.size()) if aggregation == "count" \
                else getattr(grouped[column], aggregation)()
            result_df = series.reset_index(name="value").rename(columns={group_by: "group"})
            if sort_by is not None:
                sort_col = "group" if sort_by in {"group", group_by} else "value" if sort_by == "value" else None
                if sort_col is None:
                    raise ValueError("Grouped results can only sort by 'group' or 'value'.")
                result_df = result_df.sort_values(sort_col, ascending=not descending, kind="stable")
        row_cap = limit

    total_rows = int(len(result_df))
    out_cols, out_rows = _frame_to_rows(result_df.head(row_cap))
    truncated = len(out_rows) < total_rows
    if truncated:
        warnings.append(f"Showing {len(out_rows)} of {total_rows} rows.")
    data.update({"columns": out_cols, "rows": out_rows, "total_rows": total_rows, "truncated": truncated})
    return data, warnings


def compute_correlation(df: pd.DataFrame, x: str, y: str, method: str = "pearson") -> tuple[dict, list[str]]:
    """Compute Pearson or Spearman correlation on finite value pairs."""
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'.")
    sx, sy = pd.to_numeric(_require_numeric(df, x), errors="coerce"), pd.to_numeric(_require_numeric(df, y), errors="coerce")
    valid = np.isfinite(sx) & np.isfinite(sy)
    count, excluded = int(valid.sum()), int(len(df) - int(valid.sum()))
    warnings = [f"Excluded {excluded} row(s) with missing or non-finite values."] if excluded else []
    coeff = None
    if count < 2:
        warnings.append("Correlation requires at least two finite pairs.")
    elif sx[valid].nunique() < 2 or sy[valid].nunique() < 2:
        warnings.append("Correlation is undefined when either column is constant.")
    else:
        xv, yv = (sx[valid].rank(), sy[valid].rank()) if method == "spearman" else (sx[valid], sy[valid])
        coeff = _clean_value(xv.corr(yv, method="pearson"))
    return {"x": x, "y": y, "method": method, "count": count, "excluded_count": excluded, "coefficient": coeff}, warnings


def detect_outliers(df: pd.DataFrame, column: str) -> tuple[dict, list[str]]:
    """Count numeric outliers strictly outside the 1.5 * IQR fences."""
    _require_numeric(df, column)
    valid = _finite_numeric(df[column])
    excluded = int(len(df) - len(valid))
    warnings = [f"Excluded {excluded} missing or non-finite value(s)."] if excluded else []
    if valid.empty:
        warnings.append("Outlier detection requires at least one finite value.")
        return {"column": column, "method": "iqr", "count": 0, "valid_count": 0, "excluded_count": excluded,
                "q1": None, "q3": None, "iqr": None, "lower_fence": None, "upper_fence": None}, warnings
    q1, q3 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "column": column, "method": "iqr", "count": int(((valid < lower) | (valid > upper)).sum()),
        "valid_count": int(len(valid)), "excluded_count": excluded, "q1": _clean_value(q1), "q3": _clean_value(q3),
        "iqr": _clean_value(iqr), "lower_fence": _clean_value(lower), "upper_fence": _clean_value(upper),
    }, warnings


def create_chart(df: pd.DataFrame, kind: str, x: str, y: str | None = None) -> tuple[dict, list[str]]:
    """Prepare bounded chart data for bar, line, scatter, or histogram charts."""
    if kind not in {"bar", "line", "scatter", "histogram"}:
        raise ValueError(f"Unsupported chart kind: {kind!r}.")
    sx, warnings = _require_column(df, x), []
    if kind == "histogram":
        if y is not None:
            raise ValueError("A histogram accepts only an x column.")
        _require_numeric(df, x)
        valid = _finite_numeric(sx)
        if len(valid) < len(df):
            warnings.append(f"Omitted {len(df) - len(valid)} missing or non-finite row(s).")
        if valid.empty:
            return {"kind": kind, "x": x, "y": None, "valid_rows": 0, "bins": []}, warnings
        low, high = float(valid.min()), float(valid.max())
        if low == high:
            bins = [{"lower": low, "upper": high, "count": int(len(valid))}]
        else:
            counts, edges = np.histogram(valid.to_numpy(), bins=min(20, max(2, math.ceil(math.sqrt(len(valid))))))
            bins = [{"lower": float(edges[i]), "upper": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]
        return {"kind": kind, "x": x, "y": None, "valid_rows": int(len(valid)), "bins": bins}, warnings

    if kind == "bar":
        if y is not None:
            _require_numeric(df, y)
            pair = df[[x, y]].assign(**{y: pd.to_numeric(df[y], errors="coerce")})
            pair = pair[pair[x].notna() & np.isfinite(pair[y])]
            grouped = pair.groupby(x, sort=False)[y].agg(["count", "mean"]).sort_values("count", ascending=False, kind="stable").head(MAX_CHART_GROUPS)
            points = [{"x": _clean_value(idx), "y": _clean_value(r["mean"]), "count": int(r["count"])} for idx, r in grouped.iterrows()]
            used = len(pair)
        else:
            valid = sx.dropna()
            points = [{"x": _clean_value(idx), "y": int(v), "count": int(v)} for idx, v in valid.value_counts(sort=True).head(MAX_CHART_GROUPS).items()]
            used = len(valid)
        if used < len(df):
            warnings.append(f"Omitted {len(df) - used} missing or non-finite row(s).")
        return {"kind": kind, "x": x, "y": y, "valid_rows": int(used), "points": points}, warnings

    if y is None:
        raise ValueError(f"A {kind} chart requires both x and y columns.")
    _require_numeric(df, y)
    if not (_is_numeric(sx) or pd.api.types.is_datetime64_any_dtype(sx)):
        raise ValueError(f"Column {x!r} must be numeric or datetime for a {kind} chart.")
    pair = df[[x, y]].assign(**{y: pd.to_numeric(df[y], errors="coerce")})
    x_ok = np.isfinite(pd.to_numeric(pair[x], errors="coerce")) if _is_numeric(sx) else pair[x].notna()
    pair = pair[x_ok & np.isfinite(pair[y])]
    if len(pair) < len(df):
        warnings.append(f"Omitted {len(df) - len(pair)} missing or non-finite row(s).")
    if kind == "line":
        pair = pair.sort_values(x, kind="stable")
    valid_rows = int(len(pair))
    if valid_rows > MAX_CHART_POINTS:
        pair = pair.iloc[np.linspace(0, valid_rows - 1, MAX_CHART_POINTS, dtype=int)]
        warnings.append(f"Sampled {MAX_CHART_POINTS} of {valid_rows} points.")
    return {"kind": kind, "x": x, "y": y, "valid_rows": valid_rows,
            "points": [{"x": _clean_value(xv), "y": _clean_value(yv)} for xv, yv in zip(pair[x], pair[y])]}, warnings


def build_figure(chart_data: dict) -> go.Figure:
    """Render precomputed chart data with Plotly."""
    kind, x_name, y_name = chart_data["kind"], chart_data["x"], chart_data.get("y")
    fig = go.Figure()
    if kind == "histogram":
        bins = chart_data["bins"]
        fig.add_bar(x=[(b["lower"] + b["upper"]) / 2 for b in bins], y=[b["count"] for b in bins],
                    width=[max(b["upper"] - b["lower"], 1e-9) for b in bins])
        fig.update_layout(xaxis_title=x_name, yaxis_title="Count", bargap=0.05)
    elif kind == "bar":
        pts = chart_data["points"]
        fig.add_bar(x=[p["x"] for p in pts], y=[p["y"] for p in pts])
        fig.update_xaxes(type="category")
        fig.update_layout(xaxis_title=x_name, yaxis_title=f"Mean of {y_name}" if y_name else "Count")
    elif kind in {"line", "scatter"}:
        pts = chart_data["points"]
        fig.add_scatter(x=[p["x"] for p in pts], y=[p["y"] for p in pts], mode="lines+markers" if kind == "line" else "markers")
        fig.update_layout(xaxis_title=x_name, yaxis_title=y_name)
    else:
        raise ValueError(f"Unsupported chart kind: {kind!r}.")
    return fig


TOOL_FUNCTIONS = {
    "profile_dataset": profile_dataset, "column_statistics": column_statistics,
    "query_table": query_table, "correlation": compute_correlation,
    "detect_outliers": detect_outliers, "create_chart": create_chart,
}


def _schema(name: str, desc: str, props: dict, required: list[str] | None = None) -> dict:
    params = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        params["required"] = required
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


TOOL_SCHEMAS = [
    _schema("profile_dataset", "Get row/column counts, missing cells, duplicate rows, and column summaries.", {}),
    _schema("column_statistics", "Compute count, missing, mean, median, std, min, max, and quartiles for one column.",
            {"column": {"type": "string"}}, ["column"]),
    _schema("query_table", "Filter, group, aggregate (count/sum/mean/min/max/median), sort, or preview rows.", {
        "columns": {"type": "array", "items": {"type": "string"}},
        "filters": {"type": "array", "items": {
            "type": "object",
            "properties": {"column": {"type": "string"},
                           "operator": {"type": "string", "enum": ["eq", "ne", "lt", "lte", "gt", "gte"]},
                           "value": {"type": ["string", "number", "boolean", "null"]}},
            "required": ["column", "operator", "value"], "additionalProperties": False,
        }},
        "group_by": {"type": "string"}, "column": {"type": "string"},
        "aggregation": {"type": "string", "enum": ["count", "sum", "mean", "min", "max", "median"]},
        "sort_by": {"type": "string"}, "descending": {"type": "boolean"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    }),
    _schema("correlation", "Compute Pearson or Spearman correlation between two numeric columns.",
            {"x": {"type": "string"}, "y": {"type": "string"}, "method": {"type": "string", "enum": ["pearson", "spearman"]}},
            ["x", "y"]),
    _schema("detect_outliers", "Count numeric outliers using the 1.5 * IQR rule.", {"column": {"type": "string"}}, ["column"]),
    _schema("create_chart", "Build a bar, line, scatter, or histogram chart from exact column names.",
            {"kind": {"type": "string", "enum": ["bar", "line", "scatter", "histogram"]},
             "x": {"type": "string"}, "y": {"type": "string"}}, ["kind", "x"]),
]

_ALLOWED_ARGS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in TOOL_SCHEMAS}


def execute_tool(df: pd.DataFrame, name: str, arguments: dict) -> dict:
    """Validate tool name and arguments, run the Pandas function, and return JSON-safe output."""
    if name not in TOOL_FUNCTIONS:
        raise ValueError(f"Unknown analytical tool: {name!r}.")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    extra = set(arguments) - _ALLOWED_ARGS[name]
    if extra:
        raise ValueError(f"Unexpected argument(s) for {name}: {', '.join(sorted(extra))}.")
    clean_args = {k: v for k, v in arguments.items() if v is not None}
    try:
        data, warnings = TOOL_FUNCTIONS[name](df, **clean_args)
    except TypeError as exc:
        raise ValueError(f"Invalid arguments for {name}: {exc}") from exc
    result = {"operation": name, "data": data, "warnings": warnings}
    json.dumps(result, allow_nan=False)
    return result
