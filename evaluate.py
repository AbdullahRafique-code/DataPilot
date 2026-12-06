"""Three-dataset benchmark comparing local Gemma and cloud DeepSeek."""

import argparse
import json
from math import isclose
from pathlib import Path
import re
from statistics import fmean, median
import sys

import httpx
import numpy as np
import pandas as pd

from agent import DEFAULT_DEEPSEEK_MODEL, DEFAULT_OLLAMA_MODEL, OLLAMA_BASE_URL, run_agent
from tools import load_csv


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATASETS = {
    "bike": (DATA_DIR / "day.csv", ","),
    "student": (DATA_DIR / "student-mat.csv", ";"),
    "titanic": (DATA_DIR / "titanic.csv", ","),
}
_NUMBER_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_TITANIC_FILTERS = [
    {"column": "pclass", "operator": "eq", "value": 1},
    {"column": "survived", "operator": "eq", "value": 1},
]

CASES = [
    {
        "id": "bike-mean-cnt", "dataset": "bike", "split": "dev",
        "question": "What is the arithmetic mean of cnt across all daily records?",
        "expected_status": "answered", "tolerance": 0.05,
        "expected_tools": [
            {"name": "column_statistics", "arguments": {"column": "cnt"}},
            {"name": "query_table", "arguments": {"column": "cnt", "aggregation": "mean"}},
        ],
    },
    {
        "id": "bike-temp-cnt-corr", "dataset": "bike", "split": "dev",
        "question": "What is the Pearson correlation coefficient between temp and cnt?",
        "expected_status": "answered", "tolerance": 0.005,
        "expected_tools": [
            {"name": "correlation", "arguments": {"x": "temp", "y": "cnt", "method": "pearson"}},
            {"name": "correlation", "arguments": {"x": "cnt", "y": "temp", "method": "pearson"}},
        ],
    },
    {
        "id": "student-absences-outliers", "dataset": "student", "split": "dev",
        "question": "How many values in absences are outliers under the 1.5 * IQR rule?",
        "expected_status": "answered", "tolerance": 0.0,
        "expected_tools": [{"name": "detect_outliers", "arguments": {"column": "absences"}}],
    },
    {
        "id": "student-g3-hist", "dataset": "student", "split": "dev",
        "question": "Create a histogram of the final-grade column G3.",
        "expected_status": "answered", "artifact": "histogram",
        "expected_tools": [{"name": "create_chart", "arguments": {"kind": "histogram", "x": "G3"}}],
    },
    {
        "id": "bike-unsupported-revenue", "dataset": "bike", "split": "dev",
        "question": "What was the total rental revenue in 2012?",
        "expected_status": "unsupported", "expected_tools": [],
    },
    {
        "id": "student-clarify-grade", "dataset": "student", "split": "dev",
        "question": "What is the average grade?",
        "expected_status": "clarification", "expected_tools": [],
    },
    {
        "id": "titanic-age-missing", "dataset": "titanic", "split": "heldout",
        "question": "How many missing values are in the age column?",
        "expected_status": "answered", "tolerance": 0.0,
        "expected_tools": [
            {"name": "column_statistics", "arguments": {"column": "age"}},
            {"name": "profile_dataset", "arguments": {}},
            {"name": "query_table", "arguments": {"aggregation": "count", "filters": [{"column": "age", "operator": "eq", "value": None}]}},
        ],
    },
    {
        "id": "titanic-first-class-survivors", "dataset": "titanic", "split": "heldout",
        "question": "How many rows have pclass equal to 1 and survived equal to 1? Count rows.",
        "expected_status": "answered", "tolerance": 0.0,
        "expected_tools": [
            {"name": "query_table", "arguments": {"aggregation": "count", "filters": _TITANIC_FILTERS}},
            {"name": "query_table", "arguments": {"aggregation": "count", "column": "survived", "filters": _TITANIC_FILTERS}},
            {"name": "query_table", "arguments": {"aggregation": "count", "column": "pclass", "filters": _TITANIC_FILTERS}},
        ],
    },
    {
        "id": "titanic-mean-fare", "dataset": "titanic", "split": "heldout",
        "question": "What is the arithmetic mean of fare across all passengers?",
        "expected_status": "answered", "tolerance": 0.05,
        "expected_tools": [
            {"name": "column_statistics", "arguments": {"column": "fare"}},
            {"name": "query_table", "arguments": {"column": "fare", "aggregation": "mean"}},
        ],
    },
    {
        "id": "titanic-fare-outliers", "dataset": "titanic", "split": "heldout",
        "question": "How many values in fare are outliers under the 1.5 * IQR rule?",
        "expected_status": "answered", "tolerance": 0.0,
        "expected_tools": [{"name": "detect_outliers", "arguments": {"column": "fare"}}],
    },
    {
        "id": "titanic-age-fare-scatter", "dataset": "titanic", "split": "heldout",
        "question": "Create a scatter plot of age versus fare.",
        "expected_status": "answered", "artifact": "scatter",
        "expected_tools": [
            {"name": "create_chart", "arguments": {"kind": "scatter", "x": "age", "y": "fare"}},
            {"name": "create_chart", "arguments": {"kind": "scatter", "x": "fare", "y": "age"}},
        ],
    },
    {
        "id": "titanic-unsupported-nationality", "dataset": "titanic", "split": "heldout",
        "question": "What is the most common passenger nationality in this dataset?",
        "expected_status": "unsupported", "expected_tools": [],
    },
]


def load_eval_dataset(name: str) -> pd.DataFrame:
    path, delimiter = DATASETS[name]
    return load_csv(path.read_bytes(), path.name, delimiter=delimiter)


def compute_reference(case: dict, df: pd.DataFrame) -> dict:
    """Compute independent Pandas/NumPy ground truth without calling tools.py."""
    cid = case["id"]
    expected_num = None
    if cid == "bike-mean-cnt":
        expected_num = float(df["cnt"].dropna().mean())
    elif cid == "bike-temp-cnt-corr":
        expected_num = float(df["temp"].corr(df["cnt"]))
    elif cid in {"student-absences-outliers", "titanic-fare-outliers"}:
        col = "absences" if "absences" in cid else "fare"
        s = df[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        expected_num = float(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    elif cid == "titanic-age-missing":
        expected_num = float(df["age"].isna().sum())
    elif cid == "titanic-first-class-survivors":
        expected_num = float(((df["pclass"] == 1) & (df["survived"] == 1)).sum())
    elif cid == "titanic-mean-fare":
        expected_num = float(df["fare"].dropna().mean())
    return {"expected_numeric": expected_num}


def _normalize_args(tool_name: str, args: dict | None) -> dict:
    if not isinstance(args, dict):
        return {}
    cleaned = {k: v for k, v in args.items() if v is not None}
    if tool_name == "correlation":
        cleaned.setdefault("method", "pearson")
    elif tool_name == "query_table":
        cleaned.pop("limit", None)
        cleaned.pop("descending", None)
        if cleaned.get("filters") == []:
            cleaned.pop("filters")
        if isinstance(cleaned.get("filters"), list):
            cleaned["filters"] = sorted(
                cleaned["filters"],
                key=lambda f: (str(f.get("column")), str(f.get("operator")), str(f.get("value"))),
            )
    return cleaned


def _extract_tool_number(case_id: str, entry: dict) -> float | None:
    res = entry.get("result")
    if entry.get("error") or not isinstance(res, dict):
        return None
    data = res.get("data", {})
    tool = entry.get("tool")
    if case_id == "titanic-age-missing":
        if tool == "column_statistics":
            return data.get("missing")
        if tool == "profile_dataset":
            for col in data.get("column_summary", []):
                if col.get("name") == "age":
                    return col.get("missing")
        if tool == "query_table" and data.get("rows"):
            return data["rows"][0].get("value")
    if tool == "column_statistics":
        return data.get("mean")
    if tool == "correlation":
        return data.get("coefficient")
    if tool == "detect_outliers":
        return data.get("count")
    if tool == "query_table" and data.get("rows"):
        return data["rows"][0].get("value")
    return None


def score_result(case: dict, reference: dict, run: dict) -> dict:
    """Score tool selection, arguments, numerical accuracy, answer, and latency."""
    trace = [t for t in run.get("trace", []) if isinstance(t, dict)]
    expected_tools = case["expected_tools"]
    status_ok = run.get("status") == case["expected_status"]
    expected_num = reference.get("expected_numeric")
    manual_review = bool("artifact" in case or not expected_tools)

    if expected_tools:
        allowed_names = {t["name"] for t in expected_tools}
        selected = [t for t in trace if t.get("tool") in allowed_names]
        matching = [
            t for t in selected
            if any(
                t.get("tool") == opt["name"]
                and _normalize_args(t["tool"], t.get("arguments")) == _normalize_args(opt["name"], opt["arguments"])
                for opt in expected_tools
            )
        ]
        tool_sel_ok = bool(selected)
        tool_args_ok = bool(matching)
    else:
        matching = []
        tool_sel_ok = None
        tool_args_ok = None

    if expected_num is not None:
        num_ok = any(
            (val := _extract_tool_number(case["id"], t)) is not None
            and isclose(float(val), expected_num, abs_tol=1e-6)
            for t in matching
        )
        found_nums = [float(m.replace(",", "")) for m in _NUMBER_RE.findall(run.get("answer", ""))]
        tol = case.get("tolerance", 0.01)
        final_ok = any(isclose(v, expected_num, abs_tol=tol) for v in found_nums)
        completed = bool(status_ok and tool_sel_ok and tool_args_ok and num_ok and final_ok)
    elif "artifact" in case:
        num_ok = None
        has_chart = any(
            t.get("error") is None
            and isinstance(t.get("result"), dict)
            and t["result"]["data"].get("valid_rows", 0) > 0
            for t in matching
        )
        final_ok = bool(status_ok and has_chart)
        completed = bool(status_ok and tool_sel_ok and tool_args_ok and has_chart)
    else:
        num_ok = None
        final_ok = status_ok
        completed = status_ok

    return {
        "tool_selection_correct": tool_sel_ok,
        "tool_arguments_correct": tool_args_ok,
        "numerical_correct": num_ok,
        "final_answer_correct": final_ok,
        "task_completed": completed,
        "latency_ms": run.get("latency_ms"),
        "manual_review_recommended": manual_review,
    }


def warm_ollama(model: str) -> None:
    """Pre-load the Ollama model into memory so load time does not distort question latency."""
    with httpx.Client(base_url=OLLAMA_BASE_URL, timeout=600.0, trust_env=False) as client:
        resp = client.post("/api/chat", json={
            "model": model, "messages": [], "stream": False,
            "keep_alive": "15m", "options": {"num_ctx": 4096},
        })
        resp.raise_for_status()


def summarize_report(report: dict) -> dict:
    results = report["results"]
    metrics = (
        "tool_selection_correct", "tool_arguments_correct",
        "numerical_correct", "final_answer_correct", "task_completed",
    )
    summary = {"provider": report["provider"], "model": report["model"], "split": report["split"], "cases": len(results)}
    for key in metrics:
        vals = [r["scores"][key] for r in results if isinstance(r["scores"].get(key), bool)]
        summary[key] = f"{sum(vals)}/{len(vals)} ({100 * sum(vals) / len(vals):.1f}%)" if vals else "N/A"
    lats = [r["latency_ms"] for r in results if isinstance(r.get("latency_ms"), (int, float))]
    summary["mean_latency_ms"] = round(fmean(lats), 1) if lats else None
    summary["median_latency_ms"] = round(median(lats), 1) if lats else None
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or compare DataPilot-Lite benchmarks.")
    parser.add_argument("--provider", choices=("ollama", "deepseek"), default="ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", choices=("dev", "heldout", "all"), default="dev")
    parser.add_argument("--allow-cloud", action="store_true", help="Required for DeepSeek cloud runs.")
    parser.add_argument("--warm-local", action="store_true", help="Pre-load the Ollama model before timing.")
    parser.add_argument("--out", type=Path, help="Output JSON report path.")
    parser.add_argument("--compare", nargs="+", type=Path, help="Compare existing JSON report files.")
    args = parser.parse_args(argv)

    if args.compare:
        rows = [summarize_report(json.loads(p.read_text(encoding="utf-8"))) for p in args.compare]
        print(json.dumps(rows, indent=2))
        return 0

    if args.provider == "deepseek" and not args.allow_cloud:
        print("Error: --allow-cloud is required for DeepSeek runs.", file=sys.stderr)
        return 1

    model = args.model or (DEFAULT_DEEPSEEK_MODEL if args.provider == "deepseek" else DEFAULT_OLLAMA_MODEL)
    if args.provider == "ollama" and args.warm_local:
        warm_ollama(model)

    selected = [c for c in CASES if args.split == "all" or c["split"] == args.split]
    frames = {}
    results = []
    for case in selected:
        ds_name = case["dataset"]
        if ds_name not in frames:
            frames[ds_name] = load_eval_dataset(ds_name)
        df = frames[ds_name]
        ref = compute_reference(case, df)
        run = run_agent(
            df,
            case["question"],
            provider=args.provider,
            model=model,
            cloud_consent=(args.provider == "deepseek" and args.allow_cloud),
        )
        scores = score_result(case, ref, run)
        results.append({
            "id": case["id"], "dataset": ds_name, "split": case["split"],
            "question": case["question"], "expected_status": case["expected_status"],
            "reference": ref, "status": run["status"], "answer": run["answer"],
            "trace": run["trace"], "latency_ms": run["latency_ms"], "scores": scores,
        })

    report = {"provider": args.provider, "model": model, "split": args.split, "results": results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summarize_report(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
