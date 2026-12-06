import pandas as pd
import pytest

import evaluate


def test_all_three_public_csv_datasets_load_cleanly():
    bike = evaluate.load_eval_dataset("bike")
    student = evaluate.load_eval_dataset("student")
    titanic = evaluate.load_eval_dataset("titanic")

    assert bike.shape == (731, 16)
    assert student.shape == (395, 33)
    assert titanic.shape == (891, 15)


def test_compute_reference_matches_known_values():
    bike = evaluate.load_eval_dataset("bike")
    titanic = evaluate.load_eval_dataset("titanic")

    mean_case = next(c for c in evaluate.CASES if c["id"] == "bike-mean-cnt")
    assert evaluate.compute_reference(mean_case, bike)["expected_numeric"] == pytest.approx(4504.3488, abs=0.001)

    missing_case = next(c for c in evaluate.CASES if c["id"] == "titanic-age-missing")
    assert evaluate.compute_reference(missing_case, titanic)["expected_numeric"] == 177.0

    surv_case = next(c for c in evaluate.CASES if c["id"] == "titanic-first-class-survivors")
    assert evaluate.compute_reference(surv_case, titanic)["expected_numeric"] == 136.0


def test_score_result_handles_numeric_chart_and_unsupported_cases():
    mean_case = next(c for c in evaluate.CASES if c["id"] == "bike-mean-cnt")
    ref = {"expected_numeric": 4504.35}
    good = evaluate.score_result(mean_case, ref, {
        "status": "answered",
        "answer": "The mean is 4504.35.",
        "latency_ms": 100,
        "trace": [{"tool": "column_statistics", "arguments": {"column": "cnt"},
                   "result": {"operation": "column_statistics", "data": {"mean": 4504.35}, "warnings": []}, "error": None}],
    })
    assert good["task_completed"] is True
    assert good["numerical_correct"] is True

    wrong_num = evaluate.score_result(mean_case, ref, {
        "status": "answered",
        "answer": "The mean is 999.",
        "latency_ms": 100,
        "trace": [{"tool": "column_statistics", "arguments": {"column": "cnt"},
                   "result": {"operation": "column_statistics", "data": {"mean": 4504.35}, "warnings": []}, "error": None}],
    })
    assert wrong_num["numerical_correct"] is True
    assert wrong_num["final_answer_correct"] is False
    assert wrong_num["task_completed"] is False

    chart_case = next(c for c in evaluate.CASES if c["id"] == "student-g3-hist")
    chart_score = evaluate.score_result(chart_case, {"expected_numeric": None}, {
        "status": "answered",
        "answer": "Created the histogram.",
        "latency_ms": 80,
        "trace": [{"tool": "create_chart", "arguments": {"kind": "histogram", "x": "G3"},
                   "result": {"operation": "create_chart", "data": {"valid_rows": 395}, "warnings": []}, "error": None}],
    })
    assert chart_score["task_completed"] is True
    assert chart_score["manual_review_recommended"] is True

    unsup_case = next(c for c in evaluate.CASES if c["id"] == "titanic-unsupported-nationality")
    unsup_score = evaluate.score_result(unsup_case, {"expected_numeric": None}, {
        "status": "unsupported", "answer": "No nationality column.", "latency_ms": 50, "trace": [],
    })
    assert unsup_score["task_completed"] is True
    assert unsup_score["tool_selection_correct"] is None
