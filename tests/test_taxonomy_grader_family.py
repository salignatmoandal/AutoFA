# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate unreliable-grading family: an extension of taxonomy v1 passed with ``--taxonomy``."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from autofa.taxonomy import report
from autofa.taxonomy.classifier import TaxonomyClassifier
from autofa.taxonomy.models import ProviderResponse
from autofa.taxonomy.schema import TAXONOMY_V1_PATH, Taxonomy, load_taxonomy

from support.taxonomy import _diagnosis_answer

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "taxonomies"
GRADER_TAXONOMY_PATH = EXAMPLES / "taxonomy_v1_grader_reliability.json"
CASES_PATH = EXAMPLES / "grader_reliability_cases.json"

GROUP_ID = "grader_unreliable_evaluation"
NEW_CODES = {"GRD-NDT", "GRD-EXE", "GRD-CHK"}
# Existing modes that an unreliable-grader label must not absorb.
COUNTERPARTS = {"GRD-REF", "GRD-EQV", "GRD-SG", "OWN-IGM", "OWN-IF", "OWN-SAT"}
CODE_RE = re.compile(r"\b[A-Z0-9]{2,4}-[A-Z]{2,3}\b")


@pytest.fixture(scope="module")
def grader() -> Taxonomy:
    return load_taxonomy(GRADER_TAXONOMY_PATH)


@pytest.fixture(scope="module")
def v1() -> Taxonomy:
    return load_taxonomy(TAXONOMY_V1_PATH)


def _by_code(taxonomy: Taxonomy) -> dict[str, Any]:
    return {leaf.code: leaf for leaf in taxonomy.leaves()}


def _cases() -> list[dict[str, Any]]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]


def test_extension_keeps_v1_and_reports_its_results_apart(grader, v1) -> None:
    # Reports group results by content hash; the id tells readers it is not the built-in file.
    assert grader.content_sha256 != v1.content_sha256
    assert grader.taxonomy_id != v1.taxonomy_id
    assert grader.source["url"] == v1.source["url"]
    assert grader.attribution_rule == v1.attribution_rule
    assert grader.components == v1.components
    assert len(v1.leaves()) == 53 and not NEW_CODES & set(_by_code(v1))

    v1_leaves, grader_leaves = _by_code(v1), _by_code(grader)
    assert set(grader_leaves) == set(v1_leaves) | NEW_CODES
    for code, leaf in v1_leaves.items():
        assert grader_leaves[code] == leaf, code
        assert grader.path_ids(leaf.id) == v1.path_ids(leaf.id), code

    groups = report._group_by_compatibility([
        {"taxonomy_sha256": v1.content_sha256, "protocol_version": "p"},
        {"taxonomy_sha256": grader.content_sha256, "protocol_version": "p"},
    ])
    assert len(groups) == 2


def test_unreliable_grading_is_a_grader_fault_group_on_the_grader_edge(grader) -> None:
    assert grader.path_ids(GROUP_ID) == (
        "interaction_failure", "user_interactions", "grader_model_edge", GROUP_ID,
    )
    # The new group sits beside, not inside, the existing incorrect-grading group.
    assert grader.path_ids("grader_incorrect_evaluation")[-2] == "grader_model_edge"
    assert {child.code for child in grader.node(GROUP_ID).children} == NEW_CODES
    for code in NEW_CODES:
        leaf = _by_code(grader)[code]
        assert leaf.fault_side == "grader", code
        assert grader.path_ids(leaf.id)[-2] == GROUP_ID, code
        assert leaf.description.startswith(
            "Interaction: model — grader. Fault side: grader."
        ), code
        assert leaf.label.startswith("Model — grader · fault: grader · "), code


def test_each_grader_mode_states_how_to_separate_it_from_neighbouring_modes(grader) -> None:
    known_codes = set(_by_code(grader))
    for code in NEW_CODES:
        leaf = _by_code(grader)[code]
        assert leaf.include and leaf.exclude, code
        referenced = {match for item in leaf.exclude for match in CODE_RE.findall(item)}
        # Every routing rule points the judge to a real alternative, including an existing
        # grader-, owner- or model-side mode.
        assert referenced and referenced <= known_codes, (code, referenced - known_codes)
        assert referenced & COUNTERPARTS, code
        criterion = leaf.criterion()
        assert "Includes: " in criterion and "Excludes: " in criterion


def test_calibration_cases_cover_each_mode_with_positives_and_near_misses(grader) -> None:
    codes = set(_by_code(grader))
    cases = _cases()
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))

    for case in cases:
        assert case["expected_code"] in codes, case["id"]
        assert case["kind"] in {"positive", "near_miss"}, case["id"]
        assert case["observed_event"].strip() and case["trace_excerpt"], case["id"]
        if case["kind"] == "near_miss":
            assert case["confusable_with"] in NEW_CODES, case["id"]
            assert case["expected_code"] not in NEW_CODES, case["id"]
    for code in NEW_CODES:
        positives = [case for case in cases
                     if case["kind"] == "positive" and case["expected_code"] == code]
        near_misses = [case for case in cases
                       if case["kind"] == "near_miss" and case["confusable_with"] == code]
        # The proposal form asks for two independent excerpts and one case that must not match.
        assert len(positives) >= 2, code
        assert len(near_misses) >= 1, code


def test_each_documented_near_miss_is_routed_by_the_mode_it_resembles(grader) -> None:
    leaves = _by_code(grader)
    for case in _cases():
        if case["kind"] != "near_miss":
            continue
        routes = {
            match for item in leaves[case["confusable_with"]].exclude
            for match in CODE_RE.findall(item)
        }
        # The judge reads only the definitions, so the rule that separates the pair must be there.
        assert case["expected_code"] in routes, case["id"]


class _ExpectedCodeJudge:
    """Answers each case's expected code; the test checks how the classifier attributes it."""

    def __init__(self, expected: dict[str, str]) -> None:
        self.expected = expected
        self.questions: list[dict[str, Any]] = []

    def evaluate(self, state: Any, questions: dict[str, dict[str, Any]]) -> ProviderResponse:
        self.questions.append(questions)
        code = self.expected[state["incident"]["id"]]
        answers: dict[str, dict[str, Any]] = {
            "leaf": {"type": "choice", "choice": code, "alternatives": [], "rationale": "fixture"},
        }
        if "diagnosis" in questions:
            answers["diagnosis"] = _diagnosis_answer()
        return ProviderResponse("fixture-judge", answers, {})


@pytest.mark.parametrize("case", _cases(), ids=lambda case: case["id"])
def test_classifier_offers_grader_modes_and_attributes_them(grader, case) -> None:
    judge = _ExpectedCodeJudge({case["id"]: case["expected_code"]})
    incident = {"id": case["id"], "observed_event": case["observed_event"]}

    result = TaxonomyClassifier(grader, judge, second_pass="off").classify(incident)

    criteria = judge.questions[0]["leaf"]["criteria"]
    assert NEW_CODES | COUNTERPARTS <= set(criteria)
    leaf = _by_code(grader)[case["expected_code"]]
    assert result.selected_code == case["expected_code"]
    assert result.selected_path_ids == grader.path_ids(leaf.id)
    assert result.owner == leaf.fault_side
    assert result.decision == "accept"
