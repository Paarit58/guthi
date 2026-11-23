"""The trace report (data/reports/traces.md): model accuracy, the selection rule check,
and experiment E1 (one small model vs routed expert vs team with the real combiner)."""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.combining.answer_extractor import AnswerExtractor
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.domain.models.routing_profile import RoutingProfile
from guthi.domain.models.trace_record import TraceRecord
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule
from guthi.evaluation.benchmark_loader import BenchmarkQuestion
from guthi.evaluation.routing_profile_builder import form_teams
from guthi.evaluation.trace_store import TraceStore

RATIO_CANDIDATES = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
GAP_CANDIDATES = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1]
MAX_MEAN_TYPES_KEPT = 2.0  # more than two types per question on average costs too much compute


@dataclass(frozen=True)
class RuleCheck:
    """How one selection rule behaves on the calibration questions."""

    rule: SelectionRule
    value: float
    target_kept_share: float  # share of questions whose target type is selected
    mean_types_kept: float
    three_kept_share: float


@dataclass
class TeamResult:
    """E1 numbers for one question set on the test sample."""

    question_count: int = 0
    single_general_correct: int = 0
    routed_expert_correct: int = 0
    team_correct: int = 0
    team_correct_without_assumed: int = 0
    assumed_count: int = 0
    oracle_correct: int = 0
    best_general_model: str = ""
    method_counts: dict[str, int] = field(default_factory=dict)


def check_selection_rules(
    questions: Sequence[BenchmarkQuestion], scores: dict[str, dict[ExpertTypeId, float]]
) -> list[RuleCheck]:
    """Try every candidate ratio and gap on the calibration questions."""
    calibration = [q for q in questions if q.split == "calibration" and q.question_id in scores]
    checks: list[RuleCheck] = []
    for rule, values in (
        (SelectionRule.RATIO, RATIO_CANDIDATES),
        (SelectionRule.GAP, GAP_CANDIDATES),
    ):
        for value in values:
            selector = ExpertSelector(rule, selection_ratio=value, selection_gap=value)
            kept = [selector.select_expert_types(scores[q.question_id]) for q in calibration]
            if not kept:
                continue
            checks.append(
                RuleCheck(
                    rule=rule,
                    value=value,
                    target_kept_share=sum(
                        q.expert_type_id in k for q, k in zip(calibration, kept, strict=True)
                    )
                    / len(kept),
                    mean_types_kept=statistics.fmean(len(k) for k in kept),
                    three_kept_share=sum(len(k) >= 3 for k in kept) / len(kept),
                )
            )
    return checks


def recommend_selection_rule(checks: Sequence[RuleCheck]) -> RuleCheck | None:
    """Keep the target type most often while keeping at most 2 types on average
    (ties: fewer types, then the ratio rule) (decisions D47)."""
    affordable = [c for c in checks if c.mean_types_kept <= MAX_MEAN_TYPES_KEPT] or list(checks)
    if not affordable:
        return None
    return max(
        affordable,
        key=lambda c: (
            round(c.target_kept_share, 6),
            -c.mean_types_kept,
            c.rule is SelectionRule.RATIO,
        ),
    )


def evaluate_teams(
    questions: Sequence[BenchmarkQuestion],
    scores: dict[str, dict[ExpertTypeId, float]],
    catalogue: ExpertCatalogue,
    expert_records: dict[str, dict[QuestionId, TraceRecord]],
    combiner_records: dict[tuple[QuestionId, frozenset[ExpertTypeId]], TraceRecord],
    selector: ExpertSelector,
) -> dict[str, TeamResult]:
    """E1 per question set on the test sample, with the default (smallest) variants."""
    extractor = AnswerExtractor()
    general = catalogue.get_expert_type(ExpertTypeId("general"))
    default_model = {t.expert_type_id: t.variants[0].ollama_model for t in catalogue.list_experts()}
    results: dict[str, TeamResult] = {}
    test = [q for q in questions if q.split == "test" and q.question_id in scores]
    for question_set in sorted({q.question_set for q in test}):
        set_questions = [q for q in test if q.question_set == question_set]
        result = TeamResult(question_count=len(set_questions))
        best_general = max(
            (v.ollama_model for v in general.variants),
            key=lambda model: sum(
                r.is_correct
                for q in set_questions
                if (r := expert_records.get(model, {}).get(q.question_id)) is not None
            ),
        )
        result.best_general_model = best_general
        for question in set_questions:
            question_id = question.question_id
            question_scores = scores[question_id]
            general_record = expert_records.get(best_general, {}).get(question_id)
            result.single_general_correct += bool(general_record and general_record.is_correct)
            top_type = max(question_scores, key=lambda t: question_scores[t])
            routed = expert_records.get(default_model.get(top_type, ""), {}).get(question_id)
            result.routed_expert_correct += bool(routed and routed.is_correct)

            selected = selector.select_expert_types(question_scores)
            answers = [
                record
                for t in selected
                if (record := expert_records.get(default_model.get(t, ""), {}).get(question_id))
            ]
            result.oracle_correct += any(a.is_correct for a in answers)
            method, is_correct, is_assumed = _score_team(
                question, answers, combiner_records, extractor
            )
            result.method_counts[method] = result.method_counts.get(method, 0) + 1
            result.team_correct += is_correct
            if is_assumed:
                result.assumed_count += 1
            else:
                result.team_correct_without_assumed += is_correct
        results[question_set] = result
    return results


def _score_team(
    question: BenchmarkQuestion,
    answers: list[TraceRecord],
    combiner_records: dict[tuple[QuestionId, frozenset[ExpertTypeId]], TraceRecord],
    extractor: AnswerExtractor,
) -> tuple[str, bool, bool]:
    """(method, is_correct, is_assumed) for one question, like the client's combining rules."""
    if not answers:
        return "timeout", False, False
    if len(answers) == 1:
        return "direct", answers[0].is_correct, False
    values = [extractor.extract_value(a.text, question.answer_kind) for a in answers]
    if None not in values and len(set(values)) == 1:
        return "agreed", answers[0].is_correct, False
    team = frozenset(a.expert_type_id for a in answers)
    combined = combiner_records.get((question.question_id, team))
    if combined is not None:
        return "combined", combined.is_correct, False
    return "combined (assumed)", any(a.is_correct for a in answers), True


def build_trace_report(
    store: TraceStore, catalogue: ExpertCatalogue, selector: ExpertSelector, team_size: int = 2
) -> str:
    """Read every trace file and return the report as Markdown."""
    questions = store.load_questions()
    scores: dict[str, dict[ExpertTypeId, float]] = {}
    for row in store.load_matching_scores():
        scores.setdefault(str(row["question_id"]), {})[ExpertTypeId(str(row["expert_type_id"]))] = (
            float(row["score"])
        )
    catalogue_models = [v.ollama_model for t in catalogue.list_experts() for v in t.variants]
    traced = store.list_expert_models()
    models = [m for m in catalogue_models if m in traced] or catalogue_models
    models += [m for m in traced if m not in models]  # single-model baselines (D71)
    expert_records = {m: {r.question_id: r for r in store.load_expert_records(m)} for m in models}
    combiner_model = catalogue.list_combiners()[0].variants[0].ollama_model
    combiner_records = {
        (r.question_id, frozenset(r.combined_expert_type_ids)): r
        for r in store.load_combiner_records(combiner_model)
    }
    lines = ["# Trace report", ""]
    lines += _render_accuracy(questions, models, expert_records)
    checks = check_selection_rules(questions, scores)
    lines += _render_rules(checks, recommend_selection_rule(checks))
    teams = evaluate_teams(questions, scores, catalogue, expert_records, combiner_records, selector)
    lines += _render_teams(teams, combiner_model)
    profile = store.load_routing_profile()
    if profile is not None:
        lines += _render_accuracy_routing(
            questions,
            store.load_question_clusters(),
            profile,
            team_size,
            models,
            expert_records,
            store.load_combiner_records(combiner_model),
            combiner_model,
        )
    return "\n".join(lines) + "\n"


def _render_accuracy_routing(
    questions: Sequence[BenchmarkQuestion],
    clusters: dict[str, int | None],
    profile: RoutingProfile,
    team_size: int,
    models: list[str],
    expert_records: dict[str, dict[QuestionId, TraceRecord]],
    combiner_records: list[TraceRecord],
    combiner_model: str,
) -> list[str]:
    """E1 with Avengers-style routing (D69): every single model vs the routed team."""
    extractor = AnswerExtractor()
    teams = form_teams(profile, clusters, team_size)
    combined = {(r.question_id, tuple(r.combined_ollama_models)): r for r in combiner_records}
    test = [q for q in questions if q.split == "test"]
    sets = sorted({q.question_set for q in test})
    lines = [
        f"## E1 with accuracy routing ({len(profile.clusters)} clusters, team of {team_size})",
        "",
        f"Teams are the {team_size} most accurate models for each question's cluster (measured on "
        f"the calibration questions); disagreeing teams use the real combiner ({combiner_model}).",
        "",
        "| | " + " | ".join(sets) + " | all |",
        "| --- |" + " --- |" * (len(sets) + 1),
    ]
    for model in models:
        cells = []
        for question_set in [*sets, None]:
            chosen = [q for q in test if question_set is None or q.question_set == question_set]
            recorded = [
                expert_records[model][q.question_id]
                for q in chosen
                if q.question_id in expert_records.get(model, {})
            ]
            cells.append(_percent(sum(r.is_correct for r in recorded), len(recorded)))
        lines.append(f"| {model} (alone) | " + " | ".join(cells) + " |")
    team_cells, bound_cells, assumed_total = [], [], 0
    for question_set in [*sets, None]:
        chosen = [q for q in test if question_set is None or q.question_set == question_set]
        correct = upper = 0
        for question in chosen:
            team = teams.get(question.question_id, [])
            answers = [
                expert_records[m][question.question_id]
                for m in team
                if question.question_id in expert_records.get(m, {})
            ]
            upper += any(a.is_correct for a in answers)
            values = [extractor.extract_value(a.text, question.answer_kind) for a in answers]
            if len(answers) == 1 or (answers and None not in values and len(set(values)) == 1):
                correct += answers[0].is_correct
                continue
            record = combined.get((question.question_id, tuple(a.ollama_model for a in answers)))
            if record is not None:
                correct += record.is_correct
            elif answers:
                correct += any(a.is_correct for a in answers)
                assumed_total += question_set is None
        team_cells.append(_percent(correct, len(chosen)))
        bound_cells.append(_percent(upper, len(chosen)))
    lines.append("| **Guthi team (routed + combiner)** | " + " | ".join(team_cells) + " |")
    lines.append("| At least one team member right | " + " | ".join(bound_cells) + " |")
    lines += [
        "",
        f"Combiner results assumed (not recorded): {assumed_total} of {len(test)} test questions.",
        "",
    ]
    return lines


def _render_accuracy(
    questions: Sequence[BenchmarkQuestion],
    models: list[str],
    expert_records: dict[str, dict[QuestionId, TraceRecord]],
) -> list[str]:
    sets = sorted({(q.question_set, q.split) for q in questions})
    lines = [
        "## Accuracy per model",
        "",
        "| Model | " + " | ".join(f"{s} ({p})" for s, p in sets) + " |",
    ]
    lines.append("| --- |" + " --- |" * len(sets))
    for model in models:
        cells = []
        for question_set, split in sets:
            ids = [
                q.question_id
                for q in questions
                if q.question_set == question_set and q.split == split
            ]
            recorded = [expert_records[model][i] for i in ids if i in expert_records[model]]
            cells.append(_percent(sum(r.is_correct for r in recorded), len(recorded)))
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def _render_rules(checks: Sequence[RuleCheck], recommended: RuleCheck | None) -> list[str]:
    lines = [
        "## Selection rule (calibration questions)",
        "",
        "| Rule | Value | Target type kept | Mean types kept | 3 types kept |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in checks:
        lines.append(
            f"| {c.rule} | {c.value} | {c.target_kept_share:.1%} | {c.mean_types_kept:.2f} | "
            f"{c.three_kept_share:.1%} |"
        )
    if recommended is not None:
        lines += [
            "",
            f"**Recommended default:** `selection_rule: {recommended.rule}` with value "
            f"{recommended.value} (keeps the target type for {recommended.target_kept_share:.1%} "
            f"of questions, {recommended.mean_types_kept:.2f} types on average).",
        ]
    return [*lines, ""]


def _render_teams(teams: dict[str, TeamResult], combiner_model: str) -> list[str]:
    lines = [
        "## E1: one small model vs routed expert vs team (test sample)",
        "",
        f"Team answers use the real combiner ({combiner_model}) where recorded; questions without "
        "a recorded combiner result are counted as correct if any expert was right and are "
        "listed as assumed.",
        "",
        "| Set | Questions | Best general model | Routed expert | Team (real combiner) | "
        "Team, recorded only | Assumed | At least one expert right | Gap to upper bound |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for question_set, r in teams.items():
        recorded_count = r.question_count - r.assumed_count
        lines.append(
            f"| {question_set} | {r.question_count} | "
            f"{_percent(r.single_general_correct, r.question_count)} ({r.best_general_model}) | "
            f"{_percent(r.routed_expert_correct, r.question_count)} | "
            f"{_percent(r.team_correct, r.question_count)} | "
            f"{_percent(r.team_correct_without_assumed, recorded_count)} | "
            f"{r.assumed_count} | {_percent(r.oracle_correct, r.question_count)} | "
            f"{(r.oracle_correct - r.team_correct) / max(r.question_count, 1):.1%} |"
        )
    return [*lines, ""]


def _percent(count: int, total: int) -> str:
    return f"{count / total:.1%}" if total else "-"
