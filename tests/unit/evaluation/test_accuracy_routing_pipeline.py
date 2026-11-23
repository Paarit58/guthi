"""End to end on recorded answers: traces for a model pool and a baseline, the routing
profile, teams, combiner traces keyed by models, and the report section (D69 to D71)."""

from pathlib import Path

from guthi.adapters.embedder.hashing_embedder import HashingEmbedder
from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.config.evaluation_settings import EvaluationSettings
from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.combining.answer_extractor import AnswerKind
from guthi.domain.models.expert_type import ExpertRole
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule
from guthi.evaluation.benchmark_loader import BenchmarkQuestion
from guthi.evaluation.routing_profile_builder import create_routing_profile, form_teams
from guthi.evaluation.trace_collector import TraceCollector
from guthi.evaluation.trace_report import build_trace_report
from guthi.evaluation.trace_store import TraceStore
from guthi.ports.model_server import GenerateResult

from tests.factories import make_expert_type
from tests.fakes import FakeClock


def question(index: int, split: str) -> BenchmarkQuestion:
    is_math = index % 2 == 0
    return BenchmarkQuestion(
        question_id=QuestionId(f"q{index}"),
        benchmark="gsm8k" if is_math else "mmlu",
        question_set="gsm8k" if is_math else "general",
        expert_type_id=ExpertTypeId("math" if is_math else "general"),
        split=split,  # type: ignore[arg-type]
        text=f"{'add numbers sum plus' if is_math else 'capital history river'} question {index}",
        answer_kind=AnswerKind.NUMBER,
        correct_answer="7",
    )


class TopicModels(ReplayModelServer):
    """math:0 is right on math, general:0 on general; the baseline is always right."""

    def __init__(self) -> None:
        super().__init__({}, FakeClock())

    async def generate(
        self, ollama_model: str, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> GenerateResult:  # type: ignore[override]
        is_math = "sum" in user_prompt
        right = (
            ollama_model == "big:14b"
            or (ollama_model == "math:0" and is_math)
            or (ollama_model == "general:0" and not is_math)
            or ollama_model.startswith("combiner")
        )
        return GenerateResult(
            text=f"Answer: {7 if right else 8}", prompt_tokens=5, output_tokens=5, compute_s=0.1
        )


async def test_builds_profile_routes_teams_and_reports(tmp_path: Path) -> None:
    catalogue = ExpertCatalogue(
        [
            make_expert_type("general", [1.4]),
            make_expert_type("math", [1.0]),
            make_expert_type("combiner", [2.5], role=ExpertRole.COMBINER),
        ]
    )
    store = TraceStore(tmp_path)
    questions = [question(i, "calibration" if i < 20 else "test") for i in range(30)]
    store.save_questions(questions)
    settings = EvaluationSettings(
        routing_cluster_count=2,
        routing_smoothing_questions=0,
        team_size=2,
        routing_unfamiliar_below_similarity=-1.0,
    )
    collector = TraceCollector(catalogue, TopicModels(), store, safety_cap_tokens=64)

    await collector.collect_expert_traces(questions, ["general:0", "math:0"])
    await collector.collect_expert_traces([q for q in questions if q.split == "test"], ["big:14b"])
    profile = await create_routing_profile(
        store, HashingEmbedder(), "hashing", ["general:0", "math:0"], settings
    )
    teams = form_teams(profile, store.load_question_clusters(), team_size=2)
    combined = await collector.collect_combiner_traces_for_teams(questions, teams)

    assert sorted(profile.models) == ["general:0", "math:0"]
    assert (
        teams["q0"][0] == "math:0" and teams["q1"][0] == "general:0"
    )  # best model per cluster first
    assert combined == 30  # the two models always disagree, so every team is combined
    record = store.load_combiner_records("combiner:0")[0]
    assert record.combined_ollama_models == teams[record.question_id]
    assert len(store.load_expert_records("big:14b")) == 10  # baseline: test questions only

    selector = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)
    report = build_trace_report(store, catalogue, selector, team_size=2)
    assert "## E1 with accuracy routing (2 clusters, team of 2)" in report
    assert "| big:14b (alone) |" in report
    assert "| **Guthi team (routed + combiner)** | 100.0% | 100.0% | 100.0% |" in report
    assert "Combiner results assumed (not recorded): 0 of 10" in report
