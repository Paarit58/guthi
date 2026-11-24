"""Collect traces once, one request at a time, resumable after a crash or Ctrl+C.

1. Expert traces: every expert model variant on every question (expert prompt, temperature
   0, the safety cap).
2. Matching check: every question's similarity to every expert vector.
3. Combiner traces: for each question, the types the selection rule picks; for every set of
   2 or 3 of them whose recorded answers disagree, every combiner variant on those answers.
"""

from collections.abc import Mapping, Sequence
from itertools import combinations

import structlog

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.catalogue.expert_prompt import build_expert_system_prompt
from guthi.domain.combining.answer_extractor import AnswerExtractor
from guthi.domain.combining.combiner_prompt import build_combiner_prompt
from guthi.domain.errors import ModelServerError
from guthi.domain.models.expert_type import ExpertType
from guthi.domain.models.identifiers import ExpertTypeId
from guthi.domain.models.trace_record import TraceRecord
from guthi.domain.routing.expert_matcher import ExpertMatcher
from guthi.domain.routing.expert_selector import ExpertSelector
from guthi.evaluation.answer_scorer import AnswerScorer
from guthi.evaluation.benchmark_loader import BenchmarkQuestion
from guthi.evaluation.trace_store import TraceStore
from guthi.ports.embedder import Embedder
from guthi.ports.model_server import ModelServer

COMBINER_TYPE_ID = ExpertTypeId("combiner")
MAX_TEAM_SIZE = 3

logger = structlog.get_logger()


class TraceCollector:
    """Fills a TraceStore; every step skips what is already recorded."""

    def __init__(
        self,
        catalogue: ExpertCatalogue,
        model_server: ModelServer,
        store: TraceStore,
        safety_cap_tokens: int,
        scorer: AnswerScorer | None = None,
    ) -> None:
        self._catalogue = catalogue
        self._model_server = model_server
        self._store = store
        self._safety_cap_tokens = safety_cap_tokens
        self._scorer = scorer or AnswerScorer()
        self._extractor = AnswerExtractor()

    async def collect_expert_traces(
        self, questions: Sequence[BenchmarkQuestion], models: Sequence[str] | None = None
    ) -> int:
        """Record each model on every question; return how many answers were new.

        models: the models to trace (default: every expert variant in the catalogue). A model
        not in the catalogue (a single-model baseline such as qwen3:14b) answers with the
        general expert's prompt (decisions D71).
        """
        new_count = 0
        for expert_type, model in self._list_models_to_trace(models):
            done = {r.question_id for r in self._store.load_expert_records(model)}
            todo = [q for q in questions if q.question_id not in done]
            if not todo:
                continue
            await self._model_server.ensure_loaded(model)
            for index, question in enumerate(todo, start=1):
                record = await self._record_expert(expert_type, model, question)
                if record is not None:
                    self._store.append_expert_record(record)
                    new_count += 1
                if index % 25 == 0:
                    logger.info(
                        "evaluation.traces.progress",
                        ollama_model=model,
                        done=index,
                        total=len(todo),
                    )
            await self._model_server.unload(model)
        return new_count

    async def collect_matching_scores(
        self,
        questions: Sequence[BenchmarkQuestion],
        embedder: Embedder,
        expert_vectors: dict[ExpertTypeId, list[float]],
    ) -> list[dict[str, object]]:
        """Score every question against every expert vector and save the scores."""
        matcher = ExpertMatcher(self._catalogue)
        vectors = await embedder.embed([q.text for q in questions])
        rows: list[dict[str, object]] = []
        for question, vector in zip(questions, vectors, strict=True):
            for expert_type_id, score in matcher.score_expert_types(vector, expert_vectors).items():
                rows.append(
                    {
                        "question_id": question.question_id,
                        "split": question.split,
                        "question_set": question.question_set,
                        "target_expert_type_id": question.expert_type_id,
                        "expert_type_id": expert_type_id,
                        "score": score,
                    }
                )
        self._store.save_matching_scores(rows)
        return rows

    async def collect_combiner_traces(
        self, questions: Sequence[BenchmarkQuestion], selector: ExpertSelector
    ) -> int:
        """Run every combiner variant on every disagreeing set of the selected types."""
        scores = _group_scores(self._store.load_matching_scores())
        default_answers = self._load_default_answers()
        new_count = 0
        for combiner in self._catalogue.list_combiners():
            for variant in combiner.variants:
                model = variant.ollama_model
                done = {
                    (r.question_id, frozenset(r.combined_expert_type_ids))
                    for r in self._store.load_combiner_records(model)
                }
                is_loaded = False
                for question in questions:
                    selected = selector.select_expert_types(scores.get(question.question_id, {}))
                    answers = {
                        t: default_answers[t][question.question_id]
                        for t in selected
                        if question.question_id in default_answers.get(t, {})
                    }
                    for team in self._list_disagreeing_teams(question, answers):
                        if (question.question_id, frozenset(team)) in done:
                            continue
                        if not is_loaded:
                            await self._model_server.ensure_loaded(model)
                            is_loaded = True
                        record = await self._record_combiner(model, question, team, answers)
                        if record is not None:
                            self._store.append_combiner_record(record)
                            new_count += 1
                if is_loaded:
                    await self._model_server.unload(model)
        return new_count

    async def collect_combiner_traces_for_teams(
        self,
        questions: Sequence[BenchmarkQuestion],
        teams: dict[str, list[str]],
    ) -> int:
        """Accuracy routing (D69): run every combiner variant on each question's team of
        models (best first) when their recorded answers disagree. Keyed by the models."""
        new_count = 0
        records = {
            m: {r.question_id: r for r in self._store.load_expert_records(m)}
            for m in {m for team in teams.values() for m in team}
        }
        type_of = {
            v.ollama_model: t.expert_type_id
            for t in self._catalogue.list_experts()
            for v in t.variants
        }
        for combiner in self._catalogue.list_combiners():
            for variant in combiner.variants:
                model = variant.ollama_model
                done = {
                    (r.question_id, tuple(r.combined_ollama_models))
                    for r in self._store.load_combiner_records(model)
                }
                is_loaded = False
                for question in questions:
                    team = teams.get(question.question_id, [])
                    answers = [
                        records[m][question.question_id]
                        for m in team
                        if question.question_id in records.get(m, {})
                    ]
                    if len(answers) < 2 or (question.question_id, tuple(team)) in done:
                        continue
                    values = [
                        self._extractor.extract_value(a.text, question.answer_kind) for a in answers
                    ]
                    if None not in values and len(set(values)) == 1:
                        continue  # they agree: no combiner needed
                    if not is_loaded:
                        await self._model_server.ensure_loaded(model)
                        is_loaded = True
                    prompt = build_combiner_prompt(
                        question.text,
                        [
                            (type_of.get(a.ollama_model, ExpertTypeId("general")), a.text)
                            for a in answers
                        ],
                    )
                    try:
                        result = await self._model_server.generate(
                            model, prompt.system_prompt, prompt.user_prompt, self._safety_cap_tokens
                        )
                    except ModelServerError as error:
                        logger.warning(
                            "evaluation.traces.failed", ollama_model=model, error=str(error)
                        )
                        if error.status_code is None:
                            continue  # not reached: try again on the next run
                        failed = _record_failed_answer(question, COMBINER_TYPE_ID, model, error)
                        self._store.append_combiner_record(
                            failed.model_copy(
                                update={"combined_ollama_models": [a.ollama_model for a in answers]}
                            )
                        )
                        new_count += 1
                        continue
                    self._store.append_combiner_record(
                        TraceRecord(
                            question_id=question.question_id,
                            benchmark=question.benchmark,
                            expert_type_id=COMBINER_TYPE_ID,
                            ollama_model=model,
                            text=result.text,
                            is_correct=self._scorer.is_correct(
                                result.text, question.answer_kind, question.correct_answer
                            ),
                            prompt_tokens=result.prompt_tokens,
                            output_tokens=result.output_tokens,
                            compute_s=result.compute_s,
                            combined_expert_type_ids=[
                                type_of.get(a.ollama_model, ExpertTypeId("general"))
                                for a in answers
                            ],
                            combined_ollama_models=[a.ollama_model for a in answers],
                        )
                    )
                    new_count += 1
                if is_loaded:
                    await self._model_server.unload(model)
        return new_count

    def _list_models_to_trace(self, models: Sequence[str] | None) -> list[tuple[ExpertType, str]]:
        """(expert type for the prompt, model): catalogue variants, or the given models."""
        by_model = {v.ollama_model: t for t in self._catalogue.list_experts() for v in t.variants}
        if not models:
            return [(t, v.ollama_model) for t in self._catalogue.list_experts() for v in t.variants]
        general = self._catalogue.get_expert_type(ExpertTypeId("general"))
        return [(by_model.get(m, general), m) for m in models]

    def _list_disagreeing_teams(
        self, question: BenchmarkQuestion, answers: dict[ExpertTypeId, TraceRecord]
    ) -> list[list[ExpertTypeId]]:
        """Every set of 2 or 3 answered types whose final values are not all equal."""
        teams: list[list[ExpertTypeId]] = []
        ordered = list(answers)
        for size in range(2, min(MAX_TEAM_SIZE, len(ordered)) + 1):
            for team in combinations(ordered, size):
                values = [
                    self._extractor.extract_value(answers[t].text, question.answer_kind)
                    for t in team
                ]
                if any(value is None for value in values) or len(set(values)) > 1:
                    teams.append(list(team))
        return teams

    def _load_default_answers(self) -> dict[ExpertTypeId, dict[str, TraceRecord]]:
        """Each type's answers from its default (smallest) variant (decisions D45)."""
        return {
            t.expert_type_id: {
                r.question_id: r
                for r in self._store.load_expert_records(t.variants[0].ollama_model)
            }
            for t in self._catalogue.list_experts()
        }

    async def _record_expert(
        self, expert_type: ExpertType, model: str, question: BenchmarkQuestion
    ) -> TraceRecord | None:
        try:
            result = await self._model_server.generate(
                model,
                build_expert_system_prompt(expert_type),
                question.text,
                self._safety_cap_tokens,
            )
        except ModelServerError as error:
            logger.warning("evaluation.traces.failed", ollama_model=model, error=str(error))
            if error.status_code is None:
                return None  # not reached: try again on the next run
            return _record_failed_answer(question, expert_type.expert_type_id, model, error)
        return TraceRecord(
            question_id=question.question_id,
            benchmark=question.benchmark,
            expert_type_id=expert_type.expert_type_id,
            ollama_model=model,
            text=result.text,
            is_correct=self._scorer.is_correct(
                result.text, question.answer_kind, question.correct_answer
            ),
            prompt_tokens=result.prompt_tokens,
            output_tokens=result.output_tokens,
            compute_s=result.compute_s,
        )

    async def _record_combiner(
        self,
        model: str,
        question: BenchmarkQuestion,
        team: list[ExpertTypeId],
        answers: dict[ExpertTypeId, TraceRecord],
    ) -> TraceRecord | None:
        prompt = build_combiner_prompt(question.text, [(t, answers[t].text) for t in team])
        try:
            result = await self._model_server.generate(
                model, prompt.system_prompt, prompt.user_prompt, self._safety_cap_tokens
            )
        except ModelServerError as error:
            logger.warning("evaluation.traces.failed", ollama_model=model, error=str(error))
            return None
        return TraceRecord(
            question_id=question.question_id,
            benchmark=question.benchmark,
            expert_type_id=COMBINER_TYPE_ID,
            ollama_model=model,
            text=result.text,
            is_correct=self._scorer.is_correct(
                result.text, question.answer_kind, question.correct_answer
            ),
            prompt_tokens=result.prompt_tokens,
            output_tokens=result.output_tokens,
            compute_s=result.compute_s,
            combined_expert_type_ids=team,
        )


def _group_scores(rows: list[dict[str, object]]) -> dict[str, dict[ExpertTypeId, float]]:
    """question_id -> expert type -> score."""
    grouped: dict[str, dict[ExpertTypeId, float]] = {}
    for row in rows:
        grouped.setdefault(str(row["question_id"]), {})[
            ExpertTypeId(str(row["expert_type_id"]))
        ] = float(str(row["score"]))
    return grouped


def select_baseline_questions(
    questions: Sequence[BenchmarkQuestion], per_set: int | None
) -> list[BenchmarkQuestion]:
    """The test questions a single-model baseline answers: all, or the first per_set of
    each area in the saved (seeded) order, so every run uses the same subset (D71)."""
    test = [q for q in questions if q.split == "test"]
    if per_set is None:
        return test
    taken: dict[str, int] = {}
    chosen = []
    for question in test:
        if taken.get(question.question_set, 0) < per_set:
            taken[question.question_set] = taken.get(question.question_set, 0) + 1
            chosen.append(question)
    return chosen


def count_missing_answers(
    store: TraceStore, plan: Mapping[str, Sequence[BenchmarkQuestion]]
) -> dict[str, int]:
    """For each model, how many of its planned questions have no recorded answer yet."""
    missing = {}
    for model, planned in plan.items():
        answered = {r.question_id for r in store.load_expert_records(model)}
        count = sum(1 for q in planned if q.question_id not in answered)
        if count:
            missing[model] = count
    return missing


def _record_failed_answer(
    question: BenchmarkQuestion, expert_type_id: ExpertTypeId, model: str, error: ModelServerError
) -> TraceRecord:
    """The model replied with an error (e.g. a repetition loop): it gave no answer, which
    counts as wrong. Recorded so a resumed run does not retry a deterministic failure (D72)."""
    return TraceRecord(
        question_id=question.question_id,
        benchmark=question.benchmark,
        expert_type_id=expert_type_id,
        ollama_model=model,
        text=f"[no answer: {error}]",
        is_correct=False,
        prompt_tokens=0,
        output_tokens=0,
        compute_s=0.0,
    )
