"""Replay recorded answers: expert results by (model, question), combiner results by
(model, question, set of answered types)."""

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.domain.models.trace_record import TraceRecord
from guthi.evaluation.trace_store import TraceStore


class TraceReplayer:
    """Loads every trace once; lookups are dictionary reads."""

    def __init__(self, store: TraceStore, catalogue: ExpertCatalogue) -> None:
        self._expert: dict[tuple[str, QuestionId], TraceRecord] = {}
        for expert_type in catalogue.list_experts():
            for variant in expert_type.variants:
                for record in store.load_expert_records(variant.ollama_model):
                    self._expert[(variant.ollama_model, record.question_id)] = record
        self._combiner: dict[tuple[str, QuestionId, frozenset[ExpertTypeId]], TraceRecord] = {}
        self._combiner_by_models: dict[tuple[str, QuestionId, tuple[str, ...]], TraceRecord] = {}
        for combiner in catalogue.list_combiners():
            for variant in combiner.variants:
                for record in store.load_combiner_records(variant.ollama_model):
                    key = (
                        variant.ollama_model,
                        record.question_id,
                        frozenset(record.combined_expert_type_ids),
                    )
                    self._combiner[key] = record
                    if record.combined_ollama_models:
                        models_key = (
                            variant.ollama_model,
                            record.question_id,
                            tuple(record.combined_ollama_models),
                        )
                        self._combiner_by_models[models_key] = record

    def find_expert_answer(self, ollama_model: str, question_id: QuestionId) -> TraceRecord | None:
        """The recorded answer of one expert model, or None if it was never recorded."""
        return self._expert.get((ollama_model, question_id))

    def find_combiner_answer_for_models(
        self, ollama_model: str, question_id: QuestionId, expert_models: tuple[str, ...]
    ) -> TraceRecord | None:
        """Accuracy routing (D69): the combiner result for exactly these models, in order."""
        return self._combiner_by_models.get((ollama_model, question_id, expert_models))

    def find_combiner_answer(
        self,
        ollama_model: str,
        question_id: QuestionId,
        expert_type_ids: frozenset[ExpertTypeId],
    ) -> TraceRecord | None:
        """The recorded combiner result for exactly this set of answered types, or None."""
        return self._combiner.get((ollama_model, question_id, expert_type_ids))
