"""POST /v1/ask, mounted on every client (every node)."""

from fastapi import APIRouter

from guthi.api.schemas.ask_schemas import AskRequest
from guthi.domain.models.answer import FinalAnswer
from guthi.services.client.question_service import QuestionService


def create_client_router(question_service: QuestionService) -> APIRouter:
    """The entry point for users, the CLI and the evaluator."""
    router = APIRouter(prefix="/v1")

    @router.post("/ask")
    async def ask(request: AskRequest) -> FinalAnswer:
        return await question_service.ask(request.text, request.deadline_s)

    return router
