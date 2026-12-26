# /api/v1/chat (questions, streamed as Server-Sent Events), /search (evidence only),
# /conversations (history) and feedback.

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from api.v1.deps import CurrentUser, current_user, get_platform, rate_limit
from api.v1.schemas import AskIn, ConversationDetail, ConversationOut, FeedbackIn, MessageOut, SearchIn
from src.core.errors import AppError
from src.db.repositories import ConversationRepository, FeedbackRepository
from src.db.session import session_scope
from src.services import qa

router = APIRouter(tags=["chat"])


def sse(name: str, data: dict) -> str:
    # One Server-Sent Event: "event: <name>\ndata: <json>\n\n"
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _input(body: AskIn) -> qa.AskInput:
    return qa.AskInput(body.question, body.conversation_id, body.document_ids, body.k, body.use_cache)


@router.post("/chat/stream", dependencies=[rate_limit("ask")])
async def chat_stream(
    body: AskIn, request: Request, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)
):
    events = qa.answer_events(platform, user.id, _input(body), request.is_disconnected)

    # Ownership / readiness problems are raised before the stream starts, as normal errors
    first = await events.__anext__()

    async def body_stream():
        yield sse(first["event"], first["data"])
        try:
            async for e in events:
                yield sse(e["event"], e["data"])
        except AppError as e:
            yield sse("error", {"code": e.code, "message": e.message, **e.details})
        except Exception as e:  # never end a stream without telling the client
            yield sse("error", {"code": "internal_error", "message": type(e).__name__})
        yield sse("done", {})

    return StreamingResponse(
        body_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.post("/chat/ask", dependencies=[rate_limit("ask")])
async def chat_ask(body: AskIn, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    return await qa.answer(platform, user.id, _input(body))


@router.post("/search", dependencies=[rate_limit("search")])
async def search(body: SearchIn, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    return await platform.slots.run_cpu(qa.search, platform, user.id, body.question, body.document_ids, body.k)


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        return [ConversationOut.model_validate(c) for c in ConversationRepository(s).list_owned(user.id)]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: uuid.UUID, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        convs = ConversationRepository(s)
        conv = convs.get_owned(conversation_id, user.id)
        return ConversationDetail(
            **ConversationOut.model_validate(conv).model_dump(),
            messages=[MessageOut.model_validate(m) for m in convs.messages(conv)],
        )


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: uuid.UUID, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        convs = ConversationRepository(s)
        convs.delete(convs.get_owned(conversation_id, user.id))


@router.post("/messages/{message_id}/feedback", status_code=204)
def feedback(message_id: uuid.UUID, body: FeedbackIn, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        message = ConversationRepository(s).get_message_owned(message_id, user.id)
        FeedbackRepository(s).upsert(message, user.id, body.rating, body.comment)
