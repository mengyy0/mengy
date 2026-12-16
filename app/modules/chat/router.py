from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends,Request
from fastapi.sse import ServerSentEvent, EventSourceResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_session
from app.modules.chat.schemas import ChatRequest
from app.modules.chat.service import ChatService

router = APIRouter(prefix="/api/v1/chat",tags=["对话接口"])


async def get_chat_service(request: Request,session: AsyncSession = Depends(get_session)) ->ChatService:
    return ChatService(agent=request.app.state.agent,session=session)

async def get_current_user_id() -> int:
    return 1

@router.post("",response_class=EventSourceResponse)
async def chat(data: ChatRequest,
               current_user_id: int = Depends(get_current_user_id),
               service: ChatService = Depends(get_chat_service)) -> AsyncIterator[ServerSentEvent]:
    stream = service.chat_stream(user_id=current_user_id, request=data)
    async for event in stream:
        yield event