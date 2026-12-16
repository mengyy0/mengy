from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from .models import ChatThread
from uuid import UUID

class ChatThreadRepository:

    def __init__(self, session:AsyncSession):
        self.session = session

    async def add(self, chat_thread: ChatThread):
        self.session.add(chat_thread)

    async def list_by_user(self, user_id: int) -> list[ChatThread]:
        result = await self.session.scalars(
            select(ChatThread)
            .where(ChatThread.user_id == user_id)
            .order_by(
                ChatThread.created_at.desc(),
            )
        )
        return list(result.all())

    async def get_chat_by_id(self, chat_id: str,
                             user_id: int) -> ChatThread | None:
        return await self.session.scalar(
            select(ChatThread).where(ChatThread.id == chat_id, ChatThread.user_id == user_id)
        )

    async def delete(self, thread: ChatThread) -> None:
        await self.session.delete(thread)