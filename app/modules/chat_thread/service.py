from uuid import UUID
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession
from app.modules.auth.exceptions import ChatThreadNotFoundError
from uuid import UUID
from langchain_core.messages import AIMessage, HumanMessage
from .repository import ChatThreadRepository
from .models import ChatThread
from ..chat.schemas import ChatHistoryResponse, ChatMessageResponse


class ChatThreadService:

    def __init__(self, session: AsyncSession,agent: CompiledStateGraph,):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.agent = agent

    async def add(self, user_id: int , title: str):
        # 用上下文管理，开启事务，运行完成，自动commit，出现异常，自动rollback
        async with self.session.begin():
            # 创建对象，对象 映射 到数据库 一条数据
            chat_thread = ChatThread(user_id = user_id, title = title)
            # 新增对象，就是插入一条数据
            await self.repository.add(chat_thread)

            return chat_thread

    async def list_by_user(self, user_id: int) -> list[ChatThread]:
        return await self.repository.list_by_user(user_id)

    async def update_title(self, user_id: int, title: str, chat_id: str):
        # 获取记录
        chat_thread = await self.repository.get_chat_by_id(chat_id, user_id)
        if chat_thread is None:
            raise ChatThreadNotFoundError
        chat_thread.title = title
        await self.session.commit()
        # 这一步自动执行：
        #   a. flush() - 生成并执行 UPDATE SQL
        #   b. commit() - 提交事务到数据库
        #   c. expire() - 使对象过期
        await self.session.refresh(chat_thread)
        ## 重新 SELECT 获取最新数据（包含数据库默认值、触发器更新等）
        return chat_thread

    async def delete(
            self,
            thread_id: UUID,
            user_id: int,
    ) -> None:
        async with self.session.begin():
            # 1.校验会话归属
            thread = await self.repository.get_chat_by_id(thread_id, user_id)
            if thread is None:
                raise ChatThreadNotFoundError

            # 2.删除Checkpointer中的会话状态
            await self.agent.checkpointer.adelete_thread(str(thread_id))

            # 3.删除会话元数据
            await self.repository.delete(thread)

    async def get_history(
            self,
            thread_id: UUID,
    ) -> ChatHistoryResponse:
        # 读取Agent最新状态
        config = {"configurable": {"thread_id": str(thread_id)}}
        snapshot = await self.agent.aget_state(config)

        # 只保留用户消息和AI消息
        messages = []
        for message in snapshot.values.get("messages", []):
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue

            if message.text:
                messages.append(
                    ChatMessageResponse(
                        role=role,
                        content=message.text,
                    )
                )

        return ChatHistoryResponse(
            thread_id=thread_id,
            messages=messages,
        )