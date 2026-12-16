from typing import Sequence

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from app.agents.schemas import RouteResult
from app.core.config import settings

SYSTEM_PROMPT = """
你是保险商城智能客服的意图识别节点，请判断用户消息应该交给哪个工作流。

intent只能从以下选项中选择：
- recommendation_plan：保险产品咨询、产品条款、保险推荐、方案管理和投保咨询
- claim：报案、理赔责任、理赔材料、理赔流程和理赔进度
- human_handoff：投诉、高风险问题或用户明确要求人工服务
- chitchat：与保险业务无关的普通聊天
- fallback：无法判断用户意图
""".strip()

class IntentRouter:

    def __init__(self) -> None:
        model = init_chat_model(
            model=settings.llm.chat_model,
            model_provider="deepseek",
            api_key=settings.llm.api_key,
            extra_body={"thinking": {"type": "disabled"}},
        )
        self.model = model.with_structured_output(RouteResult)

    @staticmethod
    def _extract_text(content) -> str:
        """把消息内容统一成纯文本（内容可能是字符串或内容块列表）"""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            return "".join(parts)
        return ""

    def _clean_message(self, message: BaseMessage) -> BaseMessage | None:
        """
        只保留纯文本，剥离 tool_calls 和工具返回消息。
        意图识别模型使用结构化输出（底层是工具调用），若历史里带有其他工具调用，
        模型会模仿它返回同名工具调用，导致 OutputParserException。
        """
        text = self._extract_text(message.content)
        if not text:
            return None
        if isinstance(message, HumanMessage):
            return HumanMessage(content=text)
        if isinstance(message, AIMessage):
            return AIMessage(content=text)
        return None

    #Sequence[BaseMessage] 它告诉调用者："给我一系列消息就行，我不在乎是什么容器，也不会修改它。"
    def route(self,messages: Sequence[BaseMessage]) -> RouteResult | str:
        #当前用户问题
        current_message = messages[-1]
        all_history = messages[:-1]  # 所有历史消息
        history = list(all_history[-6:])  # 最近6条
        #组装提示词
        prompt = [SystemMessage(content=SYSTEM_PROMPT)]
        #添加历史信息（仅纯文本，避免历史中的工具调用干扰结构化输出）
        prompt.extend(
            cleaned for msg in history
            if (cleaned := self._clean_message(msg)) is not None
        )
        #最后添加当前消息，让模型重点关注
        prompt.append(self._clean_message(current_message) or current_message)
        print(f"提示词:{prompt}")
        result = self.model.invoke(prompt)
        print(f"模型意图识别完成:{result}")
        return result

intent_router = IntentRouter()