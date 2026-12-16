from fastapi.sse import ServerSentEvent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from app.agents.schemas import InsuranceAgentContext
from app.core.logging import get_logger
from app.modules.chat.schemas import ChatRequest

logger = get_logger(__name__)


class ChatService:

    def __init__(self,agent: CompiledStateGraph):
        self.agent = agent

    async def chat(self,chat: ChatRequest):
        #执行agent
        config = {"configurable":{"thread_id":chat.thread_id}}
        #封装user_id
        context = InsuranceAgentContext(user_id=111)
        response= await self.agent.astream_events({"messages":[HumanMessage(chat.message)]},config=config,
                                              version="v3",
                                              context=context)

        # v3 的 run.messages 只投影根级节点的 LLM 调用；意图路由进入子图工作流后，
        # 真正的 token 落在嵌套命名空间里，不会出现在 run.messages 上。要跨命名空间
        # 取到完整回复，只能直接消费原始事件流：
        #   1. 流式输出的节点 -> content-block-delta 里的 text-delta 增量；
        #   2. 未流式、直接返回整条消息的节点 -> AIMessage。
        # 用节点名做去重，避免既流式又整条返回时重复输出。
        streamed_nodes: set[str] = set()

        async for event in response:
            if event.get("method") != "messages":
                continue
            payload, metadata = event["params"]["data"]
            node = (metadata or {}).get("langgraph_node")

            if isinstance(payload, dict) and payload.get("event") == "content-block-delta":
                delta = payload.get("delta") or {}
                if delta.get("type") == "text-delta" and delta.get("text"):
                    streamed_nodes.add(node)
                    yield ServerSentEvent(data=delta["text"],event="message")
            elif isinstance(payload, AIMessage) and not isinstance(payload, AIMessageChunk):
                if node not in streamed_nodes and payload.text:
                    yield ServerSentEvent(data=payload.text,event="message")

        yield ServerSentEvent(data="[DONE]",event="done")