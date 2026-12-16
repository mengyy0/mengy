from dataclasses import dataclass
from typing import Literal, NotRequired

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "claim",
    "human_handoff",
    "fallback",
]


class RouteResult(BaseModel):
    """意图识别结果"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    confidence: float = Field(ge=0, le=1, description="意图识别置信度")
    reason: str = Field(description="判断该意图的理由")


class InsuranceAgentState(MessagesState):
    """保险顾问主Graph状态"""

    route_info: NotRequired[RouteResult]
    previous_workflow: NotRequired[Intent]
    active_workflow: NotRequired[Intent]


@dataclass(frozen=True)
class InsuranceAgentContext:
    """保险顾问Agent运行时上下文"""

    user_id: int