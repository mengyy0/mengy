from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from app.agents.insurance_advisor import init_insurance_agent
from app.agents.chitchat import init_chitchat_agent
from app.agents.intent_router import intent_router
from app.agents.schemas import (
    InsuranceAgentContext,
    InsuranceAgentState,
    RouteResult,
)

def route_node(state: InsuranceAgentState) -> dict:
    print("执行意图识别节点...")
    # 将历史消息都传过去
    result = intent_router.route(state["messages"])
    # 只更新状态，不控制跳转
    return {
        "route_info": result
    }


def chitchat_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage(content="你好，今天想聊点什么？")]}


def recommendation_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage(content="保险推荐工作流暂未接入。")]}


def claim_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage(content="理赔工作流暂未接入。")]}


def human_handoff_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage(content="已记录转人工请求，后续可接入人工客服系统。")]}


def fallback_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage(content="我还不能确定你的需求，请说明是想咨询保险、推荐方案还是办理理赔。")]}


def route_after_router(state: InsuranceAgentState):
    """根据路由结果决定下一个节点"""
    intent_result = state.get("route_info")
    print(f"意图识别结果：{intent_result}")
    if intent_result is None:
        return "fallback"
    return intent_result.intent  # 直接返回意图字符串


def init_insurance_orchestrator(checkpointer: AsyncPostgresSaver):
    """初始化保险顾问主Graph"""
    builder = StateGraph(InsuranceAgentState,context_schema=InsuranceAgentContext,)

    # 添加所有节点
    builder.add_node("route", route_node)
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("recommendation_plan", init_insurance_agent(checkpointer))
    builder.add_node("claim", claim_node)
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    # 固定边：从 START 到 route
    builder.add_edge(START, "route")

    # 条件边：从 route 动态路由到不同节点
    builder.add_conditional_edges(
        "route",
        route_after_router,
        {
            "chitchat": "chitchat",
            "recommendation_plan": "recommendation_plan",
            "claim": "claim",
            "human_handoff": "human_handoff",
            "fallback": "fallback",
        },
    )

    # 所有执行节点结束后回到 END
    builder.add_edge("chitchat", END)
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("claim", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)

    return builder.compile(checkpointer=checkpointer)