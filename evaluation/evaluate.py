"""RAG 效果评估脚本。

对测试集中的每个问题：
1. 用项目的 ParentChunkRetriever 检索条款上下文（与线上 RAG 一致）；
2. 用大模型基于检索上下文生成回答；
3. 用 RAGAS 计算四个指标：
   - Faithfulness（忠实度）
   - Context Recall（上下文召回率）
   - Answer Relevancy（答案相关性）
   - Context Precision（上下文精确率）

用法（在项目根目录执行）：
    uv run python evaluation/evaluate.py
    uv run python evaluation/evaluate.py --testset evaluation/testset.jsonl --limit 10
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# 保证从任意目录执行都能导入 app 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

import pandas as pd
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.core.config import settings
from app.infra.database import close_database
from app.rag import close_rag, retriever

DEFAULT_TESTSET = PROJECT_ROOT / "evaluation" / "testset.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "result.csv"
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
EMBEDDING_MODEL = "text-embedding-v4"

ANSWER_PROMPT = """你是保险条款问答助手。请严格依据下面提供的保险条款内容回答用户问题：
1. 只使用条款中的信息，不要编造；
2. 如果条款中没有相关信息，请直接回答"条款中未提及"；
3. 回答简洁、准确。

保险条款内容：
{contexts}

用户问题：{question}
"""


def load_testset(path: Path, limit: int | None) -> list[dict]:
    samples: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    if limit:
        samples = samples[:limit]
    return samples


def build_ragas_components():
    """构建 RAGAS 需要的评估模型和嵌入模型。"""
    # 评估用大模型：走 DeepSeek 的 OpenAI 兼容接口
    evaluator_client = AsyncOpenAI(
        api_key=settings.llm.api_key,
        base_url=DEEPSEEK_BASE_URL,
    )
    evaluator_llm = llm_factory(
        settings.llm.chat_model,
        provider="openai",
        client=evaluator_client,
    )

    # 评估用向量模型：走 DashScope 的 OpenAI 兼容接口（指标内部使用异步调用）
    dashscope_api_key = os.environ["DASHSCOPE_API_KEY"]
    dashscope_base_url = os.environ["DASHSCOPE_BASE_URL"]
    evaluator_embeddings = OpenAIEmbeddings(
        client=AsyncOpenAI(api_key=dashscope_api_key, base_url=dashscope_base_url),
        model=EMBEDDING_MODEL,
    )
    return evaluator_llm, evaluator_embeddings


async def generate_answer(client: AsyncOpenAI, question: str, contexts: list[str]) -> str:
    context_text = "\n\n".join(contexts) if contexts else "（无检索结果）"
    response = await client.chat.completions.create(
        model=settings.llm.chat_model,
        messages=[
            {
                "role": "user",
                "content": ANSWER_PROMPT.format(contexts=context_text, question=question),
            }
        ],
        temperature=0,
    )
    return (response.choices[0].message.content or "").strip()


def metric_value(result) -> float | None:
    """提取 RAGAS 指标结果中的数值，异常时返回 None。"""
    if isinstance(result, Exception):
        return None
    try:
        return float(getattr(result, "value", result))
    except (TypeError, ValueError):
        return None


def build_metrics(evaluator_llm, evaluator_embeddings):
    return {
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "context_recall": ContextRecall(llm=evaluator_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),
        "context_precision": ContextPrecision(llm=evaluator_llm),
    }


async def evaluate_sample(
    sample: dict,
    answer_client: AsyncOpenAI,
    metrics: dict,
    semaphore: asyncio.Semaphore,
) -> dict:
    question = sample["question"]
    reference = sample["reference"]
    product_id = sample["product_id"]

    async with semaphore:
        # 1.项目检索（与线上 RAG 一致）
        chunks = await retriever.retrieve(question, product_id)
        contexts = [chunk.content for chunk in chunks]

        # 2.基于检索上下文生成回答
        try:
            answer = await generate_answer(answer_client, question, contexts)
        except Exception as error:  # noqa: BLE001 - 单条失败不影响整体评估
            print(f"[回答生成失败] {question}: {error}")
            answer = ""

        # 3.RAGAS 四项指标
        results = await asyncio.gather(
            metrics["faithfulness"].ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            ),
            metrics["context_recall"].ascore(
                user_input=question,
                retrieved_contexts=contexts,
                reference=reference,
            ),
            metrics["answer_relevancy"].ascore(
                user_input=question,
                response=answer,
            ),
            metrics["context_precision"].ascore(
                user_input=question,
                reference=reference,
                retrieved_contexts=contexts,
            ),
            return_exceptions=True,
        )
        metric_keys = [
            "faithfulness",
            "context_recall",
            "answer_relevancy",
            "context_precision",
        ]
        metric_results: dict[str, float | None] = {}
        for key, result in zip(metric_keys, results):
            if isinstance(result, Exception):
                print(f"  [指标失败] {key}: {type(result).__name__}: {result}")
            metric_results[key] = metric_value(result)
        faithfulness = metric_results["faithfulness"]
        context_recall = metric_results["context_recall"]
        answer_relevancy = metric_results["answer_relevancy"]
        context_precision = metric_results["context_precision"]

    return {
        "question": question,
        "reference": reference,
        "product_id": product_id,
        "response": answer,
        "contexts": contexts,
        "faithfulness": metric_value(faithfulness),
        "context_recall": metric_value(context_recall),
        "answer_relevancy": metric_value(answer_relevancy),
        "context_precision": metric_value(context_precision),
    }


def print_summary(df: pd.DataFrame) -> None:
    metric_names = [
        ("faithfulness", "Faithfulness（忠实度）"),
        ("context_recall", "Context Recall（上下文召回率）"),
        ("answer_relevancy", "Answer Relevancy（答案相关性）"),
        ("context_precision", "Context Precision（上下文精确率）"),
    ]
    print("\n========== 评估结果 ==========")
    print(f"样本数：{len(df)}")
    for column, label in metric_names:
        values = df[column].dropna()
        mean = values.mean() if len(values) else float("nan")
        print(f"{label}: {mean:.4f}（有效 {len(values)} 条）")
    print("=============================")


async def main() -> None:
    parser = argparse.ArgumentParser(description="使用 RAGAS 评估 RAG 效果")
    parser.add_argument("--testset", type=Path, default=DEFAULT_TESTSET, help="测试集路径（JSONL）")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="评估明细输出路径（CSV）")
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 条样本")
    parser.add_argument("--concurrency", type=int, default=3, help="并发数")
    args = parser.parse_args()

    if not args.testset.exists():
        print(f"测试集不存在：{args.testset}，请先运行 evaluation/generate_testset.py")
        return

    samples = load_testset(args.testset, args.limit)
    if not samples:
        print("测试集为空")
        return
    print(f"共加载 {len(samples)} 条测试样本")

    evaluator_llm, evaluator_embeddings = build_ragas_components()
    metrics = build_metrics(evaluator_llm, evaluator_embeddings)
    answer_client = AsyncOpenAI(
        api_key=settings.llm.api_key,
        base_url=DEEPSEEK_BASE_URL,
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    try:
        rows = []
        for index, sample in enumerate(samples, start=1):
            print(f"[{index}/{len(samples)}] {sample['question']}")
            row = await evaluate_sample(sample, answer_client, metrics, semaphore)
            rows.append(row)
            print(
                f"  faithfulness={row['faithfulness']} "
                f"recall={row['context_recall']} "
                f"relevancy={row['answer_relevancy']} "
                f"precision={row['context_precision']}"
            )
    finally:
        close_rag()
        await close_database()

    df = pd.DataFrame(rows)
    # 上下文列表转成可读字符串再保存
    df["contexts"] = df["contexts"].apply(lambda items: "\n\n".join(items))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")

    print_summary(df)
    print(f"\n明细已保存到 {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
