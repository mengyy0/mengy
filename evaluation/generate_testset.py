"""生成 RAG 评估测试集。

读取 data/raw/kb 下的条款 PDF，切块后用大模型为每个抽样块生成
一个「问题 + 标准答案」，并关联到数据库中的产品 ID。

用法（在项目根目录执行）：
    uv run python evaluation/generate_testset.py
    uv run python evaluation/generate_testset.py --samples-per-doc 5 --output evaluation/testset.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

# 保证从任意目录执行都能导入 app 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from openai import OpenAI
from pypdf import PdfReader
from sqlalchemy import select
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.models import Product

KB_DIR = PROJECT_ROOT / "data" / "raw" / "kb"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "testset.jsonl"

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

# 让模型基于条款片段生成「用户会问的问题 + 有据可依的答案」
GENERATION_PROMPT = """你是保险领域的测试集标注员。下面是一段保险条款原文，请基于它生成一条问答对。

要求：
1. 问题要像一个真实保险客户会问的问题，必须能够完全由下面这段条款回答。
2. 问题不要提到"上述条款""这段内容""文中"等字眼，要独立可读。
3. 答案必须严格来自条款原文，不得编造，可以适当精简但不得改变原意。
4. 只输出 JSON，格式：{{"question": "问题", "answer": "标准答案"}}

条款原文：
{chunk}
"""


def extract_pdf_text(pdf_path: Path) -> str:
    """提取 PDF 全文并做基础清洗。"""
    reader = PdfReader(str(pdf_path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    # 去掉连续空白，保留段落换行
    text = re.sub(r"[ \t　]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """按中文标点切块。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", ";", "，", ","],
        keep_separator="end",
    )
    return [c for c in splitter.split_text(text) if c.strip()]


def sample_chunks(chunks: list[str], k: int) -> list[str]:
    """均匀抽样，保证覆盖文档前中后部分，而不是只取开头。"""
    if k >= len(chunks):
        return chunks
    step = (len(chunks) - 1) / (k - 1) if k > 1 else 0
    indices = [round(i * step) for i in range(k)]
    # 去重并保持顺序
    return [chunks[i] for i in dict.fromkeys(indices)]


def parse_json_response(content: str) -> dict | None:
    """从模型输出中提取 JSON 对象。"""
    content = content.strip()
    # 去掉可能出现的 markdown 代码围栏
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()
    if not question or not answer:
        return None
    return {"question": question, "answer": answer}


def generate_qa(client: OpenAI, chunk: str, max_retries: int = 3) -> dict | None:
    """调用大模型生成一条问答对。"""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=settings.llm.chat_model,
                messages=[
                    {
                        "role": "user",
                        "content": GENERATION_PROMPT.format(chunk=chunk),
                    }
                ],
                temperature=0.3,
                response_format={"type": "json_object"},
            )
            qa = parse_json_response(response.choices[0].message.content or "")
            if qa:
                return qa
            print(f"  ! 第 {attempt} 次输出无法解析，重试中...")
        except Exception as error:  # noqa: BLE001 - 生成脚本，失败重试即可
            print(f"  ! 第 {attempt} 次请求失败：{error}")
    return None


async def load_clause_product_map() -> dict[str, int]:
    """查询数据库，建立「条款文件名 -> 产品 ID」映射。"""
    async with AsyncSessionFactory() as session:
        products = (await session.scalars(select(Product))).all()

    mapping: dict[str, int] = {}
    for product in products:
        if not product.clause_name:
            continue
        # 同一份条款可能对应多个产品，取 ID 最小的那个
        if product.clause_name not in mapping or product.id < mapping[product.clause_name]:
            mapping[product.clause_name] = product.id
    await close_database()
    return mapping


def build_client() -> OpenAI:
    return OpenAI(
        api_key=settings.llm.api_key,
        base_url=DEEPSEEK_BASE_URL,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="生成 RAG 评估测试集")
    parser.add_argument("--samples-per-doc", type=int, default=3, help="每份条款文档生成的问答数量")
    parser.add_argument("--chunk-size", type=int, default=1500, help="切块大小（字符数）")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="切块重叠（字符数）")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="测试集输出路径（JSONL）")
    args = parser.parse_args()

    pdf_files = sorted(KB_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"未在 {KB_DIR} 找到任何 PDF")
        return

    clause_product_map = await load_clause_product_map()
    client = build_client()

    samples: list[dict] = []
    seen_questions: set[str] = set()

    for pdf_path in pdf_files:
        clause_name = pdf_path.name
        product_id = clause_product_map.get(clause_name)
        if product_id is None:
            print(f"跳过 {clause_name}：数据库中没有对应产品")
            continue

        print(f"处理 {clause_name}（product_id={product_id}）")
        text = extract_pdf_text(pdf_path)
        chunks = split_chunks(text, args.chunk_size, args.chunk_overlap)
        if not chunks:
            print("  ! 未能提取到文本，跳过")
            continue

        picked = sample_chunks(chunks, args.samples_per_doc)
        for index, chunk in enumerate(picked, start=1):
            qa = generate_qa(client, chunk)
            if qa is None:
                print(f"  ! 第 {index}/{len(picked)} 个片段生成失败")
                continue

            question = qa["question"]
            if question in seen_questions:
                print(f"  - 重复问题，跳过：{question}")
                continue
            seen_questions.add(question)

            samples.append(
                {
                    "question": question,
                    "reference": qa["answer"],
                    "product_id": product_id,
                    "clause_name": clause_name,
                }
            )
            print(f"  + {question}")

    if not samples:
        print("没有生成任何测试样本")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"\n完成：共生成 {len(samples)} 条测试样本，已保存到 {args.output}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
