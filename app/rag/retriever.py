from langchain_milvus import Milvus
from pymilvus import Function, FunctionType
from pymilvus.exceptions import MilvusException

from app.infra.database import AsyncSessionFactory
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository
from app.core.logging import get_logger
logger = get_logger(__name__)


def create_reranker(query: str) -> Function:
    """milvus的reranker function，这里采用ali的重排模型"""
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": "ali",
            "model_name": "qwen3-rerank",
            "queries": [query],
            "max_client_batch_size": 5,
        },
    )


def _is_empty_result_error(error: MilvusException) -> bool:
    """判断是否为 Milvus 已知问题：混合检索命中 0 条结果时抛出的
    code=5 service internal error: unsupported ID type。
    该问题在较新版本的 Milvus 服务端已修复，见 milvus-io/milvus#51999。
    """
    return (
        getattr(error, "code", None) == 5
        and "unsupported ID type" in str(error)
    )


class ParentChunkRetriever:

    def __init__(self, vector_store: Milvus, k: int = 5):
        self.vector_store = vector_store
        self.k = k
        logger.info("RAG Retriever 初始化完成✅️")

    async def retrieve(self, query: str, product_id: int) -> list[ParentChunk]:
        # 1.在指定产品内混合检索并重排，得到子块
        try:
            child_chunks = await self.vector_store.asimilarity_search(
                query=query,
                k=self.k,
                fetch_k=10,
                expr=f"product_id == {product_id}",
                reranker=create_reranker(query),
            )
        except MilvusException as error:
            # 产品没有任何入库分块时，Milvus 会命中已知 bug 并抛异常，
            # 这里按“无检索结果”处理，避免整个工具调用失败
            if _is_empty_result_error(error):
                logger.warning(
                    "条款检索命中 0 条分块（确认该产品已完成入库？）",
                    product_id=product_id,
                )
                return []
            raise

        # 2.提取parent_id，并按照召回顺序去重
        parent_ids = list(
            dict.fromkeys(  # 用dict.fromkeys对parent_id滤重
                child.metadata["parent_id"] for child in child_chunks
            )
        )
        if not parent_ids:
            return []

        # 3.根据parent_id批量查询父块
        async with AsyncSessionFactory() as session:
            repository = ParentChunkRepository(session)
            parent_chunks = await repository.list_by_ids(parent_ids)

        # 4.按照子块召回顺序组装父文档

        # 4.1.先组装dict{parent_id, parent_chunk}
        parent_chunk_map = {
            str(parent.id): parent
            for parent in parent_chunks
        }
        # 4.2.按照召回的parent_ids顺序遍历，再到dict中拿到parent
        return [
            parent_chunk_map[parent_id]  # 推导式的结果
            for parent_id in parent_ids  # 推导式数据来源
        ]