from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from decimal import Decimal
from typing import Annotated
from app.common.schemas import PageResult
from app.infra.database import get_session
from app.modules.product.schemas import ProductResponse
from app.modules.product.service import ProductService

router = APIRouter(prefix="/api/v1/products", tags=["产品相关接口"])

def get_service(session: AsyncSession = Depends(get_session)):
    return ProductService(session)

"""
注意，类似category可以不传的参数，必须写成类似 str|None = None，否则他会认为是必输参数，如果不传就报422错误
"""
@router.get("", response_model=PageResult[ProductResponse])
async def query_product_page(
    category: str | None = None,
    product_name: str | None = None,
    page: int = 1,
    page_size: int = 20,
    service: ProductService = Depends(get_service)
):
    # 2.查询
    products, total = await service.query_product_page(category, product_name, page, page_size)
    # 3.封装结果返回
    return PageResult(
        items = products, # list[Product]
        page = page,
        page_size = page_size,
        total = total
    )

@router.get("/candidates", response_model=list[ProductResponse])
async def list_candidates(
    categories: list[str] = Query(min_length=1),
    premium_min: Decimal | None = None,
    limit_per_category: int = 5,
    session: AsyncSession = Depends(get_session)
) -> list[ProductResponse]:
    # 1.获取Service
    service = ProductService(session)
    # 2.查询结果
    return await service.list_candidates(
        categories=categories,
        premium_min=premium_min,
        limit_per_category=limit_per_category,
    )