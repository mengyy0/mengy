from sqlalchemy.ext.asyncio import AsyncSession
from decimal import Decimal

from .models import Product
from .repository import ProductRepository

class ProductService:

    def __init__(self, session: AsyncSession):
        self.session =session
        self.repository = ProductRepository(session)

    async def list_candidates(
            self,
            categories: list[str],
            premium_min: Decimal | None,
            limit_per_category: int,
    ) -> list[Product]:
        return await self.repository.find_candidates(
            categories=categories,
            premium_min=premium_min,
            limit_per_category=limit_per_category,
        )

    async def query_product_page(
        self,
        category: str,
        product_name: str,
        page: int,
        page_size: int
    ) -> tuple[list, int]:
        return await self.repository.find_page(
            category,
            product_name,
            page,
            page_size
        )