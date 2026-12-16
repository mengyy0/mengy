from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from decimal import Decimal

from app.modules.product.models import Product


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def find_candidates(self, categories: list[str],
                              premium_min: Decimal | None,
                              limit_per_category: int, ) -> list[Product]:
        # 返回对象列表
        candidate_products = []
        # 对传入进来的categories进行去重
        for category in dict.fromkeys(categories):
            # 构造查询条件
            conditions = [Product.status == "active", Product.category == category]
            if premium_min is not None:
                conditions.append(Product.min_premium < premium_min)

            products = await self.session.scalars(
                select(Product).where(*conditions).order_by(Product.min_premium.asc())
                .limit(limit_per_category)
            )
            candidate_products.extend(products.all())

        return candidate_products

    async def find_page(
        self,
        category: str | None,
        product_name: str | None,
        page: int,
        page_size: int,
    ) -> tuple[list[Product], int]:
        # 1.组装查询条件
        # 1.1.默认只查询active状态的产品
        conditions = [Product.status == "active"]
        # 1.2.如果有category，则添加category过滤
        if category:
            conditions.append(Product.category == category)
        # 1.3.如果有name，则添加模糊查询过滤，ilike：忽略大小写
        if product_name:
            keyword = f"%{product_name.strip()}%"
            conditions.append(Product.name.ilike(keyword))
        # 2.查询总条数
        #如果用execute,获取总条数就要这样写：total.scalar()
        total = await self.session.scalar(
            select(func.count(Product.id)).where(*conditions)
        )

        # 3.查询分页数据
        # 如果用execute，获取列表就要这样写：products.scalars().all()
        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
            .offset((page - 1) * page_size) # 起点
            .limit(page_size)               # 每页大小
        )
        return products.all(), total