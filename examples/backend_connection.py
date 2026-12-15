"""Example only: adapt to the existing NeuralOrbit app and auth/database code."""

from fastapi import FastAPI

from neuralorbit_brain.api import create_brain_router
from neuralorbit_brain.factory import build_brain_services, create_postgres_pool
from neuralorbit_brain.schemas import TenantContext
from neuralorbit_brain.config import get_settings

app = FastAPI()


async def get_brain_tenant_context() -> TenantContext:
    """Replace this body with existing authentication and workspace dependencies.

    The current user and workspace must come from verified backend state.
    Never read tenant_id from a request body, query parameter or browser storage.
    """
    raise NotImplementedError("Connect the existing NeuralOrbit auth/workspace dependencies")


@app.on_event("startup")
async def startup() -> None:
    pool = await create_postgres_pool(get_settings())
    services = build_brain_services(pool)
    app.state.brain_pool = pool
    app.state.brain_services = services
    app.include_router(
        create_brain_router(services, get_brain_tenant_context),
        prefix="/api/v1/brain",
    )


@app.on_event("shutdown")
async def shutdown() -> None:
    await app.state.brain_services.ai.close()
    await app.state.brain_pool.close()
