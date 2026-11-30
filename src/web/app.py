"""Computation routes reached only through the Rust server's private bridge (src.web.bridge).

The Rust server owns pages, static files, request origin checks, request limits and
all read-only queries; nothing here opens a listener.
"""

from fastapi import FastAPI

from src.web.api import router
from src.web.research_api import router as research_router
from src.web.review_api import router as review_router

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(router)
app.include_router(research_router)
app.include_router(review_router)
