"""FastAPI application for the referee-rag service."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..logging_setup import configure_logging
from ..settings import settings
from .routes import router

configure_logging()
app = FastAPI(title="referee-rag", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.api_cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
