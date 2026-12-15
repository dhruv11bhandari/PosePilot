"""Section 10: the FastAPI app. Run with: uvicorn api.main:app --reload (from backend/)."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.jobs_routes import router as jobs_router

app = FastAPI(
    title="PosePilot API",
    description="AI-powered motion capture and intelligent animation retargeting.",
    version="0.1.0",
)

# Permissive CORS for local dev (the frontend runs on a different Vite dev-server port).
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

app.include_router(jobs_router, prefix="/api")


@app.get("/api/health")
async def health():
    return {"status": "ok"}
