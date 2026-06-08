"""FastAPI scoring service for mule-account detection.

Run:  uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.serve import accounts_from_transactions, load_bundle, score_accounts

app = FastAPI(
    title="Mule Account Detection API",
    description="Score bank accounts for money-mule risk from their transactions.",
    version="1.0.0",
)


class Transaction(BaseModel):
    user_id: str
    transaction_date: str | None = None
    transaction_time: str | None = None
    amount: float = 0.0
    merchant: str | None = None
    merchant_category: str | None = None
    card_type: str | None = None
    card_last_4: int | None = 0
    country: str | None = None
    device_type: str | None = None
    ip_address: str | None = None
    user_age: float | None = None
    account_age_days: int | None = 0
    transaction_count_24h: int | None = 0
    avg_transaction_amount: float | None = None
    distance_from_last_transaction: float | None = None
    is_weekend: int | None = 0
    is_international: int | None = 0
    merchant_reputation_score: float | None = None
    is_fraud: int | None = 0


class ScoreRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1)


@app.get("/health")
def health() -> dict[str, Any]:
    bundle = load_bundle()
    return {
        "status": "ok",
        "threshold": bundle.threshold,
        "n_model_features": len(bundle.model_features),
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    if not config.METRICS_FILE.exists():
        raise HTTPException(404, "metrics.json not found - run train.py first")
    return json.loads(config.METRICS_FILE.read_text())


@app.get("/top")
def top_accounts(n: int = 25) -> list[dict[str, Any]]:
    if not config.SCORED_ACCOUNTS_FILE.exists():
        raise HTTPException(404, "scored_accounts.csv not found - run train.py first")
    df = pd.read_csv(config.SCORED_ACCOUNTS_FILE).head(n)
    return df.to_dict(orient="records")


@app.post("/score")
def score(req: ScoreRequest) -> dict[str, Any]:
    """Score one or more accounts from their raw transactions."""
    raw = pd.DataFrame([t.model_dump() for t in req.transactions])
    try:
        accounts = accounts_from_transactions(raw)
        result = score_accounts(accounts)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"scoring failed: {exc}") from exc
    return {"results": result.to_dict(orient="records")}
