from datetime import datetime

from pydantic import BaseModel, Field


class TicketIn(BaseModel):
    ticket_id: str | None = None
    subject: str | None = Field(None, examples=["Charged twice"])
    body: str = Field(..., min_length=1, examples=["I was charged twice for my subscription, please refund."])
    language: str | None = Field(None, examples=["en"])


class ClassScore(BaseModel):
    queue: str
    probability: float


class PredictionOut(BaseModel):
    ticket_id: str
    queue: str
    confidence: float
    routed_to: str
    top3: list[ClassScore]
    model_version: str
    created_at: datetime
    latency_ms: float


class FeedbackIn(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=256)
    true_queue: str = Field(..., min_length=1, max_length=256)


class HistoryItem(BaseModel):
    ticket_id: str
    queue: str
    confidence: float
    routed_to: str
    model_version: str
    created_at: datetime
    true_queue: str | None


class BatchIn(BaseModel):
    tickets: list[TicketIn] = Field(..., min_length=1, max_length=1000)


class BatchOut(BaseModel):
    predictions: list[PredictionOut]


class ModelInfo(BaseModel):
    name: str
    algorithm: str
    version: str
    run_id: str
    loaded_at: datetime
    classes: list[str]
    confidence_threshold: float
    metrics: dict[str, float]


class ReloadOut(BaseModel):
    changed: bool
    version: str
