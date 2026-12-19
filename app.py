"""Local FastAPI service for refund scoring, ticket triage and care chat."""

from datetime import date
from threading import Lock
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
MODEL_VERSION = "v2"
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
SessionId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
sessions = {}
sessions_lock = Lock()


class OrderInput(BaseModel):
    """Cleaned order fields accepted by the refund model."""

    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(min_length=1)
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value: bool


class TriageInput(BaseModel):
    text: NonEmpty


class AskInput(BaseModel):
    message: NonEmpty
    session_id: SessionId


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    probability = predict_one(order.model_dump(mode="json"))
    return {"risk_probability": probability, "threshold": RISK_THRESHOLD, "flag": probability >= RISK_THRESHOLD}


@app.post("/triage")
def triage(request: TriageInput):
    category, confidence = classify_ticket(request.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(request: AskInput):
    with sessions_lock:
        if request.session_id not in sessions:
            sessions[request.session_id] = (Memory(), Lock())
        memory, lock = sessions[request.session_id]
    with lock:
        result = run_agent(request.message, memory)
    return {"answer": result["answer"], "trace": result["trace"]}
