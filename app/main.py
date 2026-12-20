"""FastAPI chat endpoint for the Final Rentals policy / booking demo."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import llm
from .policy import POLICY, REFUSAL, answer_policy, retrieve_policy
from .tools import (
    detect_booking_intent,
    extract_booking_slots,
    format_search_result,
    has_explicit_booking_verb,
    search_cars,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("askffin.api")

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")

@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the local GGUF once at startup (no-op if disabled or unavailable).
    llm.get_llm()
    yield


app = FastAPI(
    title="AskFfin policy assistant (demo)",
    version="1.0.0",
    description=(
        "Minimal FastAPI chat endpoint grounded only in the sample Final Rentals policy. "
        "Calls the mock search_cars tool when the customer wants to book."
    ),
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(default="", max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    intent: Literal["policy", "booking", "refusal"]
    sources: list[dict[str, str]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    missing_slots: list[str] = Field(default_factory=list)
    grounded: bool = True
    used_model: bool = False
    model: str | None = None


def _join_words(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _last_assistant_text(history: list[Message]) -> str:
    for message in reversed(history):
        if message.role == "assistant" and message.content.strip():
            return message.content.strip()
    return ""


def _booking_followup(history: list[Message]) -> bool:
    last = _last_assistant_text(history).lower()
    return (
        "i can search cars for you" in last
        or "i couldn't search yet" in last
    )


def _recover_slots_from_history(history: list[Message]) -> dict[str, Any]:
    """Recover already-given city/dates when a customer answers a follow-up."""
    recovered: dict[str, Any] = {"city": None, "pickup_date": None, "return_date": None}
    for message in reversed(history[-10:]):
        if message.role != "user":
            continue
        slots = extract_booking_slots(message.content)
        if not recovered["city"] and slots.get("city"):
            recovered["city"] = slots["city"]
        if not recovered["pickup_date"] and slots.get("pickup_date"):
            recovered["pickup_date"] = slots["pickup_date"]
        if not recovered["return_date"] and slots.get("return_date"):
            recovered["return_date"] = slots["return_date"]
        if all(recovered.values()):
            break
    return recovered


def _merge_slots(current: dict[str, Any], history: list[Message]) -> dict[str, Any]:
    previous = _recover_slots_from_history(history)
    merged = dict(current)
    current_dates = current.get("dates_found") or []
    # The assistant asked for a return date and the customer replied with one
    # date: that date is the return, while the pick-up stays from history.
    if (
        len(current_dates) == 1
        and previous.get("pickup_date")
        and not previous.get("return_date")
        and not current.get("return_date")
    ):
        merged["pickup_date"] = previous["pickup_date"]
        merged["return_date"] = current_dates[0]
        merged["dates_found"] = list(previous.get("dates_found") or []) + current_dates
    for key in ("city", "pickup_date", "return_date"):
        if not merged.get(key) and previous.get(key):
            merged[key] = previous[key]
    return merged


def _booking_answer(slots: dict[str, Any]) -> ChatResponse:
    missing: list[str] = []
    if not slots.get("city"):
        missing.append("pick-up city")
    if not slots.get("pickup_date"):
        missing.append("pick-up date")
    if not slots.get("return_date"):
        missing.append("return date")

    if missing:
        known_bits: list[str] = []
        if slots.get("city"):
            known_bits.append(f"city {slots['city']}")
        if slots.get("pickup_date"):
            known_bits.append(f"pick-up {slots['pickup_date']}")
        if slots.get("return_date"):
            known_bits.append(f"return {slots['return_date']}")
        prefix = f"I have the {_join_words(known_bits)}. " if known_bits else ""
        reply = (
            f"{prefix}I can search cars for you, but I need the {_join_words(missing)}. "
            "For example: 'Book a car in Malaga from 2027-07-10 to 2027-07-17'."
        )
        return ChatResponse(
            reply=reply,
            intent="booking",
            missing_slots=missing,
            grounded=True,
            used_model=False,
            model=None,
        )

    try:
        result = search_cars(slots["city"], slots["pickup_date"], slots["return_date"])
    except ValueError as exc:
        return ChatResponse(
            reply=(
                f"I couldn't search yet: {exc} Please check the city and dates "
                "(use YYYY-MM-DD; the return date must be on or after pick-up and "
                "not in the past)."
            ),
            intent="booking",
            missing_slots=[],
            grounded=True,
            used_model=False,
            model=None,
        )

    tool_call = {
        "name": "search_cars",
        "arguments": {
            "city": slots["city"],
            "pickup_date": slots["pickup_date"],
            "return_date": slots["return_date"],
        },
        "result": result,
    }
    return ChatResponse(
        reply=format_search_result(result),
        intent="booking",
        tool_calls=[tool_call],
        grounded=True,
        used_model=False,
        model=None,
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": llm.model_info(),
        "policy_topics": [entry["topic"] for entry in POLICY],
        "policy_only": True,
    }


@app.get("/policy")
def policy() -> dict[str, Any]:
    return {
        "policy": [
            {"id": entry["id"], "topic": entry["topic"], "text": entry["text"]}
            for entry in POLICY
        ]
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="message must not be empty")

    history = request.history[-20:]

    policy_hits = retrieve_policy(message)
    booking_intent = detect_booking_intent(message)
    followup = _booking_followup(history)

    slots = extract_booking_slots(message)
    has_dates = bool(slots.get("pickup_date") or slots.get("return_date"))
    explicit = has_explicit_booking_verb(message)

    # A policy question wins unless this is an explicit booking with dates
    # (e.g. "Book a car in Malaga from ... with a credit card").
    policy_priority = bool(policy_hits) and not (booking_intent and has_dates and explicit)

    if policy_priority:
        answer = answer_policy(message, llm.get_llm())
        if answer is not None:
            log.info("intent=policy used_model=%s sources=%s", answer.used_model, [s["id"] for s in answer.sources])
            return ChatResponse(
                reply=answer.text,
                intent="policy",
                sources=answer.sources,
                grounded=answer.grounded,
                used_model=answer.used_model,
                model=(llm.model_info().get("model") if answer.used_model else None),
            )

    if booking_intent or (followup and (has_dates or slots.get("city"))):
        merged = _merge_slots(slots, history) if followup else slots
        response = _booking_answer(merged)
        log.info("intent=booking tool_calls=%d missing=%s", len(response.tool_calls), response.missing_slots)
        return response

    if policy_hits:
        # Defensive path: policy_hits was prioritised above, but keep routing total.
        answer = answer_policy(message, llm.get_llm())
        if answer is not None:
            return ChatResponse(
                reply=answer.text,
                intent="policy",
                sources=answer.sources,
                grounded=answer.grounded,
                used_model=answer.used_model,
                model=(llm.model_info().get("model") if answer.used_model else None),
            )

    log.info("intent=refusal")
    return ChatResponse(reply=REFUSAL, intent="refusal", grounded=True, used_model=False, model=None)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
