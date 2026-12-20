"""Grounded policy answering for the sample Final Rentals policy.

The policy below is the ONLY knowledge source for policy answers.  A small
open-source LLM is asked to paraphrase the relevant line, but every model
answer is validated against the policy (numbers, currencies and known
contradictions).  If the model is unavailable or hallucinates, the extractive
policy wording is returned instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

POLICY: list[dict[str, Any]] = [
    {
        "id": "age",
        "topic": "Minimum driver age",
        "text": "Minimum driver age is 21. Drivers under 25 pay a young driver fee.",
        "keywords": [
            "age", "young driver", "younger driver", "young", "minimum age",
            "minimum driver", "driver age", "under 25", "years old", "how old",
            "old enough",
        ],
    },
    {
        "id": "deposit",
        "topic": "Deposit and credit card",
        "text": "A credit card in the main driver's name is required for the deposit.",
        "keywords": [
            "deposit", "credit card", "credit cards", "debit card", "debit cards",
            "main driver", "card", "cards", "security hold", "security deposit",
            "pre-authorisation", "pre-authorization", "preauthorisation",
            "preauthorization", "visa", "mastercard", "amex", "american express",
        ],
    },
    {
        "id": "cancellation",
        "topic": "Cancellation",
        "text": "Free cancellation up to 48 hours before pickup.",
        "keywords": [
            "cancel", "cancellation", "cancelation", "free cancellation",
            "refund", "48 hours", "48h", "cancellation fee", "cancellation policy",
        ],
    },
    {
        "id": "fuel",
        "topic": "Fuel policy",
        "text": "Fuel policy is full to full.",
        "keywords": [
            "fuel", "petrol", "diesel", "tank", "refuel", "refuelling",
            "refueling", "full tank", "full to full", "gas tank", "empty tank",
        ],
    },
    {
        "id": "additional_driver",
        "topic": "Additional drivers",
        "text": "Additional drivers can be added at the counter for a daily fee.",
        "keywords": [
            "additional driver", "additional drivers", "another driver",
            "second driver", "extra driver", "add a driver", "add another driver",
            "add driver", "add drivers", "additional driver fee",
        ],
    },
]

# Canonical, extractive answers used when the model is unavailable or fails
# validation.  These are direct restatements of the policy line.
CANONICAL: dict[str, str] = {
    "age": "The minimum driver age is 21. Drivers under 25 pay a young driver fee.",
    "deposit": "A credit card in the main driver's name is required for the deposit.",
    "cancellation": "Free cancellation is available up to 48 hours before pickup.",
    "fuel": "The fuel policy is full to full.",
    "additional_driver": "Additional drivers can be added at the counter for a daily fee.",
}

REFUSAL = (
    "I don't know based on the policy provided. I can answer questions about "
    "driver age, the deposit, cancellation, fuel, and additional drivers, or "
    "help you search for a car."
)

SYSTEM_PROMPT = """Answer ONLY from POLICY, in one short sentence. Do not add facts.
If POLICY does not contain the answer, reply exactly: I don't know based on the policy provided.
POLICY:
{policy}
"""

# Small function-word vocabulary allowed in model paraphrases. Any content word
# not present in the retrieved policy (or in the customer's question) causes
# the paraphrase to be rejected, which keeps a tiny model grounded.
FUNCTION_WORDS = set(
    """a an the and or but if then than so of to in on at for with about from into by
    is are was were be been being am do does did have has had can could may might must
    should would will shall you your yours i me my we our ours they them their he she
    it its this that these those there here who whom whose which what when where why how
    not no yes only just also very too more most less least any all both each every some
    such own same other another up down out off over under again further once please
    answer answers answers question questions policy policies statement states state says
    say mentioned mentions mention provided according text wording rule rules rental
    rentals car cars vehicle vehicles customer customers information info detail details
    applies apply applicable available required require requires need needs needed
    old older younger age aged year years""".split()
)


@dataclass
class PolicyAnswer:
    text: str
    sources: list[dict[str, str]]
    grounded: bool
    used_model: bool


def _word_pattern(keyword: str) -> re.Pattern[str]:
    escaped = re.escape(keyword.lower()).replace(r"\ ", r"\s+")
    return re.compile(r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])")


def _age_number_in_question(text: str) -> int | None:
    patterns = [
        r"\b(?:i\s+am|i'm|i’m|aged|age\s+is|driver\s+is|driver\s+aged)\s+(\d{1,2})\b",
        r"\b(\d{1,2})\s*(?:years?\s*old|y/o|yo)\b",
        r"\bis\s+(\d{1,2})\s+(?:old\s+enough|too\s+young|ok\s+to\s+drive|allowed)\b",
        r"\b(\d{1,2})\s+old\s+enough\b",
        r"\b(?:rent|drive|hire)\b[^.!?]{0,30}\bat\s+(?:age\s+)?(\d{1,2})\b(?!\s*(?::\d{2}|am|pm))",
        r"\b(?:need|have)\s+to\s+be\s+(?:at\s+least\s+)?(\d{1,2})\b",
        r"\bmust\s+(?:i|you)\s+be\s+(\d{1,2})\b",
        r"\bminimum(?:\s+driver)?\s+age\s+(?:is\s+)?(\d{1,2})\b",
        r"\bage\s+(?:of\s+)?(\d{1,2})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            if 16 <= value <= 99:
                return value
    return None


# Questions that map to a policy topic even though they do not contain a fixed
# keyword phrase (for example "Can I add my wife as a driver?").
EXTRA_PATTERNS: dict[str, list[str]] = {
    "additional_driver": [
        r"\b(?:add|put|include)\b[^.!?]{0,40}\bdriver\b",
        r"\b(?:someone\s+else|another\s+person|other\s+people|friend|wife|husband|partner)\b[^.!?]{0,30}\b(?:drive|driver)\b",
    ],
}


def retrieve_policy(question: str) -> list[dict[str, Any]]:
    """Return relevant policy entries, best match first.

    Matching is keyword based; a policy line is only returned when a policy
    keyword actually appears, so out-of-scope questions return an empty list.
    """
    text = (question or "").lower()
    if not text.strip():
        return []

    hits: list[tuple[int, int, dict[str, Any]]] = []
    for entry in POLICY:
        score = sum(1 for keyword in entry["keywords"] if _word_pattern(keyword).search(text))
        if score:
            hits.append((score, len(entry["text"]), entry))

    # Ages typed as digits ("Can I rent at 22?") are an age-policy question
    # even when no age keyword is present.
    age_value = _age_number_in_question(text)
    if age_value is not None and all(entry["id"] != "age" for _, _, entry in hits):
        age_entry = next(entry for entry in POLICY if entry["id"] == "age")
        hits.append((1, len(age_entry["text"]), age_entry))

    for entry in POLICY:
        for pattern in EXTRA_PATTERNS.get(entry["id"], []):
            if re.search(pattern, text) and all(hit_entry["id"] != entry["id"] for _, _, hit_entry in hits):
                hits.append((1, len(entry["text"]), entry))

    hits.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return [entry for _, _, entry in hits]


def _specific_policy_answer(question: str, hits: list[dict[str, Any]]) -> str | None:
    """Handle questions about aspects the policy deliberately does not specify.

    Returning a clear "not specified" answer here is more accurate than letting
    a small model guess a number or an exception.
    """
    text = (question or "").lower()
    parts: list[str] = []
    ids = [entry["id"] for entry in hits]

    if "age" in ids:
        if re.search(r"\b(how much|how expensive|amount|cost|fee|price|charge)\b", text):
            parts.append(
                "The policy says drivers under 25 pay a young driver fee, but it "
                "does not specify the amount."
            )
        age_value = _age_number_in_question(text)
        if age_value is not None:
            if age_value < 21:
                parts.append(
                    f"The minimum driver age is 21, so a driver aged {age_value} "
                    "does not meet the minimum age."
                )
            elif age_value < 25:
                parts.append(
                    f"The minimum driver age is 21. A driver aged {age_value} is "
                    "under 25, so a young driver fee applies."
                )
            else:
                parts.append(
                    f"The minimum driver age is 21, and the young driver fee "
                    "applies to drivers under 25, so it would not apply to a "
                    f"driver aged {age_value}."
                )

    if "deposit" in ids:
        if "debit" in text:
            parts.append(
                "A credit card in the main driver's name is required for the "
                "deposit, so a debit card does not meet the policy requirement."
            )
        if re.search(r"\b(refund|refundable|refunded)\b", text):
            parts.append(
                "The policy does not say whether the deposit is refundable. It "
                "only states that a credit card in the main driver's name is "
                "required for the deposit."
            )
        if re.search(
            r"\b(how much|amount|cost|price)\b"
            r"|\bwhat\s+is\s+the\s+deposit\b(?!\s*(?:policy|rule|requirement))"
            r"|\bdeposit\s+amount\b",
            text,
        ):
            parts.append(
                "The policy does not specify the deposit amount; it only states "
                "that a credit card in the main driver's name is required."
            )
        if re.search(
            r"\b(which|what)\s+(?:credit\s+|debit\s+)?cards?\b"
            r"|\bcards?\s+(?:do\s+you\s+)?accept\b"
            r"|\baccept(?:ed)?\s+cards?\b"
            r"|\b(visa|mastercard|amex|american\s+express)\b",
            text,
        ):
            parts.append(
                "The policy only states that a credit card in the main driver's "
                "name is required for the deposit; it does not list accepted card "
                "brands."
            )
        if re.search(
            r"\b(?:someone\s+else|another\s+person|my\s+(?:wife|husband|partner|friend|parent|mother|father|sister|brother)|a\s+friend'?s?)\b"
            r"[^.!?]{0,30}\b(?:credit\s+)?card\b"
            r"|\b(?:credit\s+)?card\b[^.!?]{0,25}\b(?:someone\s+else|another\s+person)'?s?\s+name\b",
            text,
        ):
            parts.append(
                "The policy requires a credit card in the main driver's name, so "
                "a card in someone else's name would not meet that requirement "
                "unless that person is the main driver."
            )

    if "cancellation" in ids:
        hours = [int(value) for value in re.findall(r"\b(\d{1,2})\s*(?:hours?|hrs?)\b", text)]
        too_late = any(value < 48 for value in hours) or bool(
            re.search(r"\b(1|one)\s*day\s*(?:before|prior)\b|\bsame[-\s]day\b|\bwithin\s+48\b|\bless than 48\b", text)
        )
        if too_late:
            parts.append(
                "Free cancellation is only available up to 48 hours before "
                "pickup. Cancelling inside that 48-hour window would not qualify "
                "for free cancellation; the policy does not specify the fee."
            )
        if re.search(r"\b(how much|amount|cost|fee|price|charge)\b", text):
            if hours and not too_late:
                parts.append(
                    "The policy only states that cancellation is free up to 48 "
                    "hours before pickup; it does not specify any cancellation fee."
                )
            elif not hours:
                parts.append(
                    "The policy only states that cancellation is free up to 48 "
                    "hours before pickup; it does not specify a cancellation fee."
                )
        if re.search(r"\brefunds?\b", text):
            parts.append(
                "The policy only mentions free cancellation up to 48 hours before "
                "pickup; it does not specify a separate refund process."
            )

    if "fuel" in ids:
        if re.search(
            r"\b(what|which)\s+(?:type\s+of\s+)?fuel\b|\bfuel\s+type\b|\bpetrol\s+or\s+diesel\b",
            text,
        ):
            parts.append(
                "The policy does not specify the fuel type; it only states that "
                "the fuel policy is full to full."
            )
        elif re.search(r"\b(prepay|pre-pay|prepaid|pre-paid|buy fuel)\b", text):
            parts.append(
                "The policy does not specify prepaid fuel; it only states that "
                "the fuel policy is full to full."
            )
        elif re.search(r"\b(empty|not full|half|same level|same fuel level|different level|refuel charge|refuelling charge|refueling charge)\b", text):
            parts.append(
                "The fuel policy is full to full. The policy does not specify "
                "charges for returning the car at a different fuel level."
            )
        elif re.search(r"\b(how much|amount|cost|fee|price|charge)\b", text):
            parts.append(
                "The fuel policy is full to full; the policy does not specify "
                "refuelling charges."
            )

    if "additional_driver" in ids:
        if re.search(r"\b(how much|amount|cost|fee|price|charge)\b", text):
            parts.append(
                "Additional drivers can be added at the counter for a daily fee; "
                "the policy does not specify the amount."
            )
        if re.search(r"\b(age|minimum|licen[cs]e|how many|maximum|max)\b", text):
            parts.append(
                "The policy only states that additional drivers can be added at "
                "the counter for a daily fee; it does not specify their age, "
                "licence requirements, or a maximum number."
            )

    return " ".join(parts) if parts else None


def _validate_model_answer(answer: str, hits: list[dict[str, Any]], question: str = "") -> str | None:
    """Reject model answers that add facts, numbers or contradictions.

    Returns the cleaned answer when it is grounded, otherwise None so the
    caller falls back to the exact policy wording.
    """
    if not answer:
        return None
    cleaned = re.sub(r"\s+", " ", answer).strip().strip('"').strip()
    if not cleaned or len(cleaned) > 240:
        return None
    lower = cleaned.lower()
    if re.search(r"[€$£]", cleaned):
        return None
    if "i don't know" in lower or "i do not know" in lower or "not sure" in lower:
        return None

    allowed_numbers: set[str] = set()
    for entry in hits:
        allowed_numbers.update(re.findall(r"\d+", entry["text"]))
    answer_numbers = set(re.findall(r"\d+", cleaned))
    if not answer_numbers.issubset(allowed_numbers):
        return None

    # Every content word must come from the retrieved policy, the question, or
    # the small function-word list. This rejects outside facts and rambling.
    allowed_words = set(FUNCTION_WORDS)
    for entry in hits:
        allowed_words.update(re.findall(r"[a-z]+", entry["text"].lower()))
    allowed_words.update(re.findall(r"[a-z]+", (question or "").lower()))
    answer_words = set(re.findall(r"[a-z]+", lower))
    if any(len(word) >= 2 and word not in allowed_words for word in answer_words):
        return None

    ids = {entry["id"] for entry in hits}
    if "cancellation" in ids and (
        "anytime" in lower or "any time" in lower or "without any cancellation" in lower
    ):
        return None
    if "fuel" in ids and ("same level" in lower or "same fuel level" in lower):
        return None
    if "additional_driver" in ids and re.search(r"\bfree\b", lower):
        return None
    if "deposit" in ids and "debit" in lower and "not" not in lower and "required" not in lower:
        return None
    if "age" in ids and ("depending" in lower or "usually" in lower or "varies" in lower):
        return None

    # A valid paraphrase must retain the core fact it is answering.
    if "age" in ids and "21" not in answer_numbers:
        return None
    if "deposit" in ids and not ("main" in answer_words and "driver" in answer_words):
        return None
    if "cancellation" in ids and "48" not in answer_numbers:
        return None
    if "fuel" in ids and "full" not in answer_words:
        return None
    if "additional_driver" in ids and not ("counter" in answer_words and "fee" in answer_words):
        return None
    return cleaned


def answer_policy(question: str, llm: Any | None = None) -> PolicyAnswer | None:
    """Answer a policy question, or return None if it is outside the policy."""
    hits = retrieve_policy(question)
    if not hits:
        return None

    sources = [
        {"id": entry["id"], "topic": entry["topic"], "text": entry["text"]}
        for entry in hits
    ]

    specific = _specific_policy_answer(question, hits)
    if specific:
        return PolicyAnswer(specific, sources, grounded=True, used_model=False)

    canonical = " ".join(CANONICAL[entry["id"]] for entry in hits)

    model_answer: str | None = None
    if llm is not None:
        policy_text = "\n".join(f"- {entry['text']}" for entry in hits)
        system = SYSTEM_PROMPT.format(policy=policy_text)
        try:
            raw = llm.complete(system, question, max_tokens=32)
        except Exception:
            raw = ""
        model_answer = _validate_model_answer(raw, hits, question)

    if model_answer:
        return PolicyAnswer(model_answer, sources, grounded=True, used_model=True)

    return PolicyAnswer(canonical, sources, grounded=True, used_model=False)
