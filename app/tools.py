"""Booking intent detection, slot extraction and the mock car search tool."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

KNOWN_CITIES: dict[str, str] = {
    "malaga": "Malaga",
    "málaga": "Malaga",
    "madrid": "Madrid",
    "barcelona": "Barcelona",
    "valencia": "Valencia",
    "seville": "Seville",
    "sevilla": "Seville",
    "palma": "Palma",
    "tenerife": "Tenerife",
    "lisbon": "Lisbon",
    "porto": "Porto",
    "london": "London",
    "manchester": "Manchester",
    "edinburgh": "Edinburgh",
    "paris": "Paris",
    "nice": "Nice",
    "rome": "Rome",
    "milan": "Milan",
    "naples": "Naples",
    "dubai": "Dubai",
    "abu dhabi": "Abu Dhabi",
    "doha": "Doha",
    "istanbul": "Istanbul",
    "antalya": "Antalya",
    "athens": "Athens",
    "sharm el sheikh": "Sharm El Sheikh",
    "hurghada": "Hurghada",
    "marrakech": "Marrakech",
    "casablanca": "Casablanca",
    "tirana": "Tirana",
    "amsterdam": "Amsterdam",
    "frankfurt": "Frankfurt",
    "munich": "Munich",
    "vienna": "Vienna",
    "prague": "Prague",
    "budapest": "Budapest",
    "warsaw": "Warsaw",
    "new york": "New York",
    "miami": "Miami",
    "los angeles": "Los Angeles",
    "toronto": "Toronto",
    "vancouver": "Vancouver",
    "sydney": "Sydney",
    "melbourne": "Melbourne",
    "bangkok": "Bangkok",
    "tokyo": "Tokyo",
    "kuala lumpur": "Kuala Lumpur",
}

# Words that look like a place after "in"/"at" but are not a city.
NON_CITY_WORDS = {
    "the", "a", "an", "my", "our", "your", "his", "her", "their", "this", "that",
    "these", "those", "next", "last", "this", "some", "any", "one", "two",
    "today", "tomorrow", "tonight", "morning", "afternoon", "evening", "week",
    "weekend", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "advance", "total",
    "cash", "card", "credit", "debit", "person", "counter", "airport", "city",
    "pickup", "pick-up", "pick", "drop", "dropoff", "drop-off", "return", "time",
    "date", "least", "all", "any",
    "country", "spain", "italy", "france", "portugal", "greece", "turkey", "qatar",
    "uae", "uk", "usa", "united states", "united kingdom", "germany", "netherlands",
    "croatia", "albania", "morocco", "egypt", "mexico", "canada", "australia",
    "japan", "thailand", "malaysia", "ireland", "switzerland", "austria", "poland",
    "czech republic", "hungary", "romania", "bulgaria", "serbia", "montenegro",
    "bosnia", "slovenia", "slovakia", "finland", "sweden", "norway", "denmark",
    "belgium", "luxembourg", "iceland", "cyprus", "malta", "jordan", "oman",
    "bahrain", "kuwait", "saudi arabia", "south africa", "brazil", "argentina",
    "chile", "colombia", "peru", "costa rica", "panama", "jamaica", "barbados",
    "bahamas", "dominican republic", "puerto rico", "curacao", "aruba",
}

MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))
WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

BOOKING_PATTERNS = [
    r"\b(?:book|reserve)\b[^.!?]{0,30}\b(?:car|vehicle|rental)\b",
    r"\b(?:car|vehicle|rental)\b[^.!?]{0,20}\b(?:book|reserve)\b",
    r"\b(?:i\s+(?:want|would\s+like|'d\s+like|need)\s+to|let'?s|please|can\s+you|could\s+you)\s+(?:book|reserve|rent|hire|find|search)\b",
    r"\b(?:i\s+(?:want|need))\s+(?:a\s+|to\s+rent\s+a\s+)?(?:car|vehicle)\b",
    r"\b(?:rent|hire)\s+(?:a\s+|me\s+a\s+)?(?:car|vehicle)\b",
    r"\b(?:find|search\s+for|look\s+for|show\s+me|check\s+(?:availability|prices?)\s+(?:of|for))\s+(?:a\s+|me\s+a\s+)?(?:car|vehicle|rental)\b",
    r"\b(?:start|make|create|open)\s+(?:a\s+)?(?:new\s+)?booking\b",
    r"\b(?:cars?|vehicles?)\s+(?:available|availability)\b",
    r"\b(?:do\s+you\s+have|got)\s+any\s+(?:cars?|vehicles?)\b",
    r"\b(?:car|vehicle)\s+(?:rental|hire)\b",
    r"\bavailability\s+(?:of|for)\s+(?:a\s+)?(?:car|vehicle)\b",
    r"\b(?:check|show)\s+(?:car\s+)?availability\b",
]

EXPLICIT_BOOKING_PATTERNS = [
    r"\b(?:book|reserve)\b",
    r"\b(?:rent|hire)\b",
    r"\b(?:find|search\s+for|look\s+for|show\s+me)\b",
    r"\b(?:check|show)\s+(?:car\s+)?availability\b",
    r"\b(?:i\s+(?:want|need))\s+(?:a\s+)?(?:car|vehicle)\b",
]


def detect_booking_intent(message: str) -> bool:
    text = (message or "").lower()
    return any(re.search(pattern, text) for pattern in BOOKING_PATTERNS)


def has_explicit_booking_verb(message: str) -> bool:
    text = (message or "").lower()
    return any(re.search(pattern, text) for pattern in EXPLICIT_BOOKING_PATTERNS)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _extract_relative_dates(text: str, today: date) -> list[tuple[int, date]]:
    found: list[tuple[int, date]] = []

    for match in re.finditer(r"\btoday\b", text):
        found.append((match.start(), today))
    for match in re.finditer(r"\btomorrow\b", text):
        found.append((match.start(), today + timedelta(days=1)))
    for match in re.finditer(r"\b(?:next|this)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", text):
        target = WEEKDAYS[match.group(1)]
        ahead = (target - today.weekday()) % 7
        if match.group(0).startswith("next"):
            ahead = ahead or 7
        elif ahead == 0:
            ahead = 0
        found.append((match.start(), today + timedelta(days=ahead)))
    for match in re.finditer(r"\bin\s+(\d{1,3})\s+days?\b", text):
        found.append((match.start(), today + timedelta(days=int(match.group(1)))))
    return found


def extract_dates(text: str, today: date | None = None) -> tuple[list[date], int | None]:
    """Extract explicit dates in order and an optional duration in days."""
    today = today or date.today()
    source = (text or "").lower()
    located: list[tuple[int, date]] = []

    combined = re.compile(
        rf"(?P<iso>\b(\d{{4}})-(\d{{1,2}})-(\d{{1,2}})\b)"
        rf"|(?P<dmy>\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_PATTERN})\s+(\d{{4}})\b)"
        rf"|(?P<mdy>\b({MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b)"
        rf"|(?P<slash>\b(\d{{1,2}})/(\d{{1,2}})/(\d{{4}}|\d{{2}})\b)"
        rf"|(?P<dmy_short>\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_PATTERN})\b)"
        rf"|(?P<mdy_short>\b({MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b)",
        re.IGNORECASE,
    )

    for match in combined.finditer(source):
        parsed: date | None = None
        if match.group("iso"):
            parsed = _safe_date(int(match.group(2)), int(match.group(3)), int(match.group(4)))
        elif match.group("dmy"):
            parsed = _safe_date(int(match.group(8)), MONTHS[match.group(7)], int(match.group(6)))
        elif match.group("mdy"):
            parsed = _safe_date(int(match.group(12)), MONTHS[match.group(10)], int(match.group(11)))
        elif match.group("slash"):
            first, second, year = int(match.group(14)), int(match.group(15)), int(match.group(16))
            if year < 100:
                year += 2000
            if first > 12 >= second:
                day, month = first, second
            elif second > 12 >= first:
                month, day = first, second
            else:
                day, month = first, second
            parsed = _safe_date(year, month, day)
        elif match.group("dmy_short"):
            day, month = int(match.group(18)), MONTHS[match.group(19)]
            parsed = _safe_date(today.year, month, day)
            if parsed and parsed < today:
                parsed = _safe_date(today.year + 1, month, day)
        elif match.group("mdy_short"):
            month, day = MONTHS[match.group(21)], int(match.group(22))
            parsed = _safe_date(today.year, month, day)
            if parsed and parsed < today:
                parsed = _safe_date(today.year + 1, month, day)
        if parsed:
            located.append((match.start(), parsed))

    located.extend(_extract_relative_dates(source, today))
    located.sort(key=lambda item: item[0])

    dates: list[date] = []
    for _, value in located:
        if value not in dates:
            dates.append(value)

    duration: int | None = None
    duration_match = re.search(r"\b(?:for\s+)?(\d{1,3})\s*(days?|nights?|weeks?)\b", source)
    if duration_match:
        amount = int(duration_match.group(1))
        unit = duration_match.group(2)
        duration = amount * 7 if unit.startswith("week") else amount
    elif re.search(r"\b(?:for\s+)?(?:a|one)\s+week\b", source):
        duration = 7

    return dates, duration


def extract_city(text: str) -> str | None:
    source = text or ""
    lowered = source.lower()

    best: tuple[int, str] | None = None
    for key, canonical in KNOWN_CITIES.items():
        match = re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", lowered)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), canonical)
    if best:
        return best[1]

    # Capitalised place after a preposition: "in Malaga", "at Malaga Airport".
    for match in re.finditer(
        r"\b(?:in|at|near|from|to)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2})\b", source
    ):
        candidate = match.group(1).strip()
        words = candidate.lower().split()
        if words[0] in NON_CITY_WORDS or any(word in MONTHS or word in WEEKDAYS for word in words):
            continue
        lowered_candidate = candidate.lower()
        for key, canonical in KNOWN_CITIES.items():
            if lowered_candidate == key or lowered_candidate.startswith(key + " "):
                return canonical
        return candidate

    # Lowercase place after a preposition, excluding stop words/countries.
    for match in re.finditer(r"\b(?:in|at|near)\s+([a-z][a-z]+(?:\s+[a-z][a-z]+)?)\b", lowered):
        candidate = match.group(1).strip()
        words = candidate.split()
        if not words or words[0] in NON_CITY_WORDS or candidate in NON_CITY_WORDS:
            continue
        if any(word in MONTHS or word in WEEKDAYS for word in words):
            continue
        for key, canonical in KNOWN_CITIES.items():
            if candidate == key or candidate.startswith(key + " "):
                return canonical
        # Do not treat the whole country as a city; ask for the city instead.
        if candidate in NON_CITY_WORDS:
            continue
        return candidate.title()

    return None


def extract_booking_slots(message: str, today: date | None = None) -> dict[str, Any]:
    today = today or date.today()
    text = message or ""
    dates, duration = extract_dates(text, today)
    city = extract_city(text)

    pickup: date | None = None
    ret: date | None = None
    if len(dates) >= 2:
        pickup, ret = dates[0], dates[1]
    elif len(dates) == 1:
        pickup = dates[0]
        if duration:
            ret = pickup + timedelta(days=duration)
    elif duration:
        # "for 5 days" without a start date: no date can be inferred.
        pickup = None

    return {
        "city": city,
        "pickup_date": pickup.isoformat() if pickup else None,
        "return_date": ret.isoformat() if ret else None,
        "dates_found": [value.isoformat() for value in dates],
        "duration_days": duration,
    }


CITY_DAILY_RATES: dict[str, float] = {
    "malaga": 32.0, "madrid": 38.0, "barcelona": 40.0, "valencia": 34.0,
    "seville": 33.0, "palma": 39.0, "tenerife": 35.0, "lisbon": 34.0,
    "london": 46.0, "paris": 45.0, "rome": 42.0, "milan": 43.0,
    "dubai": 48.0, "doha": 47.0, "istanbul": 36.0, "antalya": 35.0,
    "athens": 34.0, "amsterdam": 47.0, "frankfurt": 46.0, "new york": 62.0,
}
DEFAULT_DAILY_RATE = 38.0

CAR_TEMPLATES = [
    {"model": "Toyota Aygo", "category": "Mini", "transmission": "Manual", "seats": 4, "rate_multiplier": 1.0},
    {"model": "Volkswagen Polo", "category": "Economy", "transmission": "Manual", "seats": 5, "rate_multiplier": 1.18},
    {"model": "Seat Leon", "category": "Compact", "transmission": "Automatic", "seats": 5, "rate_multiplier": 1.42},
]


def search_cars(city: str, pickup_date: str, return_date: str) -> dict[str, Any]:
    """Mock inventory search used as the booking tool.

    The real app would call the supplier/aggregator API here.  This function
    only returns deterministic mock cars and never creates a booking.
    """
    if not city or not str(city).strip():
        raise ValueError("A pick-up city is required.")
    try:
        pickup = date.fromisoformat(str(pickup_date))
        ret = date.fromisoformat(str(return_date))
    except (TypeError, ValueError) as exc:
        raise ValueError("Dates must use YYYY-MM-DD format.") from exc

    if pickup < date.today():
        raise ValueError("The pick-up date cannot be in the past.")
    if ret < pickup:
        raise ValueError("The return date must be on or after the pick-up date.")

    days = max(1, (ret - pickup).days)
    city_key = str(city).strip().lower()
    canonical_city = KNOWN_CITIES.get(city_key, str(city).strip().title())
    base_rate = CITY_DAILY_RATES.get(city_key, DEFAULT_DAILY_RATE)

    cars: list[dict[str, Any]] = []
    for template in CAR_TEMPLATES:
        daily = round(base_rate * template["rate_multiplier"], 2)
        total = round(daily * days, 2)
        cars.append(
            {
                "model": template["model"],
                "category": template["category"],
                "transmission": template["transmission"],
                "seats": template["seats"],
                "price_per_day": daily,
                "total_price": total,
                "currency": "EUR",
                "fuel_policy": "Full to full",
                "deposit_rule": "Credit card in the main driver's name required",
            }
        )

    return {
        "tool": "search_cars",
        "city": canonical_city,
        "pickup_date": pickup.isoformat(),
        "return_date": ret.isoformat(),
        "days": days,
        "currency": "EUR",
        "cars": cars,
        "note": "Mock inventory for this demo; no booking has been created.",
    }


def format_search_result(result: dict[str, Any]) -> str:
    lines = [
        f"I called search_cars(city=\"{result['city']}\", pickup_date=\"{result['pickup_date']}\", "
        f"return_date=\"{result['return_date']}\") and found {len(result['cars'])} mock options "
        f"for {result['days']} day(s):"
    ]
    for car in result["cars"]:
        lines.append(
            f"- {car['model']} ({car['category']}, {car['transmission']}): "
            f"{car['currency']} {car['price_per_day']:.2f}/day, "
            f"{car['currency']} {car['total_price']:.2f} total"
        )
    lines.append("This is a mock search result; no booking was created.")
    return "\n".join(lines)
