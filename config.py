"""Central configuration for the learning crossword engine."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Directories
CACHE_DIR = BASE_DIR / "cache"
LLM_CACHE_DIR = CACHE_DIR / "llm"
NEWS_CACHE_DIR = CACHE_DIR / "news"
LOGS_DIR = BASE_DIR / "logs"
PROMPT_LOG_DIR = LOGS_DIR / "prompts"
PLAYBOOKS_DIR = BASE_DIR / "playbooks"
PUZZLES_DIR = BASE_DIR / "puzzles"

# Gemini API configuration (current Flash / Flash-Lite model IDs per ai.google.dev docs)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
CREATOR_MODEL = os.getenv("CREATOR_MODEL", "gemini-3.8-flash")
PLAYER_MODEL = os.getenv("PLAYER_MODEL", "gemini-3.5-flash-lite")
LEARNER_MODEL = os.getenv("LEARNER_MODEL", CREATOR_MODEL)

# Fixed player parameters (must never change between rounds)
PLAYER_TEMPERATURE = 0.0

# LLM runtime defaults
LLM_MIN_DELAY_SECONDS = float(os.getenv("LLM_MIN_DELAY_SECONDS", "4.0"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "5"))
LLM_BACKOFF_BASE_SECONDS = float(os.getenv("LLM_BACKOFF_BASE_SECONDS", "2.0"))
LLM_MAX_BACKOFF_SECONDS = float(os.getenv("LLM_MAX_BACKOFF_SECONDS", "60.0"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))

# Guardian Open Platform API configuration
GUARDIAN_API_BASE = "https://content.guardianapis.com/search"
GUARDIAN_TIMEOUT_SECONDS = int(os.getenv("GUARDIAN_TIMEOUT_SECONDS", "30"))
ARTICLES_PER_TOPIC = 10
MIN_ARTICLES_PER_TOPIC = 3
MIN_TOTAL_ARTICLES = 15
MIN_ARTICLE_CHARS = 120
MAX_ARTICLE_CHARS = 3500

# Puzzle rules
GRID_SIZE = 9
WORD_COUNT = 8
MIN_WORD_LEN = 3
MAX_WORD_LEN = 9
TARGET_SOLVED_MIN = 5
TARGET_SOLVED_MAX = 6

# Topics and Guardian section mapping (assigned strictly in code)
VALID_TOPICS = ("sports", "entertainment", "current_affairs", "other")
PRIMARY_TOPICS = ("sports", "entertainment", "current_affairs")

TOPIC_QUERIES: dict[str, str] = {
    "sports": "sport|football|cricket",
    "entertainment": "film|music|tv-and-radio|culture",
    "current_affairs": "politics|business|technology|world",
}

SECTION_TO_TOPIC: dict[str, str] = {
    # sports
    "sport": "sports",
    "football": "sports",
    "cricket": "sports",
    # entertainment
    "film": "entertainment",
    "music": "entertainment",
    "tv-and-radio": "entertainment",
    "culture": "entertainment",
    "stage": "entertainment",
    "books": "entertainment",
    "artanddesign": "entertainment",
    "celebrity": "entertainment",
    "games": "entertainment",
    # current affairs
    "politics": "current_affairs",
    "business": "current_affairs",
    "technology": "current_affairs",
    "world": "current_affairs",
    "uk-news": "current_affairs",
    "us-news": "current_affairs",
    "australia-news": "current_affairs",
    "money": "current_affairs",
    "economics": "current_affairs",
    "science": "current_affairs",
    "environment": "current_affairs",
}


def classify_topic(section_id: str | None) -> str:
    """Map a Guardian sectionId to one of the project's canonical topics."""
    if not section_id:
        return "other"
    return SECTION_TO_TOPIC.get(section_id.strip().lower(), "other")


@dataclass(frozen=True)
class PersonaSpec:
    name: str
    full_text_topic: str
    give_up_after: int


PERSONAS: tuple[PersonaSpec, ...] = (
    PersonaSpec(name="sports_fan", full_text_topic="sports", give_up_after=3),
    PersonaSpec(name="entertainment_fan", full_text_topic="entertainment", give_up_after=4),
    PersonaSpec(name="current_affairs_fan", full_text_topic="current_affairs", give_up_after=6),
)

# Configurable date schedules
TRAINING_DATES: tuple[str, ...] = (
    "2026-12-22",
    "2026-12-23",
    "2026-12-24",
    "2026-12-25",
    "2026-12-26",
)

EVAL_DATES: tuple[str, ...] = (
    "2026-12-28",
    "2026-12-29",
    "2026-12-30",
)

FINAL_DATES: tuple[str, ...] = (
    "2026-12-31",
    "2027-01-01",
    "2027-01-02",
)


def validate_news_date(date_str: str, today: date | None = None) -> str:
    """Validate YYYY-MM-DD format and ensure the date is not in the future."""
    if not isinstance(date_str, str):
        raise ValueError(f"Expected date string in YYYY-MM-DD format, got {type(date_str).__name__}.")
    cleaned = date_str.strip()
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid date '{date_str}'. Expected YYYY-MM-DD format.") from exc
    if parsed.isoformat() != cleaned:
        raise ValueError(f"Invalid date '{date_str}'. Expected strict YYYY-MM-DD format.")

    ref_today = today if today is not None else date.today()
    if parsed > ref_today:
        raise ValueError(
            f"Date {cleaned} is in the future (today is {ref_today.isoformat()}). "
            "News can only be fetched for today or earlier dates."
        )
    return cleaned


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from environment without ever printing it."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set it in your .env file (see .env.example)."
        )
    return key


def get_guardian_api_key() -> str:
    """Return GUARDIAN_API_KEY from environment without ever printing it."""
    key = os.getenv("GUARDIAN_API_KEY", "").strip()
    if not key or key == "your_guardian_api_key_here":
        raise RuntimeError(
            "GUARDIAN_API_KEY is missing. Set it in your .env file (see .env.example)."
        )
    return key
