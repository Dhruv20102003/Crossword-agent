"""Crossword creator agent: generates, verifies, labels, filters, and assembles puzzles."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import config
import grid as grid_mod
import llm
import news

CANDIDATE_ANSWER_RE = re.compile(r"^[A-Z]{3,9}$")

CANDIDATE_GEN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["candidates"],
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["answer", "clue", "article_id", "topic", "supporting_sentence"],
                "properties": {
                    "answer": {"type": "string"},
                    "clue": {"type": "string"},
                    "article_id": {"type": "string"},
                    "topic": {"type": "string", "enum": ["sports", "entertainment", "current_affairs", "other"]},
                    "supporting_sentence": {"type": "string"},
                },
            },
        }
    },
}

QUALITY_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["reviews"],
    "properties": {
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "index",
                    "factual",
                    "unambiguous",
                    "enjoyable",
                    "dull_answer",
                    "vague_clue",
                    "obscure_person",
                    "obscure_name",
                    "confusable_clue_word",
                    "quality_score",
                    "reason",
                ],
                "properties": {
                    "index": {"type": "integer"},
                    "factual": {"type": "boolean"},
                    "unambiguous": {"type": "boolean"},
                    "enjoyable": {"type": "boolean"},
                    "dull_answer": {"type": "boolean"},
                    "vague_clue": {"type": "boolean"},
                    "obscure_person": {"type": "boolean"},
                    "obscure_name": {"type": "boolean"},
                    "confusable_clue_word": {"type": "boolean"},
                    "quality_score": {"type": "integer", "minimum": 1, "maximum": 5},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


DEFAULT_MIN_PER_TOPIC: dict[str, int] = {t: 2 for t in config.PRIMARY_TOPICS}


class CreatorError(RuntimeError):
    """Raised when the creator cannot build a valid puzzle within retry limits."""


def default_playbook() -> dict[str, Any]:
    """Plain, reasonable starting playbook (used if no playbook file is passed)."""
    return {
        "version": 1,
        "hb_by_topic": {
            "sports": {"H": 2, "B": 1},
            "entertainment": {"H": 2, "B": 1},
            "current_affairs": {"H": 1, "B": 1},
        },
        "clue_directness": "balanced",
        "lessons": [
            "Write concise, natural crossword clues grounded directly in the day's news.",
            "Favor well-known names, places, and concepts over obscure jargon.",
            "Include clear topic cues so an informed reader can reason toward the answer.",
        ],
        "good_examples": [],
        "bad_examples": [],
    }


def _normalize_text(text: str) -> str:
    """Normalize quotes, dashes, and whitespace for exact substring verification."""
    t = text.replace("\u2018", "'").replace("\u2019", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower()


def _whole_word_present(word: str, text: str) -> bool:
    """Check whether uppercase word appears as a standalone word (case-insensitive) in text."""
    pattern = rf"(?<![a-z]){re.escape(word.lower())}(?![a-z])"
    return re.search(pattern, text.lower()) is not None


def clue_contains_answer(clue: str, answer: str) -> bool:
    """Return True if the clue leaks its answer under check_puzzle.py's exact rule."""
    low_ans = re.sub(r"[^a-z]", "", answer.strip().lower())
    if not low_ans:
        return True
    # Matches check_puzzle.py: answer.lower() in re.sub(r"[^a-z]", "", clue.lower())
    letters_only_clue = re.sub(r"[^a-z]", "", clue.lower())
    return low_ans in letters_only_clue


def label_hb(answer: str, article: news.Article) -> str:
    """Label 'H' ONLY if answer appears in the headline of its OWN source article, else 'B'."""
    if _whole_word_present(answer, article.title):
        return "H"
    return "B"


def playbook_to_target_mix(playbook: dict[str, Any] | None) -> grid_mod.TargetMix:
    """Convert playbook's hb_by_topic into a grid.TargetMix."""
    pb = playbook or default_playbook()
    hb_raw = pb.get("hb_by_topic") or {}
    hb_by_topic: dict[str, dict[str, int]] = {}
    topic_counts: dict[str, int] = {}
    for topic, counts in hb_raw.items():
        h = int(counts.get("H", 0))
        b = int(counts.get("B", 0))
        hb_by_topic[topic] = {"H": h, "B": b}
        topic_counts[topic] = h + b
    return grid_mod.TargetMix(topic_counts=topic_counts, hb_by_topic=hb_by_topic)


@dataclass(frozen=True)
class VerifiedCandidate:
    answer: str
    clue: str
    article_id: str
    topic: str
    hb_label: str
    supporting_sentence: str
    source: dict[str, str]
    quality_score: float = 3.0
    review_reason: str = ""

    def to_grid_candidate(self) -> grid_mod.CandidateWord:
        return grid_mod.CandidateWord(
            answer=self.answer,
            clue=self.clue,
            topic=self.topic,
            hb_label=self.hb_label,
            source=dict(self.source),
            article_id=self.article_id,
            quality_score=self.quality_score,
        )


@dataclass
class CreatedPuzzle:
    puzzle_id: str
    news_date: str
    solution: grid_mod.GridSolution
    puzzle_dict: dict[str, Any]
    word_meta: dict[str, dict[str, str]]
    stats: dict[str, Any] = field(default_factory=dict)


def verify_candidate_in_code(
    raw: dict[str, Any],
    articles_by_id: dict[str, news.Article],
    daily_news: news.DailyNews | None = None,
) -> tuple[VerifiedCandidate | None, str | None]:
    """Validate format, article grounding, and clue leakage in code. Returns (candidate, reject_reason)."""
    raw_answer = str(raw.get("answer") or "").strip().upper()
    clue = str(raw.get("clue") or "").strip()
    article_id = str(raw.get("article_id") or "").strip()
    sentence = str(raw.get("supporting_sentence") or "").strip()

    if not CANDIDATE_ANSWER_RE.match(raw_answer):
        return None, "invalid_answer_format"
    if len(clue) < 8:
        return None, "invalid_clue_format"
    if len(sentence) < 12:
        return None, "invalid_sentence_format"
    if article_id not in articles_by_id:
        return None, "unknown_article_id"

    if clue_contains_answer(clue, raw_answer):
        return None, "clue_contains_answer"

    article = articles_by_id[article_id]
    norm_full = _normalize_text(f"{article.title} {article.body_text}")
    norm_sentence = _normalize_text(sentence)

    if norm_sentence not in norm_full:
        return None, "sentence_not_in_article"
    if not _whole_word_present(raw_answer, f"{article.title} {article.body_text}"):
        return None, "answer_not_in_article"

    hb = label_hb(raw_answer, article)
    cand = VerifiedCandidate(
        answer=raw_answer,
        clue=clue,
        article_id=article.id,
        topic=article.topic,  # Always trust Guardian section-derived topic in code
        hb_label=hb,
        supporting_sentence=sentence,
        source={
            "title": article.title,
            "url": article.url,
            "published_date": article.published_date,
        },
    )
    return cand, None


def _build_generation_prompt(
    daily_news: news.DailyNews,
    playbook: dict[str, Any],
    *,
    num_candidates: int,
    exclude_answers: set[str],
    used_article_ids: set[str],
    attempt: int,
    focus_topics: list[str] | None = None,
    focus_hb: str | None = None,
    body_deficit_by_topic: dict[str, int] | None = None,
) -> str:
    hb_by_topic = playbook.get("hb_by_topic", {})
    directness = playbook.get("clue_directness", "balanced")
    lessons = playbook.get("lessons", [])[:8]
    good_ex = playbook.get("good_examples", [])[:5]
    bad_ex = playbook.get("bad_examples", [])[:5]

    lines = [
        f"You are a crossword creator turning news published on {daily_news.news_date} into candidate clues.",
        f"Generate about {num_candidates} candidate crossword entries across these articles.",
        "",
        "Strict rules:",
        "- answer: ONE word, uppercase A-Z letters ONLY, length 3 to 9 letters (no spaces, hyphens, digits, or apostrophes).",
        "- answer must appear as a standalone word in the cited article's headline or body text.",
        "- supporting_sentence: copy an EXACT verbatim sentence (or contiguous excerpt) from that article that supports the clue.",
        "- clue: concise, fair, factual, specific (never vague), and NEVER contains the answer (even across word boundaries or punctuation).",
        "- For body-only (B) entries (answers that do NOT appear in their own source article's headline), the clue MUST depend on a specific detail found ONLY in the article body and must NOT be solvable from the headline or general knowledge alone.",
        "- Avoid generic words (e.g. WORLD, TEAM, GAME, SHOW, PLAN, NEWS, YEAR), vague clues, and clues or answers depending on obscure people.",
        "- Skip any story about abuse, violent crime, suicide, or tragic deaths.",
        "- Spread candidates across as many DIFFERENT articles and topics as possible.",
        f"- Target clue directness: {directness}.",
    ]
    if focus_hb == "B":
        deficit_str = f" Deficits by topic: {body_deficit_by_topic}." if body_deficit_by_topic else ""
        lines.append(
            "- TARGETED BODY-ONLY (B) RETRY: Generate ONLY body-only (B) candidates whose answer "
            "does NOT appear anywhere in its own article's headline! Pick concrete, well-known "
            "words/entities mentioned in the body text with a clear body-specific clue." + deficit_str
        )
    if focus_topics:
        lines.append(
            f"- TARGETED RETRY: Focus specifically on missing/short topic(s): {', '.join(focus_topics)}. "
            + (
                "Generate body-only (B) candidates from distinct articles in these topics."
                if focus_hb == "B"
                else "Include BOTH headline (H) and body-only (B) options from distinct articles in these topics."
            )
        )
    if hb_by_topic:
        lines.append(f"- Target final 8-word mix (H=in its own source headline, B=body only): {hb_by_topic}")
    if lessons:
        lines.append("- Lessons from previous rounds:")
        for lesson in lessons:
            lines.append(f"  * {lesson}")
    if good_ex:
        lines.append("- Good clue examples:")
        for ex in good_ex:
            lines.append(f"  * {ex}")
    if bad_ex:
        lines.append("- Bad clue examples (avoid these patterns):")
        for ex in bad_ex:
            lines.append(f"  * {ex}")
    if exclude_answers:
        sorted_ex = ", ".join(sorted(exclude_answers)[:80])
        lines.append(f"- Do NOT repeat these already-tried answers: {sorted_ex}")
    if used_article_ids:
        sorted_used = ", ".join(sorted(used_article_ids))
        lines.append(f"- Prioritize articles NOT already used: avoid {sorted_used} if other articles remain.")
    if attempt > 0:
        lines.append(f"- Retry batch #{attempt + 1}: pick varied lengths (3-8 letters) with common letters (E, A, R, I, O, T, N, S) so words cross easily.")

    selected_articles = (
        [a for a in daily_news.articles if a.topic in focus_topics]
        if focus_topics
        else list(daily_news.articles)
    )
    if not selected_articles:
        selected_articles = list(daily_news.articles)

    lines.append("")
    lines.append("Articles:")
    for art in selected_articles:
        lines.append(f"[{art.id}] topic={art.topic} | headline: {art.title}")
        lines.append(f"Body: {art.body_text}")
        lines.append("")

    return "\n".join(lines).strip()


def _build_review_prompt(candidates: list[VerifiedCandidate]) -> str:
    lines = [
        "Review each candidate crossword clue strictly for quality and fairness.",
        "For every candidate index, return:",
        "- factual: true ONLY if the clue is accurately supported by supporting_sentence.",
        "- unambiguous: true ONLY if a knowledgeable reader can reasonably pinpoint this exact answer from the clue.",
        "- enjoyable: true if the clue reads like a good, crisp crossword clue (not awkward or robotic). For level=B (body-only) candidates, also set enjoyable=false if the clue can be solved from the article headline or general knowledge alone without reading the article body detail.",
        "- dull_answer: true if the answer is generic/broad/boring filler (e.g., WORLD, TEAM, GAME, SHOW, PLAN, NEWS, YEAR, SAID, MORE, VERY, ALSO, PEOPLE).",
        "- vague_clue: true if the clue is vague, overly broad, or lacks a specific defining detail tying it to the exact answer.",
        "- obscure_person: true if the answer OR the clue depends on an obscure person, minor athlete, local official, or non-household name.",
        "- obscure_name: true if the answer is an overly obscure place, niche organization, or jargon name.",
        "- confusable_clue_word: true if another name or word inside the clue itself looks like a plausible alternative answer to the clue (especially one with the same letter length, e.g. a sibling's first name when clueing a relationship, or a synonym/co-star/venue name that competes with the answer).",
        "- quality_score: integer 1 (poor) to 5 (excellent).",
        "- reason: brief one-sentence justification.",
        "",
        "Candidates:",
    ]
    for idx, c in enumerate(candidates):
        headline = c.source.get("title", "")
        lines.append(
            f"[{idx}] answer={c.answer} ({len(c.answer)}) | topic={c.topic} | level={c.hb_label} "
            f"| headline: {headline} | clue: {c.clue} | support: {c.supporting_sentence}"
        )
    return "\n".join(lines)


def _bump_drop(
    drop_reasons_by_hb: dict[str, dict[str, int]],
    hb_label: str,
    reason: str,
) -> None:
    bucket = drop_reasons_by_hb.setdefault(hb_label, {})
    bucket[reason] = bucket.get(reason, 0) + 1


def _review_failure_reasons(rev: dict[str, Any] | None) -> list[str]:
    if rev is None:
        return ["missing_review"]
    reasons: list[str] = []
    if not bool(rev["factual"]):
        reasons.append("not_factual")
    if not bool(rev["unambiguous"]):
        reasons.append("ambiguous")
    if not bool(rev["enjoyable"]):
        reasons.append("not_enjoyable")
    if bool(rev["dull_answer"]):
        reasons.append("dull_answer")
    if bool(rev.get("vague_clue", False)):
        reasons.append("vague_clue")
    if bool(rev.get("obscure_person", False)):
        reasons.append("obscure_person")
    if bool(rev["obscure_name"]):
        reasons.append("obscure_name")
    if bool(rev.get("confusable_clue_word", False)):
        reasons.append("confusable_clue_word")
    if int(rev["quality_score"]) < 3:
        reasons.append("low_quality_score")
    return reasons


def review_candidates_with_llm(
    candidates: list[VerifiedCandidate],
    llm_client: llm.LLMClient,
    *,
    model: str | None = None,
    repeat: int = 0,
    drop_reasons_by_hb: dict[str, dict[str, int]] | None = None,
    dropped_log: list[dict[str, Any]] | None = None,
) -> tuple[list[VerifiedCandidate], int]:
    """Run ONE LLM quality check across all verified candidates."""
    if not candidates:
        return [], 0

    resolved_model = model or config.CREATOR_MODEL
    prompt = _build_review_prompt(candidates)
    resp = llm_client.generate_json(
        model=resolved_model,
        prompt=prompt,
        schema=QUALITY_CHECK_SCHEMA,
        temperature=0.0,
        repeat=repeat,
        log_tag="creator_review",
    )

    reviews_by_idx: dict[int, dict[str, Any]] = {}
    for item in resp.get("reviews", []):
        reviews_by_idx[int(item["index"])] = item

    kept: list[VerifiedCandidate] = []
    dropped = 0
    for idx, cand in enumerate(candidates):
        rev = reviews_by_idx.get(idx)
        fail_reasons = _review_failure_reasons(rev)
        if fail_reasons:
            dropped += 1
            if drop_reasons_by_hb is not None:
                for r in fail_reasons:
                    _bump_drop(drop_reasons_by_hb, cand.hb_label, r)
            if dropped_log is not None:
                dropped_log.append(
                    {
                        "answer": cand.answer,
                        "topic": cand.topic,
                        "hb_label": cand.hb_label,
                        "article_id": cand.article_id,
                        "stage": "quality_review",
                        "reasons": fail_reasons,
                        "detail": str((rev or {}).get("reason", "")).strip(),
                    }
                )
            continue
        assert rev is not None
        kept.append(
            VerifiedCandidate(
                answer=cand.answer,
                clue=cand.clue,
                article_id=cand.article_id,
                topic=cand.topic,
                hb_label=cand.hb_label,
                supporting_sentence=cand.supporting_sentence,
                source=cand.source,
                quality_score=float(rev["quality_score"]),
                review_reason=str(rev.get("reason", "")).strip(),
            )
        )
    return kept, dropped


def dedupe_same_story(
    candidates: list[VerifiedCandidate],
    *,
    drop_reasons_by_hb: dict[str, dict[str, int]] | None = None,
    dropped_log: list[dict[str, Any]] | None = None,
) -> tuple[list[VerifiedCandidate], int]:
    """Keep at most one word per article_id (highest quality_score wins)."""
    ordered = sorted(candidates, key=lambda c: (-c.quality_score, -len(c.answer), c.answer))
    seen_articles: set[str] = set()
    seen_answers: set[str] = set()
    kept: list[VerifiedCandidate] = []
    dropped = 0
    for c in ordered:
        if c.answer in seen_answers:
            dropped += 1
            if drop_reasons_by_hb is not None:
                _bump_drop(drop_reasons_by_hb, c.hb_label, "duplicate_answer")
            if dropped_log is not None:
                dropped_log.append(
                    {
                        "answer": c.answer,
                        "topic": c.topic,
                        "hb_label": c.hb_label,
                        "article_id": c.article_id,
                        "stage": "dedupe",
                        "reasons": ["duplicate_answer"],
                    }
                )
            continue
        if c.article_id in seen_articles:
            dropped += 1
            if drop_reasons_by_hb is not None:
                _bump_drop(drop_reasons_by_hb, c.hb_label, "same_story")
            if dropped_log is not None:
                dropped_log.append(
                    {
                        "answer": c.answer,
                        "topic": c.topic,
                        "hb_label": c.hb_label,
                        "article_id": c.article_id,
                        "stage": "dedupe",
                        "reasons": ["same_story"],
                    }
                )
            continue
        seen_answers.add(c.answer)
        seen_articles.add(c.article_id)
        kept.append(c)
    return kept, dropped


def build_mix_summary(
    target_mix: grid_mod.TargetMix,
    solution: grid_mod.GridSolution,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (target_mix_dict, actual_mix_dict) with per-topic H/B and totals."""
    target_hb_by_topic = {
        t: {
            "H": int(target_mix.hb_by_topic.get(t, {}).get("H", 0)),
            "B": int(target_mix.hb_by_topic.get(t, {}).get("B", 0)),
        }
        for t in config.PRIMARY_TOPICS
    }
    target_dict = {
        "hb_by_topic": target_hb_by_topic,
        "topic_counts": {t: target_hb_by_topic[t]["H"] + target_hb_by_topic[t]["B"] for t in config.PRIMARY_TOPICS},
        "hb_totals": {
            "H": sum(v["H"] for v in target_hb_by_topic.values()),
            "B": sum(v["B"] for v in target_hb_by_topic.values()),
        },
    }

    actual_hb_by_topic = {t: {"H": 0, "B": 0} for t in config.PRIMARY_TOPICS}
    for w in solution.words:
        bucket = actual_hb_by_topic.setdefault(w.topic, {"H": 0, "B": 0})
        bucket[w.hb_label] = bucket.get(w.hb_label, 0) + 1
    actual_dict = {
        "hb_by_topic": actual_hb_by_topic,
        "topic_counts": {t: sum(actual_hb_by_topic[t].values()) for t in actual_hb_by_topic},
        "hb_totals": {
            "H": sum(v["H"] for v in actual_hb_by_topic.values()),
            "B": sum(v["B"] for v in actual_hb_by_topic.values()),
        },
    }
    return target_dict, actual_dict


def _pool_hb_counts(pool: list[VerifiedCandidate]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {t: {"H": 0, "B": 0} for t in config.PRIMARY_TOPICS}
    for c in pool:
        if c.topic in counts:
            counts[c.topic][c.hb_label] = counts[c.topic].get(c.hb_label, 0) + 1
    return counts


def _body_deficits(
    pool: list[VerifiedCandidate],
    target_mix: grid_mod.TargetMix,
) -> dict[str, int]:
    hb_counts = _pool_hb_counts(pool)
    deficits: dict[str, int] = {}
    for t in config.PRIMARY_TOPICS:
        need_b = int(target_mix.hb_by_topic.get(t, {}).get("B", 0))
        have_b = hb_counts[t]["B"]
        if have_b < need_b:
            deficits[t] = need_b - have_b
    return deficits


def _missing_topics_for_target(
    pool: list[VerifiedCandidate],
    target_mix: grid_mod.TargetMix,
    min_per_topic: dict[str, int],
) -> tuple[list[str], str | None, dict[str, int]]:
    """Identify topics lacking surviving candidates or H/B mix.

    Returns (focus_topics, focus_hb_or_none, body_deficits).
    """
    hb_counts = _pool_hb_counts(pool)
    counts_by_topic = {t: hb_counts[t]["H"] + hb_counts[t]["B"] for t in config.PRIMARY_TOPICS}
    b_deficits = _body_deficits(pool, target_mix)

    # Prioritize B deficit explicitly when playbook needs more body-only words
    if b_deficits:
        return list(b_deficits.keys()), "B", b_deficits

    missing: list[str] = []
    for t in config.PRIMARY_TOPICS:
        needed = max(min_per_topic.get(t, 0), target_mix.topic_counts.get(t, 0))
        if counts_by_topic[t] < needed:
            missing.append(t)
            continue
        exp_hb = target_mix.hb_by_topic.get(t, {})
        if hb_counts[t].get("H", 0) < exp_hb.get("H", 0):
            missing.append(t)

    if not missing:
        thinnest = sorted(config.PRIMARY_TOPICS, key=lambda t: counts_by_topic[t])
        return thinnest[:2], None, {}
    return missing, None, {}


def create_puzzle(
    daily_news: news.DailyNews,
    llm_client: llm.LLMClient,
    *,
    puzzle_id: str,
    playbook: dict[str, Any] | None = None,
    num_candidates: int = 30,
    max_retries: int = 4,
    min_per_topic: dict[str, int] | None = None,
    model: str | None = None,
    repeat: int = 0,
    grid_max_nodes: int = 40_000,
    grid_max_seconds: float = 4.0,
) -> CreatedPuzzle:
    """Create a validated 9x9, 8-word crossword puzzle from one day's news."""
    pb = playbook or default_playbook()
    target_mix = playbook_to_target_mix(pb)
    effective_min = dict(min_per_topic) if min_per_topic is not None else dict(DEFAULT_MIN_PER_TOPIC)
    articles_by_id = daily_news.by_id()
    resolved_model = model or config.CREATOR_MODEL

    rejection_counts: dict[str, int] = {}
    drop_reasons_by_hb: dict[str, dict[str, int]] = {"H": {}, "B": {}}
    dropped_log: list[dict[str, Any]] = []
    tried_answers: set[str] = set()
    pool_by_article: dict[str, VerifiedCandidate] = {}
    seen_pool_answers: set[str] = set()

    total_generated = 0
    total_quality_dropped = 0
    total_same_story_dropped = 0
    total_duplicate_dropped = 0
    focus_topics: list[str] | None = None
    focus_hb: str | None = None
    b_deficits: dict[str, int] = {}
    targeted_retries = 0

    for attempt in range(max_retries + 1):
        if focus_hb == "B":
            batch_size = max(16, 8 * len(focus_topics or []))
        elif focus_topics:
            batch_size = max(14, 8 * len(focus_topics))
        else:
            batch_size = num_candidates

        prompt = _build_generation_prompt(
            daily_news,
            pb,
            num_candidates=batch_size,
            exclude_answers=tried_answers,
            used_article_ids=set(pool_by_article.keys()),
            attempt=attempt,
            focus_topics=focus_topics,
            focus_hb=focus_hb,
            body_deficit_by_topic=b_deficits,
        )
        gen_resp = llm_client.generate_json(
            model=resolved_model,
            prompt=prompt,
            schema=CANDIDATE_GEN_SCHEMA,
            temperature=0.4 if attempt > 0 else 0.2,
            repeat=repeat * 10 + attempt,
            log_tag="creator_generate",
        )
        raw_list = gen_resp.get("candidates", [])
        total_generated += len(raw_list)

        # Verify in code + drop duplicates within batch
        verified_batch: list[VerifiedCandidate] = []
        batch_answers: set[str] = set()
        for raw in raw_list:
            raw_ans = str(raw.get("answer") or "").strip().upper()
            raw_art_id = str(raw.get("article_id") or "").strip()
            if raw_ans:
                tried_answers.add(raw_ans)
            cand, reason = verify_candidate_in_code(raw, articles_by_id, daily_news)
            if cand is None:
                key = reason or "invalid"
                rejection_counts[key] = rejection_counts.get(key, 0) + 1
                hb_guess = (
                    label_hb(raw_ans, articles_by_id[raw_art_id])
                    if raw_art_id in articles_by_id and raw_ans
                    else "unknown"
                )
                _bump_drop(drop_reasons_by_hb, hb_guess, key)
                dropped_log.append(
                    {
                        "answer": raw_ans,
                        "topic": str(raw.get("topic") or ""),
                        "hb_label": hb_guess,
                        "article_id": raw_art_id,
                        "stage": "code_verify",
                        "reasons": [key],
                    }
                )
                continue
            if cand.answer in batch_answers or cand.answer in seen_pool_answers:
                total_duplicate_dropped += 1
                _bump_drop(drop_reasons_by_hb, cand.hb_label, "duplicate_answer")
                dropped_log.append(
                    {
                        "answer": cand.answer,
                        "topic": cand.topic,
                        "hb_label": cand.hb_label,
                        "article_id": cand.article_id,
                        "stage": "dedupe",
                        "reasons": ["duplicate_answer"],
                    }
                )
                continue
            batch_answers.add(cand.answer)
            verified_batch.append(cand)

        # One LLM quality check for the verified batch
        quality_kept, q_dropped = review_candidates_with_llm(
            verified_batch,
            llm_client,
            model=resolved_model,
            repeat=repeat * 10 + attempt,
            drop_reasons_by_hb=drop_reasons_by_hb,
            dropped_log=dropped_log,
        )
        total_quality_dropped += q_dropped

        # Dedupe same story (keep highest quality per article_id across all attempts)
        deduped_batch, s_dropped = dedupe_same_story(
            quality_kept,
            drop_reasons_by_hb=drop_reasons_by_hb,
            dropped_log=dropped_log,
        )
        total_same_story_dropped += s_dropped

        for cand in deduped_batch:
            prev = pool_by_article.get(cand.article_id)
            if prev is None:
                pool_by_article[cand.article_id] = cand
                seen_pool_answers.add(cand.answer)
            elif cand.hb_label == "B" and prev.hb_label == "H" and _body_deficits(list(pool_by_article.values()), target_mix).get(cand.topic, 0) > 0:
                # Prefer a needed B candidate over an excess H candidate from the same article
                seen_pool_answers.discard(prev.answer)
                pool_by_article[cand.article_id] = cand
                seen_pool_answers.add(cand.answer)
                total_same_story_dropped += 1
                _bump_drop(drop_reasons_by_hb, prev.hb_label, "replaced_by_needed_B")
            elif cand.quality_score > prev.quality_score and not (
                prev.hb_label == "B" and cand.hb_label == "H" and target_mix.hb_by_topic.get(cand.topic, {}).get("B", 0) > 0
            ):
                seen_pool_answers.discard(prev.answer)
                pool_by_article[cand.article_id] = cand
                seen_pool_answers.add(cand.answer)
                total_same_story_dropped += 1
                _bump_drop(drop_reasons_by_hb, prev.hb_label, "same_story")
            else:
                total_same_story_dropped += 1
                _bump_drop(drop_reasons_by_hb, cand.hb_label, "same_story")

        pool_list = list(pool_by_article.values())
        grid_candidates = [c.to_grid_candidate() for c in pool_list]

        # Always try strict target mix first; only allow relaxed mix (still enforcing min_per_topic)
        # on the final attempt AFTER generating enough candidates for missing topics and B targets.
        solution = grid_mod.build_grid(
            grid_candidates,
            target_mix=target_mix,
            min_per_topic=effective_min,
            allow_relaxed=False,
            max_nodes=grid_max_nodes,
            max_seconds=grid_max_seconds,
        )
        if solution is None and attempt < max_retries:
            focus_topics, focus_hb, b_deficits = _missing_topics_for_target(
                pool_list, target_mix, effective_min
            )
            targeted_retries += 1
            continue
        if solution is None:
            solution = grid_mod.build_grid(
                grid_candidates,
                target_mix=target_mix,
                min_per_topic=effective_min,
                allow_relaxed=True,
                max_nodes=grid_max_nodes,
                max_seconds=grid_max_seconds,
            )

        if solution is not None:
            cand_by_answer = {c.answer: c for c in pool_list}
            word_meta = {
                w.id: {
                    "hb_label": cand_by_answer[w.answer].hb_label,
                    "topic": w.topic,
                    "article_id": cand_by_answer[w.answer].article_id,
                    "supporting_sentence": cand_by_answer[w.answer].supporting_sentence,
                }
                for w in solution.words
            }
            puzzle_dict = solution.to_puzzle_dict(
                puzzle_id=puzzle_id,
                news_date=daily_news.news_date,
                plays=[],
            )
            target_mix_dict, actual_mix_dict = build_mix_summary(target_mix, solution)
            stats = {
                "attempts": attempt + 1,
                "targeted_retries": targeted_retries,
                "candidates_generated": total_generated,
                "rejected_in_code": rejection_counts,
                "duplicate_answers_dropped": total_duplicate_dropped,
                "quality_dropped": total_quality_dropped,
                "same_story_dropped": total_same_story_dropped,
                "drop_reasons_by_hb": drop_reasons_by_hb,
                "dropped_candidates_sample": dropped_log[:100],
                "surviving_pool_size": len(pool_by_article),
                "surviving_hb_by_topic": _pool_hb_counts(pool_list),
                "target_mix": target_mix_dict,
                "actual_mix": actual_mix_dict,
                "topic_counts": solution.topic_counts(),
                "hb_counts": solution.hb_counts(),
                "mix_penalty": solution.mix_penalty,
                "relaxed_mix": solution.relaxed_mix,
                "intersections": solution.intersections,
            }
            return CreatedPuzzle(
                puzzle_id=puzzle_id,
                news_date=daily_news.news_date,
                solution=solution,
                puzzle_dict=puzzle_dict,
                word_meta=word_meta,
                stats=stats,
            )

    raise CreatorError(
        f"Failed to construct a valid 8-word crossword for {daily_news.news_date} "
        f"after {max_retries + 1} attempts (surviving pool={len(pool_by_article)}, "
        f"surviving_hb_by_topic={_pool_hb_counts(list(pool_by_article.values()))}, "
        f"generated={total_generated}, drop_reasons_by_hb={drop_reasons_by_hb})."
    )
