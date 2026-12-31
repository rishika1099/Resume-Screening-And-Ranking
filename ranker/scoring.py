"""Phrase matching, cosine similarity and the hybrid ranking built from them."""

from dataclasses import dataclass, field, replace

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .documents import Requirement, Skill, degree_levels, tokenize
from .entities import education_text, job_text

DEFAULT_THRESHOLD = 85
# One mention earns most of the credit, so repeating a keyword gains little.
MENTION_CREDIT = {0: 0.0, 1: 0.8, 2: 0.9}


@dataclass
class Weights:
    phrase: float = 0.35
    cosine: float = 0.20
    in_job: float = 0.25
    experience: float = 0.10
    degree: float = 0.10


@dataclass
class Result:
    resume_id: int
    counts: dict[str, int]
    phrase: float
    cosine: float
    experience: float | None  # None when the role states no minimum
    score: float
    in_job: float = 0.0
    degree: float | None = None  # None when the role asks for no degree
    job_counts: dict[str, int] = field(default_factory=dict)


def _short_word_matches(word: str, wanted: str) -> bool:
    if len(wanted) <= 2:  # "Go" and "R" are skills, "go" and "r" usually are not
        return word == wanted
    return word.lower() in (wanted.lower(), wanted.lower() + "s")


def count_phrase(words: list[str], phrase: str, threshold: float = DEFAULT_THRESHOLD) -> int:
    """Count approximate occurrences of a phrase in a list of words.

    threshold is the percentage similarity needed. Very short words must match
    exactly, otherwise "Java" and "Scala" would match unrelated words.
    """
    wanted = tokenize(phrase)
    size = len(wanted)
    if not size:
        return 0
    joined = " ".join(wanted).lower()
    exact_limit = 5 if size == 1 else 3
    count = position = 0
    while position <= len(words) - size:
        window = words[position:position + size]
        matched = all(_short_word_matches(w, p) for w, p in zip(window, wanted) if len(p) <= exact_limit)
        if matched and any(len(p) > exact_limit for p in wanted):
            matched = fuzz.ratio(" ".join(window).lower(), joined) >= threshold
        count += matched
        position += size if matched else 1
    return count


def count_skill(words: list[str], skill: str, threshold: float = DEFAULT_THRESHOLD) -> int:
    return sum(count_phrase(words, option, threshold) for option in skill.split("|"))


def phrase_score(counts: dict[str, int], skills: list[Skill]) -> float:
    """Share of the recruiter's total skill score that the resume earns, 0 to 1."""
    total = sum(skill.weight for skill in skills)
    if not total:
        return 0.0
    return sum(s.weight * MENTION_CREDIT.get(counts[s.name], 1.0) for s in skills) / total


def in_job_score(job_counts: dict[str, int], skills: list[Skill]) -> float:
    """Share of the total skill score for skills used in a job or project, 0 to 1."""
    total = sum(skill.weight for skill in skills)
    return sum(s.weight for s in skills if job_counts[s.name]) / total if total else 0.0


def degree_score(education: str, requirement: Requirement, threshold: float = DEFAULT_THRESHOLD) -> float | None:
    """Half for the level and half for the subject. One level short earns half of the level part."""
    if not requirement.min_degree:
        return None
    levels = degree_levels(education)
    if not levels:
        return 0.0
    level = {0: 1.0, 1: 0.5}.get(max(0, requirement.min_degree - max(levels)), 0.0)
    if not requirement.fields:
        return level
    words = tokenize(education)
    return (level + any(count_phrase(words, subject, threshold) for subject in requirement.fields)) / 2


def _terms(text: str) -> list[str]:
    words = [word.lower() for word in tokenize(text)]
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def cosine_scores(requirement_text: str, resume_texts: list[str]) -> list[float]:
    """TF-IDF cosine similarity between the requirement and each resume."""
    if not resume_texts:
        return []
    vectorizer = TfidfVectorizer(analyzer=_terms, sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform([requirement_text, *resume_texts])
    except ValueError:  # nothing but stop words
        return [0.0] * len(resume_texts)
    return linear_kernel(matrix[0:1], matrix[1:])[0].tolist()


def _without_identity(resume: dict) -> str:
    text = resume["text"]
    for value in (resume.get("name"), resume.get("email"), resume.get("phone")):
        if value:
            text = text.replace(value, " ").replace(value.upper(), " ")
    return text


def combine(result: Result, best_cosine: float, weights: Weights) -> float:
    """Weighted average out of 100, leaving out anything the role does not ask for."""
    parts = [(weights.phrase, result.phrase), (weights.cosine, result.cosine / (best_cosine or 1.0)),
             (weights.in_job, result.in_job), (weights.experience, result.experience), (weights.degree, result.degree)]
    parts = [(weight, value) for weight, value in parts if value is not None]
    total = sum(weight for weight, _ in parts)
    return round(100 * sum(weight * value for weight, value in parts) / total, 1) if total else 0.0


def order(results: list[Result], weights: Weights) -> list[Result]:
    """Score and sort. Raw cosines are small, so the closest resume in the pool is scaled to 1."""
    best = max((r.cosine for r in results), default=0.0)
    scored = [replace(r, score=combine(r, best, weights)) for r in results]
    return sorted(scored, key=lambda r: (-r.score, -r.cosine, r.resume_id))


def measure(resumes: list[dict], requirement: Requirement, threshold: float = DEFAULT_THRESHOLD) -> list[Result]:
    """Work out every part of the score for each resume, before weighting.

    Each resume is a dict with id, text and years, plus optional name, email and
    phone, which are removed before comparing documents.
    """
    skills = requirement.skills
    results = []
    for resume, cosine in zip(resumes, cosine_scores(requirement.text, [_without_identity(r) for r in resumes])):
        words, job_words = tokenize(resume["text"]), tokenize(job_text(resume["text"]))
        counts = {s.name: count_skill(words, s.name, threshold) for s in skills}
        job_counts = {s.name: count_skill(job_words, s.name, threshold) for s in skills}
        results.append(Result(
            resume_id=resume["id"], counts=counts, job_counts=job_counts, score=0.0, cosine=cosine,
            phrase=phrase_score(counts, skills), in_job=in_job_score(job_counts, skills),
            experience=min(1.0, resume["years"] / requirement.min_years) if requirement.min_years else None,
            degree=degree_score(education_text(resume["text"]), requirement, threshold),
        ))
    return results


def rank(resumes: list[dict], requirement: Requirement, threshold: float = DEFAULT_THRESHOLD,
         weights: Weights | None = None) -> list[Result]:
    """Score every resume and return them best first."""
    return order(measure(resumes, requirement, threshold), weights or Weights())
