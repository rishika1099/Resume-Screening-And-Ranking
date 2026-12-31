"""Named entity recognition for resumes.

spaCy finds organisations (and people, as a fallback for the name). Rules handle
the things that have a fixed shape: email, phone, degrees and employment dates.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

import spacy

from .documents import DEGREE

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<!\w)\+?\(?\d[\d\s().-]{8,16}\d(?!\w)")
HEADING = re.compile(
    r"^(?:(?:work|professional|relevant)\s+)?"
    r"(experience|employment(?: history)?|education|projects?|(?:technical )?skills|summary|objective|"
    r"certifications?|achievements|publications|interests)\s*:?$",
    re.IGNORECASE,
)
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
MONTH = r"(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?"
YEAR = r"((?:19|20)\d{2})"
DATE_RANGE = re.compile(
    rf"{MONTH}{YEAR}\s*(?:-|\u2013|\u2014|to)\s*(?:{MONTH}{YEAR}|(present|current|now))", re.IGNORECASE)
STATED_YEARS = re.compile(r"(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:\w+\s+)?experience", re.IGNORECASE)
ORG_WORD = re.compile(
    r"\b(?:Inc|Ltd|LLC|Corp|Corporation|Company|Group|Labs|Technologies|Systems|Bank|University|College|Institute|School)\b")
JOB_TITLE = re.compile(
    r"\b(?:Engineer|Developer|Analyst|Scientist|Manager|Associate|Intern|Lead|Director|Consultant|Designer|Marketer|"
    r"Assistant|Specialist|Architect|Administrator)$", re.IGNORECASE)
NOT_A_NAME = {"resume", "curriculum", "vitae", "cv", "profile"}


@dataclass
class Entities:
    name: str = ""
    email: str = ""
    phone: str = ""
    organisations: list[str] = field(default_factory=list)
    degrees: list[str] = field(default_factory=list)
    years: float = 0.0


@lru_cache(maxsize=1)
def _nlp():
    return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "attribute_ruler", "tagger"])


def split_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in filter(None, (raw.strip() for raw in text.splitlines())):
        heading = HEADING.match(line)
        if heading:
            current = heading[1].lower()
            current = "experience" if current.startswith("employment") else current
            sections.setdefault(current, [])
        else:
            sections[current].append(line)
    return sections


def job_text(text: str) -> str:
    """The parts of a resume that describe work done, rather than claims about it."""
    sections = split_sections(text)
    return "\n".join(line for name in ("experience", "project", "projects") for line in sections.get(name, []))


def education_text(text: str) -> str:
    sections = split_sections(text)
    return "\n".join(sections["education"]) if "education" in sections else text


def years_of_experience(text: str, today: date | None = None) -> float:
    """Total time employed. Overlapping jobs are counted once and education is ignored."""
    today = today or date.today()
    sections = split_sections(text)
    if "experience" in sections:
        lines = sections["experience"]
    else:
        lines = [line for name, body in sections.items() if name != "education" for line in body]

    spans = []
    for match in DATE_RANGE.finditer("\n".join(lines)):
        start_month, start_year, end_month, end_year, ongoing = match.groups()
        start = int(start_year) * 12 + (MONTHS[start_month.lower()] - 1 if start_month else 0)
        if ongoing:
            end = today.year * 12 + today.month
        else:  # a named end month is worked in full; a bare year means its start
            end = int(end_year) * 12 + (MONTHS[end_month.lower()] if end_month else 0)
        if end > start:
            spans.append((start, end))

    if not spans:
        stated = STATED_YEARS.search(text)
        return float(stated[1]) if stated else 0.0

    months, covered_to = 0, 0
    for start, end in sorted(spans):
        months += max(0, end - max(start, covered_to))
        covered_to = max(covered_to, end)
    return round(months / 12, 1)


def find_name(text: str, filename: str = "") -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:3]:
        words = line.split()
        looks_like_name = 2 <= len(words) <= 4 and all(
            word[0].isupper() and re.fullmatch(r"[^\W\d_][\w.'-]*", word) for word in words)
        if looks_like_name and not NOT_A_NAME & {word.lower() for word in words}:
            return line.title() if line.isupper() else line
    for entity in _nlp()("\n".join(lines[:8])).ents:
        if entity.label_ == "PERSON":
            return " ".join(entity.text.split())
    return Path(filename).stem.replace("_", " ") or "Unknown"


def find_organisations(lines: list[str]) -> list[str]:
    # Bullets mention tools, which the small spaCy model often mislabels as companies.
    # Splitting "Analyst, Acme Inc, 2020 - 2022" stops the job title joining the company.
    headlines = [line for line in lines if not line.startswith(("-", "*", "\u2022"))]
    pieces = [piece.strip() for line in headlines for piece in re.split(r"[,|]", DATE_RANGE.sub("", line))]
    pieces = [p for p in dict.fromkeys(pieces) if p and not JOB_TITLE.search(p) and not DEGREE.search(p)]
    return [piece for piece, doc in zip(pieces, _nlp().pipe(pieces))
            if ORG_WORD.search(piece) or any(entity.label_ == "ORG" for entity in doc.ents)]


def extract_entities(text: str, filename: str = "") -> Entities:
    sections = split_sections(text)
    history = sections.get("experience", []) + sections.get("education", [])
    organisations = find_organisations(history)
    email, phone = EMAIL.search(text), PHONE.search("\n".join(sections["header"]))
    return Entities(
        name=find_name(text, filename),
        email=email[0] if email else "",
        phone=phone[0].strip() if phone else "",
        organisations=organisations,
        degrees=[line for line in sections.get("education", []) if DEGREE.search(line)],
        years=years_of_experience(text),
    )
