"""Turn uploaded files into text, words and a structured skill requirement."""

import io
import re
from dataclasses import dataclass, field

from pypdf import PdfReader

DEFAULT_WEIGHT = 3.0

# Keeps C++, C#, Node.js and R&D whole; splits CI/CD and scikit-learn into words.
TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.&][A-Za-z0-9]+)*[+#]*")
SKILLS_HEADING = re.compile(
    r"^(?:required |key |must[- ]have |technical )?skills?(?: required| requirements?)?\s*(?::\s*(.*))?$",
    re.IGNORECASE,
)
WEIGHTED = re.compile(r"^(.*?)\s*[:=]\s*(\d+(?:\.\d+)?)$")
MIN_YEARS = re.compile(r"(\d+)\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)


class UnreadableDocument(ValueError):
    """The file could not be read or has no text in it."""


@dataclass
class Skill:
    name: str  # "JavaScript | JS" means either spelling counts
    weight: float = DEFAULT_WEIGHT


@dataclass
class Requirement:
    title: str
    text: str
    skills: list[Skill] = field(default_factory=list)
    min_years: float = 0.0


def extract_text(data: bytes, filename: str) -> str:
    """Read a PDF or plain text file."""
    if filename.lower().endswith(".pdf"):
        try:
            text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
        except Exception as error:  # pypdf raises many types on damaged files
            raise UnreadableDocument(f"{filename} could not be opened as a PDF.") from error
    else:
        text = data.decode("utf-8", errors="replace")
    if not tokenize(text):
        raise UnreadableDocument(f"{filename} has no readable text. Scanned PDFs need OCR first.")
    return text


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text)


def parse_requirements(text: str) -> Requirement:
    """Read the title, minimum years and skills (one per line or comma separated).

    Skills are taken from the "Skills" section. Without that heading, every short
    line after the title is treated as a skill.
    """
    lines = [line.strip().lstrip("-*\u2022 ").strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return Requirement(title="Untitled role", text=text)

    has_title = not SKILLS_HEADING.match(lines[0]) and not WEIGHTED.match(lines[0])
    title = lines[0] if has_title else "Untitled role"
    body = lines[1:] if has_title else lines

    start = next((i for i, line in enumerate(body) if SKILLS_HEADING.match(line)), None)
    if start is None:
        chunks = [line for line in body if len(line.split()) <= 4 and not line.endswith((":", "."))]
    else:
        chunks = [SKILLS_HEADING.match(body[start]).group(1) or ""]
        for line in body[start + 1:]:
            is_prose = "," not in line and len(line.split()) > 6
            if line.endswith(":") or is_prose:
                break
            chunks.append(line)

    skills: dict[str, Skill] = {}
    for part in (piece.strip(" .") for chunk in chunks for piece in chunk.split(",")):
        weighted = WEIGHTED.match(part)
        name, weight = (weighted[1], float(weighted[2])) if weighted else (part, DEFAULT_WEIGHT)
        if tokenize(name):
            skills.setdefault(name.lower(), Skill(name, weight))

    years = MIN_YEARS.search(text)
    return Requirement(title, text, list(skills.values()), float(years[1]) if years else 0.0)
