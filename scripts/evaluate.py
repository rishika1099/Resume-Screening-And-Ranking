"""Compare ranking methods on the synthetic samples. Run: python scripts/evaluate.py

A resume counts as relevant when it was generated for the role being ranked.
Precision@8 is the share of the top 8 that are relevant (each role has 8).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ranker.documents import extract_text, parse_requirements  # noqa: E402
from ranker.entities import extract_entities  # noqa: E402
from ranker.scoring import Weights, rank  # noqa: E402

METHODS = {
    "Phrase matching only": Weights(1, 0, 0),
    "Cosine similarity only": Weights(0, 1, 0),
    "Phrase + cosine": Weights(0.60, 0.25, 0),
    "Full hybrid (with experience)": Weights(),
}


def main() -> None:
    resumes, roles = [], {}
    for index, path in enumerate(sorted((ROOT / "samples" / "resumes").glob("*.pdf"))):
        text = extract_text(path.read_bytes(), path.name)
        found = extract_entities(text, path.name)
        resumes.append({"id": index, "text": text, "name": found.name, "email": found.email,
                        "phone": found.phone, "years": found.years})
        roles[index] = path.stem.rsplit("_", 1)[0]

    jobs = sorted((ROOT / "samples" / "requirements").glob("*.txt"))
    print(f"{len(resumes)} resumes, {len(jobs)} roles")
    for method, weights in METHODS.items():
        hits = sum(roles[result.resume_id] == job.stem
                   for job in jobs
                   for result in rank(resumes, parse_requirements(job.read_text()), weights=weights)[:8])
        print(f"{method:32} precision@8 = {hits / (8 * len(jobs)):.3f}")


if __name__ == "__main__":
    main()
