"""Compare ranking methods on deliberately difficult synthetic resumes.

Run: python scripts/evaluate_hard.py

Each pool has 104 resumes. For each of 8 roles there are:
  5 qualified   used most core skills at work, enough years                    (grade 2)
  4 junior      used some core skills at work, too few years                   (grade 1)
  4 stuffers    list every keyword, but their jobs were in an unrelated field  (grade 0)
Everyone from the other roles is grade 0, though many list skills from this role.

Things that make it hard for every method: skills written as synonyms (ML, K8s),
job titles that do not name the role, and qualified people whose job bullets
never name a tool (30%), which counts against in-job scoring.

Grades come from how each person was generated, not from any score. They do
assume that using a skill at work matters more than listing it. Use --stuffers and
--vague to see how much the result depends on that mix.
"""

import argparse
import math
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import METHODS as BASE_METHODS  # noqa: E402
from make_samples import COMPANIES, FIELDS, ROLES, SCHOOLS, SKILL_SCORES  # noqa: E402
from ranker.documents import parse_requirements  # noqa: E402
from ranker.entities import years_of_experience  # noqa: E402
from ranker.scoring import Weights, measure, order  # noqa: E402

POOLS = 20
KINDS = {"qualified": (5, 2), "junior": (4, 1), "stuffer": (4, 0)}  # how many, grade
NEW = "New hybrid (+ in-job, degree)"
METHODS = {
    **BASE_METHODS,
    "New hybrid without in-job": Weights(in_job=0),
    "New hybrid without degree": Weights(degree=0),
}
SYNONYMS = {"Machine Learning": "ML", "NLP": "natural language processing", "JavaScript": "JS", "TypeScript": "TS",
            "PostgreSQL": "Postgres", "Kubernetes": "K8s", "AWS": "Amazon Web Services", "REST API": "web services",
            "CI/CD": "continuous integration", "Excel": "spreadsheets", "Power BI": "PowerBI",
            "SEO": "search engine optimization", "Social Media": "Instagram and LinkedIn",
            "Financial Modeling": "financial models", "Unit Testing": "JUnit", "Data Visualization": "dashboards"}
VAGUE_TITLES = ["Consultant", "Specialist", "Team Member", "Senior Associate"]
VAGUE_BULLETS = ["Delivered three major releases on time", "Mentored junior colleagues",
                 "Worked closely with partner teams", "Cut turnaround time by a third"]
TOOL_BULLETS = ["Built and maintained our main product with {}", "Introduced {} across two teams",
                "Solved recurring problems using {}", "Owned the {} work for a key client"]


def write_text(role: str, kind: str, rng: random.Random, vague: float) -> str:
    min_years, _, core = ROLES[role]
    other_role = rng.choice([r for r in ROLES if r != role])
    elsewhere = [s for s in ROLES[other_role][2] if s not in core]

    def say(skill: str) -> str:
        return SYNONYMS.get(skill, skill) if rng.random() < 0.4 else skill

    if kind == "stuffer":
        used, listed = rng.sample(elsewhere, 4), list(core)
        years, title, subject_role = min_years + rng.randint(0, 6), other_role, other_role
    else:
        used = rng.sample(core, rng.randint(4, 6) if kind == "qualified" else rng.randint(3, 5))
        listed = [s for s in used if rng.random() < 0.7] + rng.sample(elsewhere, rng.randint(2, 3))
        years = min_years + rng.randint(0, 6) if kind == "qualified" else rng.randint(1, min_years - 1)
        title, subject_role = role, role
    if rng.random() < 0.4:
        title = rng.choice(VAGUE_TITLES)
    if rng.random() < 0.2:
        subject_role = rng.choice(list(ROLES))

    if kind == "qualified" and rng.random() < vague:  # tools appear only in the skills list
        bullets, listed = rng.sample(VAGUE_BULLETS, 3), used + listed
    else:
        bullets = [rng.choice(TOOL_BULLETS).format(say(s)) for s in used] + rng.sample(VAGUE_BULLETS, 1)
    listed = [s if kind == "stuffer" else say(s) for s in dict.fromkeys(listed)]
    rng.shuffle(bullets)
    rng.shuffle(listed)
    start = 2026 - years
    summary = f"Aspiring {role} looking for a new challenge." if kind == "stuffer" else "Looking for a new challenge."
    return "\n".join([
        "Summary", summary,
        "Experience", f"{title}, {rng.choice(COMPANIES)}, {start} - 2026", *(f"- {b}" for b in bullets),
        "Education", f"{rng.choice(['Bachelor', 'Master'])} of Science in {rng.choice(FIELDS[subject_role])}, "
                     f"{rng.choice(SCHOOLS)}, {start - 4} - {start}",
        "Skills", ", ".join(listed),
    ])


def requirement_text(role: str) -> str:
    years, summary, skills = ROLES[role]
    lines = [role, summary, f"At least {years} years of experience.",
             f"Bachelor's degree in {' or '.join(FIELDS[role])}.", "Skills:"]
    return "\n".join(lines + [f"{skill}: {score}" for skill, score in zip(skills, SKILL_SCORES)])


def ndcg(grades: list[int], k: int = 10) -> float:
    def gain(values):
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(values[:k]))
    return gain(grades) / gain(sorted(grades, reverse=True))


def run_pool(seed: int, stuffers: int, vague: float) -> dict[str, tuple[float, float, float]]:
    """Per method: NDCG@10, qualified share of the top 5, stuffer share of the top 5."""
    rng = random.Random(seed)
    counts = {**{kind: count for kind, (count, _) in KINDS.items()}, "stuffer": stuffers}
    people = [(role, kind) for role in ROLES for kind, count in counts.items() for _ in range(count)]
    rng.shuffle(people)
    resumes = []
    for index, (role, kind) in enumerate(people):
        text = write_text(role, kind, rng, vague)
        resumes.append({"id": index, "text": text, "years": years_of_experience(text)})

    scores = {method: [] for method in METHODS}
    for role in ROLES:
        measured = measure(resumes, parse_requirements(requirement_text(role)))
        for method, weights in METHODS.items():
            ranked = [people[r.resume_id] for r in order(measured, weights)]
            grades = [KINDS[kind][1] if person_role == role else 0 for person_role, kind in ranked]
            top = ranked[:5]
            scores[method].append((ndcg(grades), top.count((role, "qualified")) / 5, top.count((role, "stuffer")) / 5))
    return {method: tuple(map(statistics.mean, zip(*rows))) for method, rows in scores.items()}


def interval(values: list[float]) -> str:
    mean = statistics.mean(values)
    margin = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return f"{mean:+.3f} (95% CI {mean - margin:+.3f} to {mean + margin:+.3f})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ranking methods on hard synthetic resumes.")
    parser.add_argument("--stuffers", type=int, default=4, help="keyword stuffers per role")
    parser.add_argument("--vague", type=float, default=0.3, help="share of qualified people whose bullets name no tools")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as executor:
        pools = list(executor.map(partial(run_pool, stuffers=args.stuffers, vague=args.vague), range(POOLS)))
    print(f"{POOLS} pools of {len(ROLES) * (9 + args.stuffers)} resumes, {len(ROLES)} roles each, "
          f"{args.stuffers} stuffers per role, {args.vague:.0%} vague")
    print(f"{'Method':32}{'NDCG@10':>9}{'Qualified in top 5':>20}{'Stuffers in top 5':>19}")
    for method in METHODS:
        ndcg10, qualified, stuffers = (statistics.mean(pool[method][i] for pool in pools) for i in range(3))
        print(f"{method:32}{ndcg10:9.3f}{qualified:20.1%}{stuffers:19.1%}")
    print("NDCG@10 difference, new hybrid minus:")
    for method in METHODS:
        if method != NEW:
            print(f"  {method:32}{interval([pool[NEW][0] - pool[method][0] for pool in pools])}")


if __name__ == "__main__":
    main()
