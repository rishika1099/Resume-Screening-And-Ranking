import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ranker.db import Database  # noqa: E402
from ranker.documents import (  # noqa: E402
    Requirement, Skill, UnreadableDocument, degree_levels, extract_text, parse_degree, parse_requirements, tokenize,
)
from ranker.entities import extract_entities, years_of_experience  # noqa: E402
from ranker.scoring import Weights, count_phrase, count_skill, degree_score, phrase_score, rank  # noqa: E402

JOB = "Data Scientist\nAt least 4 years of experience.\nSkills:\nPython: 5\nMachine Learning | ML: 4\nSQL\n"
RESUME = """JANE DOE
jane.doe@example.com | +1 555 0123 4567
Experience
Data Scientist, Northwind Labs Inc, Jan 2020 - Dec 2022
- Built Python models
Analyst, Harborview Group, 2019 - 2021
Education
Bachelor of Science, Lakeside University, 2012 - 2016
Skills
Python, SQL
"""


def test_tokenize_keeps_technical_names():
    assert tokenize("C++, C#, Node.js and CI/CD.") == ["C++", "C#", "Node.js", "and", "CI", "CD"]


def test_parse_requirements():
    job = parse_requirements(JOB)
    assert job.title == "Data Scientist"
    assert job.min_years == 4
    assert job.skills == [Skill("Python", 5), Skill("Machine Learning | ML", 4), Skill("SQL", 3)]


@pytest.mark.parametrize("text, expected", [
    ("Engineer\nSkills: Python, C++, SQL", ["Python", "C++", "SQL"]),
    ("Python: 5\nSQL: 2", ["Python", "SQL"]),
    ("Engineer\nWe are looking for someone who enjoys hard problems.\nPython\nSQL", ["Python", "SQL"]),
    ("Engineer\nSkills:\nPython\nBenefits:\nFree lunch", ["Python"]),
])
def test_requirement_layouts(text, expected):
    assert [skill.name for skill in parse_requirements(text).skills] == expected


@pytest.mark.parametrize("text, phrase, expected", [
    ("Python and python", "Python", 2),
    ("Kuberentes cluster", "Kubernetes", 1),       # typo is accepted
    ("machine learnng work", "Machine Learning", 1),
    ("JavaScript developer", "Java", 0),
    ("MySQL and NoSQL", "SQL", 0),
    ("a scalar value", "Scala", 0),
    ("go to work", "Go", 0),
    ("services in Go", "Go", 1),
    ("power by design", "Power BI", 0),
    ("REST APIs", "REST API", 1),
    ("C and C++", "C++", 1),
    ("", "Python", 0),
])
def test_count_phrase(text, phrase, expected):
    assert count_phrase(tokenize(text), phrase) == expected


def test_threshold_controls_fuzziness():
    words = tokenize("Kuberentes")
    assert count_phrase(words, "Kubernetes", 100) == 0
    assert count_phrase(words, "Kubernetes", 80) == 1


def test_alternative_spellings_are_added_up():
    assert count_skill(tokenize("ML and machine learning"), "Machine Learning | ML") == 2


def test_phrase_score_uses_weights_and_limits_keyword_stuffing():
    skills = [Skill("Python", 9), Skill("SQL", 1)]
    assert phrase_score({"Python": 1, "SQL": 0}, skills) > phrase_score({"Python": 0, "SQL": 50}, skills)
    assert phrase_score({"Python": 3, "SQL": 3}, skills) == phrase_score({"Python": 99, "SQL": 99}, skills) == 1


def test_experience_merges_overlaps_and_ignores_education():
    assert years_of_experience(RESUME) == 4.0
    assert years_of_experience("Experience\nDev, Jan 2025 - Present", date(2026, 6, 15)) == 1.5
    assert years_of_experience("I have 6 years of experience") == 6


def test_extract_entities():
    found = extract_entities(RESUME)
    assert found.name == "Jane Doe"
    assert found.email == "jane.doe@example.com"
    assert found.degrees == ["Bachelor of Science, Lakeside University, 2012 - 2016"]
    assert found.organisations == ["Northwind Labs Inc", "Harborview Group", "Lakeside University"]


@pytest.mark.parametrize("text, expected", [
    ("Bachelor's degree in Statistics, Computer Science or a related field.", (1, ["Statistics", "Computer Science"])),
    ("Master's or PhD in Physics", (2, ["Physics"])),
    ("BS in Economics", (1, ["Economics"])),
    ("A bachelor party planner", (0, [])),
    ("MS Office and MS Excel", (0, [])),
    ("Python\nSQL", (0, [])),
])
def test_parse_degree(text, expected):
    assert parse_degree(text) == expected


def test_degree_levels():
    assert degree_levels("B.Tech, M.Sc, Ph.D, MBA") == [1, 2, 3, 2]


def test_degree_line_is_not_a_skill():
    assert [s.name for s in parse_requirements("Role\nBachelor's in Physics\nPython").skills] == ["Python"]


@pytest.mark.parametrize("education, expected", [
    ("Bachelor of Science in Statistics", 0.75),  # right subject, one level short
    ("Master of Science in Statistics", 1.0),
    ("PhD in History", 0.5),
    ("High school", 0.0),
])
def test_degree_score(education, expected):
    assert degree_score(education, Requirement("Role", "", min_degree=2, fields=["Statistics"])) == expected
    assert degree_score(education, Requirement("Role", "")) is None


def test_skill_used_in_a_job_beats_the_same_skill_only_listed():
    job = parse_requirements("Role\nSkills:\nPython")
    used = make(1, "Experience\nEngineer\n- Built tools in Python\nSkills\nExcel")
    listed = make(2, "Experience\nEngineer\n- Built tools in Excel\nSkills\nPython")
    first, second = rank([listed, used], job)
    assert (first.resume_id, first.in_job, second.in_job) == (1, 1.0, 0.0)
    assert first.phrase == second.phrase


def make(id, text, years=5.0):
    return {"id": id, "text": text, "years": years}


def test_rank_orders_best_first():
    job = parse_requirements(JOB)
    results = rank([make(1, "Paints houses"), make(2, "Python SQL machine learning data scientist"), make(3, "SQL")], job)
    assert [r.resume_id for r in results] == [2, 3, 1]
    assert all(0 <= r.score <= 100 for r in results)


def test_experience_only_counts_when_the_role_asks_for_it():
    pool = [make(1, "Python", 0), make(2, "Python", 10)]
    assert rank(pool, parse_requirements(JOB))[0].resume_id == 2
    no_minimum = rank(pool, parse_requirements("Role\nSkills:\nPython"))
    assert no_minimum[0].score == no_minimum[1].score
    assert no_minimum[0].experience is None


def test_rank_edge_cases():
    job = parse_requirements(JOB)
    assert rank([], job) == []
    assert rank([make(1, "Python")], job, weights=Weights(0, 0, 0, 0, 0))[0].score == 0


def test_unreadable_files():
    with pytest.raises(UnreadableDocument):
        extract_text(b"not a pdf", "resume.pdf")
    with pytest.raises(UnreadableDocument):
        extract_text(b"  \n ", "empty.txt")


def test_database_round_trip(tmp_path):
    db = Database(tmp_path / "test.db")
    resume, is_new = db.add_resume(RESUME.encode(), "jane.txt")
    assert is_new and resume["name"] == "Jane Doe"
    assert db.add_resume(RESUME.encode(), "copy.txt")[1] is False
    assert len(db.resumes()) == 1
    job = parse_requirements(JOB)
    results = rank(db.resumes(), job)
    assert db.ranking(db.save_ranking(job, results)) == results


def test_old_database_is_upgraded(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, title TEXT, text TEXT, skills TEXT, min_years REAL)")
    old.commit()
    old.close()
    assert Database(path).save_ranking(parse_requirements(JOB), []) == 1


def test_app_ranks_samples(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RESUME_DB", str(tmp_path / "app.db"))
    db = Database(tmp_path / "app.db")
    for path in sorted((ROOT / "samples" / "resumes").glob("*_01.pdf")):
        db.add_resume(path.read_bytes(), path.name)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    next(r for r in app.radio if r.label == "Skill requirements").set_value("Use a sample").run()
    next(b for b in app.button if b.label == "Rank candidates").click().run()
    assert not app.exception
    assert any("Ranking for" in header.value for header in app.header)
    # Streamlit prints bare expressions, which would show up as stray "None" text.
    assert not any("None" in element.value for element in app.markdown)


def test_hosted_visitors_cannot_see_each_other(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setenv("RESUME_DB", str(tmp_path / "shared.db"))
    first, second = (AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run() for _ in range(2))
    folder = Path(first.session_state["folder"].name)
    Database(folder / "resumes.db").add_resume(RESUME.encode(), "jane.txt")
    first.run()
    second.run()
    assert first.caption[0].value == "1 resumes in the database"
    assert second.caption[0].value == "0 resumes in the database"
    assert not (tmp_path / "shared.db").exists()
