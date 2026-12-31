"""Generate fictional resumes (PDF) and skill requirement documents (TXT).

Every person, company and address here is invented. Run: python scripts/make_samples.py
"""

import random
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
PER_ROLE = 8

# role: (minimum years, summary of the work, skills from most to least important)
ROLES = {
    "Data Scientist": (3, "Build predictive models and explain the results to business teams.",
        ["Python", "Machine Learning", "Statistics", "SQL", "Pandas", "TensorFlow", "Data Visualization", "NLP"]),
    "Frontend Developer": (2, "Build fast, accessible web interfaces with designers.",
        ["JavaScript", "React", "HTML", "CSS", "TypeScript", "Redux", "Responsive Design", "Webpack"]),
    "Backend Developer": (3, "Design services and databases that stay reliable under load.",
        ["Java", "Spring Boot", "REST API", "PostgreSQL", "Microservices", "Redis", "Kafka", "Docker"]),
    "DevOps Engineer": (4, "Automate deployments and keep production systems healthy.",
        ["Kubernetes", "Docker", "AWS", "Terraform", "CI/CD", "Linux", "Ansible", "Prometheus"]),
    "Android Developer": (2, "Ship and maintain mobile apps used every day.",
        ["Kotlin", "Android SDK", "Java", "Jetpack Compose", "Firebase", "REST API", "Gradle", "Unit Testing"]),
    "Business Analyst": (3, "Turn business questions into reports, processes and requirements.",
        ["Excel", "SQL", "Power BI", "Requirements Gathering", "Tableau", "Stakeholder Management", "Agile", "Forecasting"]),
    "Digital Marketer": (2, "Plan campaigns and grow traffic across channels.",
        ["SEO", "Google Analytics", "Content Marketing", "Social Media", "Email Marketing", "Copywriting", "Google Ads", "Branding"]),
    "Financial Analyst": (3, "Model company performance and support investment decisions.",
        ["Financial Modeling", "Excel", "Valuation", "Forecasting", "Accounting", "SQL", "Risk Analysis", "Budgeting"]),
}
FIELDS = {
    "Data Scientist": ["Statistics", "Computer Science"],
    "Frontend Developer": ["Computer Science", "Information Technology"],
    "Backend Developer": ["Computer Science", "Software Engineering"],
    "DevOps Engineer": ["Computer Science", "Information Technology"],
    "Android Developer": ["Computer Science", "Software Engineering"],
    "Business Analyst": ["Business Administration", "Economics"],
    "Digital Marketer": ["Marketing", "Communications"],
    "Financial Analyst": ["Finance", "Economics"],
}
SKILL_SCORES = [5, 5, 4, 4, 3, 3, 2, 2]
FIRST = ["Aarav", "Maya", "Liam", "Sofia", "Noah", "Zara", "Ethan", "Priya", "Lucas", "Amara", "Kenji", "Elena",
         "Omar", "Chloe", "Diego", "Hana"]
LAST = ["Verma", "Brooks", "Okafor", "Lindqvist", "Tanaka", "Moreau", "Castillo", "Haddad", "Novak", "Iyer",
        "Fletcher", "Osei"]
COMPANIES = ["Northwind Labs", "Bluepeak Systems Inc", "Harborview Group", "Cedar Analytics Ltd", "Juniper Works LLC",
             "Silverline Technologies", "Brightfield Corporation", "Summit Digital Inc"]
SCHOOLS = ["Lakeside University", "Riverton Institute of Technology", "Westbrook University", "Eastvale College"]
DEGREES = ["Bachelor of Technology", "Bachelor of Science", "Master of Science"]
BULLETS = ["Used {} to deliver a project ahead of schedule", "Led a team initiative built on {}",
           "Improved an existing process with {}", "Trained new colleagues in {}"]
TYPOS = {"Kubernetes": "Kuberentes", "JavaScript": "Javascrpt", "TensorFlow": "Tensorflo",
         "Machine Learning": "Machine Learnng", "Google Analytics": "Google Analytcs", "Accounting": "Acounting"}


def write_resume(path: Path, name: str, role: str, rng: random.Random) -> None:
    core = ROLES[role][2]
    others = sorted({skill for _, _, skills in ROLES.values() for skill in skills} - set(core))
    skills = rng.sample(core, rng.randint(3, 7)) + rng.sample(others, rng.randint(1, 4))
    rng.shuffle(skills)

    styles = getSampleStyleSheet()
    story = []

    def add(text: str, style: str = "BodyText") -> None:
        story.append(Paragraph(text, styles[style]))

    add(name, "Title")
    add(f"{name.lower().replace(' ', '.')}@example.com | +1 555 01{rng.randint(10, 99)} {rng.randint(1000, 9999)}")
    add("Summary", "Heading2")
    add(f"Professional interested in {rng.choice(core)} and {rng.choice(others)}.")
    add("Experience", "Heading2")
    end = 2026
    for job in range(rng.randint(1, 3)):
        start = end - rng.randint(1, 4)
        until = "Present" if job == 0 else str(end)
        add(f"{role if job == 0 else 'Associate'}, {rng.choice(COMPANIES)}, {start} - {until}")
        for skill in rng.sample(skills, 2):
            add("- " + rng.choice(BULLETS).format(skill))
        end = start
    add("Education", "Heading2")
    add(f"{rng.choice(DEGREES)} in {rng.choice(FIELDS[role])}, {rng.choice(SCHOOLS)}, {end - 4} - {end}")
    add("Skills", "Heading2")
    add(", ".join(TYPOS.get(s, s) if rng.random() < 0.3 else s for s in skills))
    SimpleDocTemplate(str(path), pagesize=letter, title="Resume", invariant=1).build(story)


def main() -> None:
    rng = random.Random(163)
    (SAMPLES / "resumes").mkdir(parents=True, exist_ok=True)
    (SAMPLES / "requirements").mkdir(parents=True, exist_ok=True)
    names = rng.sample([f"{first} {last}" for first in FIRST for last in LAST], len(ROLES) * PER_ROLE)
    for role, (years, summary, skills) in ROLES.items():
        slug = role.lower().replace(" ", "_")
        lines = [role, summary, f"At least {years} years of experience.",
                 f"Bachelor's degree in {' or '.join(FIELDS[role])}.", "", "Skills:"]
        lines += [f"{skill}: {score}" for skill, score in zip(skills, SKILL_SCORES)]
        (SAMPLES / "requirements" / f"{slug}.txt").write_text("\n".join(lines) + "\n")
        for number in range(1, PER_ROLE + 1):
            write_resume(SAMPLES / "resumes" / f"{slug}_{number:02}.pdf", names.pop(), role, rng)
    print(f"Wrote {len(ROLES) * PER_ROLE} resumes and {len(ROLES)} requirement documents to {SAMPLES}")


if __name__ == "__main__":
    main()
