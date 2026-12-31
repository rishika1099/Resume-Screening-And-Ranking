"""Streamlit front end. Run with: streamlit run app.py"""

import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from ranker.db import Database
from ranker.documents import Requirement, Skill, UnreadableDocument, extract_text, parse_requirements
from ranker.scoring import DEFAULT_THRESHOLD, Weights, rank

ROOT = Path(__file__).parent
SAMPLE_RESUMES = sorted((ROOT / "samples" / "resumes").glob("*.pdf"))
SAMPLE_JOBS = sorted((ROOT / "samples" / "requirements").glob("*.txt"))
DEGREES = ["Not required", "Bachelor", "Master", "Doctorate"]
# Streamlit Community Cloud runs apps from /mount/src. DEMO_MODE=1 gives the same behaviour elsewhere.
HOSTED = os.environ.get("DEMO_MODE") == "1" or Path("/mount/src") in ROOT.parents


def open_database() -> Database:
    """One lasting database locally. When hosted, a private temporary one for each visitor."""
    if not HOSTED:
        return Database(os.environ.get("RESUME_DB", ROOT / "resumes.db"))
    if "folder" not in st.session_state:
        st.session_state.folder = tempfile.TemporaryDirectory()  # deleted when the session is cleaned up
    return Database(Path(st.session_state.folder.name) / "resumes.db")


def applicant_page() -> None:
    st.title("Submit your resume")
    with st.form("apply", clear_on_submit=True):
        upload = st.file_uploader("Resume (PDF)", type=["pdf"])
        name = st.text_input("Name (optional, read from the resume if blank)")
        email = st.text_input("Email (optional, read from the resume if blank)")
        submitted = st.form_submit_button("Submit resume", type="primary")
    if not submitted:
        return
    if upload is None:
        st.error("Choose a PDF first.")
        return
    try:
        resume, is_new = db.add_resume(upload.getvalue(), upload.name, name, email)
    except UnreadableDocument as error:
        st.error(str(error))
        return
    if not is_new:
        st.info("This exact file was already submitted, so nothing changed.")
        return
    st.success("Resume received. This is what was read from it:")
    show_profile(resume)


def show_profile(resume: dict) -> None:
    fields = {
        "Name": resume["name"],
        "Email": resume["email"] or "Not found",
        "Experience": f"{resume['years']:g} years",
        "Education": "\n".join(resume["degrees"]) or "Not found",
        "Organisations": ", ".join(resume["organisations"]) or "Not found",
    }
    for label, value in fields.items():
        st.markdown(f"**{label}**")
        st.text(value)  # plain text, so a resume cannot inject markdown


def load_samples() -> None:
    progress = st.progress(0.0, "Reading sample resumes")
    for index, path in enumerate(SAMPLE_RESUMES, start=1):
        db.add_resume(path.read_bytes(), path.name)
        progress.progress(index / len(SAMPLE_RESUMES), f"Reading sample resumes ({index}/{len(SAMPLE_RESUMES)})")
    st.rerun()


def requirement_input() -> str:
    options = ["Upload a document", "Paste text"] + (["Use a sample"] if SAMPLE_JOBS else [])
    source = st.radio("Skill requirements", options, horizontal=True)
    if source == "Paste text":
        return st.text_area("Requirements", height=220, placeholder=(
            "Data Scientist\nAt least 3 years of experience.\nSkills:\nPython: 5\nMachine Learning | ML: 5\nSQL: 3"))
    if source == "Use a sample":
        path = st.selectbox("Sample role", SAMPLE_JOBS, format_func=lambda p: p.stem.replace("_", " ").title())
        return path.read_text()
    upload = st.file_uploader("Requirements document (PDF or TXT)", type=["pdf", "txt"])
    if upload is None:
        return ""
    try:
        return extract_text(upload.getvalue(), upload.name)
    except UnreadableDocument as error:
        st.error(str(error))
        return ""


def edit_requirement(text: str) -> Requirement:
    """Let the recruiter correct the parsed skills and set a score for each one."""
    parsed = parse_requirements(text)
    key = hashlib.sha256(text.encode()).hexdigest()[:12]
    st.subheader(parsed.title)
    st.caption("Set a score for each skill by importance. Add, rename or delete rows as needed.")
    table = st.data_editor(
        pd.DataFrame([(s.name, s.weight) for s in parsed.skills], columns=["Skill", "Score"]).astype(
            {"Skill": "string", "Score": "float"}),
        column_config={"Score": st.column_config.NumberColumn(min_value=0.0, max_value=10.0, step=0.5, required=True)},
        num_rows="dynamic", hide_index=True, key=f"skills-{key}", width="stretch",
    )
    years = st.number_input("Minimum years of experience (0 to ignore)", 0.0, 40.0, parsed.min_years, 1.0,
                            key=f"years-{key}")
    degree = st.selectbox("Minimum degree", range(len(DEGREES)), parsed.min_degree, format_func=DEGREES.__getitem__,
                          key=f"degree-{key}")
    fields = st.text_input("Accepted subjects, comma separated (blank for any)", ", ".join(parsed.fields),
                           key=f"fields-{key}", disabled=not degree)
    rows = table.dropna().drop_duplicates("Skill")
    skills = [Skill(str(name).strip(), float(score)) for name, score in rows.itertuples(index=False) if str(name).strip()]
    return Requirement(parsed.title, text, skills, years, degree, [f.strip() for f in fields.split(",") if f.strip()])


def spreadsheet_safe(value):
    """Stop a resume from planting a formula in the exported file."""
    return "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@")) else value


def show_results(job_id: int, title: str) -> None:
    people = {resume["id"]: resume for resume in db.resumes()}
    results = db.ranking(job_id)
    st.divider()
    st.header(f"Ranking for {title}")

    top = st.slider("Candidates to shortlist", 1, min(20, len(results)), min(5, len(results))) if len(results) > 1 else 1
    st.subheader("Shortlist")
    for position, result in enumerate(results[:top], start=1):
        person = people[result.resume_id]
        st.text(f"{position}. {person['name']}   {result.score:.1f}   {person['email']}")

    ranking = pd.DataFrame([{
        "Rank": position,
        "Name": people[r.resume_id]["name"],
        "Score": r.score,
        "Skill match %": round(100 * r.phrase, 1),
        "Used in jobs %": round(100 * r.in_job, 1),
        "Cosine similarity": round(r.cosine, 3),
        "Years": people[r.resume_id]["years"],
        "Degree match %": None if r.degree is None else round(100 * r.degree, 1),
        "Qualification": "; ".join(people[r.resume_id]["degrees"]),
        "Email": people[r.resume_id]["email"],
    } for position, r in enumerate(results, start=1)])
    counts = pd.DataFrame([{"Name": people[r.resume_id]["name"], **{
        skill: f"{count} ({r.job_counts.get(skill, 0)} in jobs)" for skill, count in r.counts.items()}} for r in results])

    scores_tab, keywords_tab, profile_tab = st.tabs(["All candidates", "Keyword counts", "Candidate profile"])
    scores_tab.dataframe(ranking, hide_index=True, width="stretch")
    scores_tab.download_button("Download as CSV", ranking.map(spreadsheet_safe).to_csv(index=False),
                               "ranking.csv", "text/csv")
    keywords_tab.caption("Mentions anywhere in the resume, then mentions inside jobs or projects.")
    keywords_tab.dataframe(counts, hide_index=True, width="stretch")
    with profile_tab:
        chosen = st.selectbox("Candidate", [r.resume_id for r in results],
                              format_func=lambda i: people[i]["name"])
        show_profile(people[chosen])


def recruiter_page() -> None:
    st.title("Rank candidates")
    resumes = db.resumes()
    st.caption(f"{len(resumes)} resumes in the database")
    if SAMPLE_RESUMES and st.sidebar.button(f"Load {len(SAMPLE_RESUMES)} sample resumes"):
        load_samples()

    text = requirement_input()
    if text.strip():
        requirement = edit_requirement(text)
        with st.expander("Matching settings"):
            threshold = st.slider("Phrase match threshold (%)", 70, 100, DEFAULT_THRESHOLD,
                                  help="Lower accepts more spelling differences. 100 needs an exact match.")
            defaults = Weights()
            weights = Weights(
                phrase=st.slider("Weight: skill phrases", 0.0, 1.0, defaults.phrase, 0.05),
                cosine=st.slider("Weight: document similarity", 0.0, 1.0, defaults.cosine, 0.05),
                in_job=st.slider("Weight: skills used in a job or project", 0.0, 1.0, defaults.in_job, 0.05),
                experience=st.slider("Weight: experience", 0.0, 1.0, defaults.experience, 0.05),
                degree=st.slider("Weight: degree", 0.0, 1.0, defaults.degree, 0.05),
            )
        if not resumes:
            st.info("Add resumes on the Applicant page, or load the samples from the sidebar.")
        elif not any(skill.weight for skill in requirement.skills):
            st.warning("Add at least one skill with a score above 0.")
        elif not (weights.phrase + weights.cosine + weights.in_job
                  + (weights.experience if requirement.min_years else 0)
                  + (weights.degree if requirement.min_degree else 0)):
            st.warning("Set at least one weight above 0.")
        elif st.button("Rank candidates", type="primary"):
            results = rank(resumes, requirement, threshold, weights)
            st.session_state.job = (db.save_ranking(requirement, results), requirement.title)
    if "job" in st.session_state:
        show_results(*st.session_state.job)


st.set_page_config(page_title="Resume Screening and Ranking", layout="wide")
db = open_database()
if HOSTED:
    st.sidebar.info("Public demo. Other visitors cannot see what you upload, and it is lost when you reload "
                    "the page. Please use the sample resumes or remove personal details first.")
page = st.sidebar.radio("I am a", ["Recruiter", "Applicant"])
if page == "Recruiter":
    recruiter_page()
else:
    applicant_page()
