# NLP Resume Ranker

Ranks resumes against a skill requirement document. Applicants upload PDFs, a recruiter scores each skill by importance, and the app returns candidates best first. This is a rebuild of an undergraduate project, including the hybrid model and entity recognition that were planned at the time.

## Run it

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On the Recruiter page, click **Load 64 sample resumes**, choose **Use a sample**, then **Rank candidates**.

## How it works

1. **Database.** Resumes, skill requirements and rankings are stored in SQLite (`resumes.db`).
2. **Words.** PDF text is split into words, keeping names such as C++ and Node.js whole.
3. **Phrase matching.** Each skill is searched for in the resume with a similarity threshold (85% by default), so small typos still count. Short skills such as Java or SQL must match exactly.
4. **Cosine similarity.** The whole resume is compared with the whole requirement document using TF-IDF.
5. **Entity recognition.** spaCy and rules read the name, email, organisations, degrees and years of experience.
6. **Hybrid score**, out of 100:

| Part | Weight | Meaning |
|---|---|---|
| Skill phrases | 0.60 | Share of the recruiter's skill scores earned. Extra mentions add little, so repeating keywords does not help much |
| Cosine similarity | 0.25 | Relative to the closest resume in the pool |
| Experience | 0.15 | Years worked against the minimum. Skipped if the role states none |

The weights are adjustable in the app. They are sensible starting points, not learned values. Because cosine is relative to the pool, scores from different pools are not comparable.

## Requirement document

PDF or TXT. Scores are optional (default 3), and `|` separates alternative spellings.

```
Data Scientist
At least 3 years of experience.

Skills:
Python: 5
Machine Learning | ML: 5
SQL: 3
```

## Comparison of methods

`python scripts/evaluate.py` ranks the 64 sample resumes for each of 8 roles. Precision@8 is the share of the top 8 that were generated for that role.

| Method | Precision@8 |
|---|---|
| Phrase matching only | 0.938 |
| Cosine similarity only | 0.984 |
| Phrase + cosine | 0.984 |
| Full hybrid | 0.984 |

The samples are synthetic and the roles are easy to tell apart, so this only checks that the pipeline works. It does not show accuracy on real hiring data, and it does not show the hybrid beating cosine similarity alone.

## Limits

- Scanned PDFs are rejected because there is no OCR.
- Entity recognition works best on simple, single-column resumes with standard headings.
- Keyword counts do not understand context: "no Python experience" still counts as Python.
- There is no login, so run it locally only. Anyone who can open the app can see every resume.
- Use the ranking to help a person review candidates, not to reject anyone automatically. Name, email and phone are removed before the similarity comparison, but other details, such as schools, can still introduce bias.

## Code

| Path | Purpose |
|---|---|
| `app.py` | Recruiter and applicant pages |
| `ranker/documents.py` | PDF text, words, requirement parsing |
| `ranker/scoring.py` | Phrase matching, cosine similarity, hybrid ranking |
| `ranker/entities.py` | Entity recognition |
| `ranker/db.py` | SQLite storage |
| `scripts/make_samples.py` | Generates the fictional sample data |
| `tests/` | Run with `pytest` |
