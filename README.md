# Resume Screening and Ranking

Ranks resumes against a skill requirement document. Applicants upload PDFs, a recruiter scores each skill by importance, and the app returns candidates best first. This is a rebuild of an undergraduate project, including the hybrid model and entity recognition that were planned at the time.

## Run it

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On the Recruiter page, click **Load 64 sample resumes**, choose **Use a sample**, then **Rank candidates**.

## Host it

On [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repo with `app.py` as the main file and Python 3.11. Hosted there, each visitor gets a private temporary database, so nobody sees anyone else's uploads and nothing is kept. On any other host, set `DEMO_MODE=1` to get the same behaviour.

## How it works

1. **Database.** Resumes, skill requirements and rankings are stored in SQLite (`resumes.db`).
2. **Words.** PDF text is split into words, keeping names such as C++ and Node.js whole.
3. **Phrase matching.** Each skill is searched for in the resume with a similarity threshold (85% by default), so small typos still count. Short skills such as Java or SQL must match exactly.
4. **Cosine similarity.** The whole resume is compared with the whole requirement document using TF-IDF.
5. **Entity recognition.** spaCy and rules read the name, email, organisations, degrees and years of experience.
6. **Hybrid score**, out of 100:

| Part | Weight | Meaning |
|---|---|---|
| Skill phrases | 0.35 | Share of the recruiter's skill scores earned. Extra mentions add little, so repeating keywords does not help much |
| Skills used in a job | 0.25 | Same, but only for skills named under Experience or Projects |
| Cosine similarity | 0.20 | Relative to the closest resume in the pool |
| Experience | 0.10 | Years worked against the minimum |
| Degree | 0.10 | Half for the level, half for the subject |

Experience and degree are skipped if the role does not ask for them.

The weights are adjustable in the app. They are sensible starting points, not learned values. Because cosine is relative to the pool, scores from different pools are not comparable.

### Cosine similarity

![Text becomes word weights, drawn as arrows. A smaller angle between two arrows means a closer match.](docs/cosine-similarity.svg)

Each document becomes a list of numbers, one per word or two-word phrase. TF-IDF gives a higher weight to words the document uses often and a lower one to words that appear in most documents. Cosine similarity is then the cosine of the angle between two lists: 1 means the same mix of words, 0 means no words in common. Length does not matter, so a long resume gains nothing just by being long.

These are not embeddings. An embedding is also a list of numbers, but a trained neural network produces it to capture meaning, so "K8s" and "Kubernetes" would be close. TF-IDF only matches words and treats them as unrelated.

## Requirement document

PDF or TXT. Scores are optional (default 3), and `|` separates alternative spellings.

```
Data Scientist
At least 3 years of experience.
Bachelor's degree in Statistics or Computer Science.

Skills:
Python: 5
Machine Learning | ML: 5
SQL: 3
```

## Comparison of methods

### Easy samples

`python scripts/evaluate.py` ranks the 64 sample PDFs for each of 8 roles. Phrase matching alone gets 0.922 precision@8 and every other method gets 0.984. The roles are too easy to tell apart for this to separate the methods, so it only checks that the pipeline works.

### Hard samples

`python scripts/evaluate_hard.py` builds 20 pools of resumes with skills written as synonyms, vague job titles, juniors with too little experience, and keyword stuffers who list every skill but worked in another field. Some qualified people never name their tools in their job descriptions ("vague"), which counts against in-job scoring. Scores are NDCG@10, where 1.0 is a perfect order.

| Method | 4 stuffers per role, 30% vague | 4 stuffers, 60% vague | No stuffers, 30% vague | No stuffers, 60% vague |
|---|---|---|---|---|
| Phrase matching only | 0.368 | 0.357 | 0.880 | 0.864 |
| Cosine similarity only | 0.490 | **0.497** | 0.878 | 0.856 |
| Phrase + cosine | 0.389 | 0.375 | 0.903 | 0.888 |
| First hybrid (0.60 phrase, 0.25 cosine, 0.15 experience) | 0.410 | 0.400 | **0.940** | **0.935** |
| New hybrid (current default) | **0.589** | 0.465 | 0.926 | 0.883 |

- No method wins everywhere. In-job scoring protects against keyword stuffing, and costs a little when nobody is stuffing.
- With stuffers and 30% vague, stuffers fill 32% of the new hybrid's top 5, down from 80% for the first hybrid.
- It is unfair to qualified people who do not name tools in their job descriptions. If your applicants write that way, lower the "used in a job" weight.
- The degree part helps slightly when there are stuffers (about +0.02) and makes no clear difference otherwise.

The weights were chosen before running this test and were not tuned on it. The resumes are synthetic, and their labels assume that using a skill at work matters more than listing it, so none of this shows accuracy on real hiring data. Use `--stuffers` and `--vague` to try other mixes.

## Limits

- Scanned PDFs are rejected because there is no OCR.
- Entity recognition works best on simple, single-column resumes with standard headings.
- Skills written as synonyms (K8s for Kubernetes) are missed unless you add them with `|`.
- Keyword counts do not understand context: "no Python experience" still counts as Python.
- There is no login. Run locally, everyone who can open the app shares one database and can see every resume. Hosted visitors are kept separate, but applicants and recruiters then cannot share a database.
- Use the ranking to help a person review candidates, not to reject anyone automatically. Name, email and phone are removed before the similarity comparison, but other details, such as schools, can still introduce bias.

## Code

| Path | Purpose |
|---|---|
| `app.py` | Recruiter and applicant pages |
| `ranker/documents.py` | PDF text, words, requirement parsing |
| `ranker/scoring.py` | All the score parts and the hybrid ranking |
| `ranker/entities.py` | Entity recognition |
| `ranker/db.py` | SQLite storage |
| `scripts/make_samples.py` | Generates the fictional sample data |
| `tests/` | Run with `pytest` |
