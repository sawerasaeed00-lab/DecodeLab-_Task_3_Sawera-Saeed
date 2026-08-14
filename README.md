# Tech Stack Recommender

A content-based recommendation engine that takes a person's skills and career interests and returns the tech job roles that fit them best — no historical user data required.

Built for **DecodeLabs' AI Industrial Training Kit (Batch 2026) — Project 3: AI Recommendation Logic**.

## What it does

You give it at least three skills:

```
python, sql, machine learning
```

It gives you back the closest-matching career paths, ranked:

```
1. Machine Learning Engineer   match: 65.0%
2. Data Scientist              match: 60.5%
3. AI Research Scientist       match: 50.7%
```

Under the hood, job roles are the "items" and skills are the "features." Each role's skill list gets converted into a weighted numeric vector, the user's input gets converted into a vector in that same space, and the two are compared by the angle between them — not by how many words happen to overlap.

## Why content-based filtering

Recommendation systems generally split into two families:

- **Collaborative filtering** — "people with similar behavior to you liked X." Needs a large history of user interactions to work at all, and is useless for a brand-new user or a brand-new item.
- **Content-based filtering** — maps a profile directly to item attributes, independent of anyone else's behavior. Works from day one, with zero interaction history.

This project uses content-based filtering exclusively, which is what makes it usable immediately on a small, hand-built dataset instead of requiring millions of historical clicks.

## The pipeline

Every recommendation goes through the same four stages:

| Stage | What happens |
|---|---|
| **1. Ingestion** | Capture the user's skills (minimum 3, for enough signal to match on) |
| **2. Scoring** | TF-IDF vectorize the skills, then score every role with Cosine Similarity |
| **3. Sorting** | Order all roles by descending similarity score |
| **4. Filtering** | Cut the list down to the Top-N (default 3) so the user isn't overwhelmed |

### Why TF-IDF instead of plain overlap counting

The simplest similarity check just counts shared tags (Jaccard similarity — intersection over union). The problem: it treats a generic word like "developer" exactly the same as a specific one like "kubernetes," even though the specific word tells you far more about the role.

TF-IDF fixes this by weighting each skill by:

- **Term Frequency (TF)** — how often it shows up in that role's skill list
- **Inverse Document Frequency (IDF)** — how rare it is across *all* roles

A skill that appears in every single role (generic) ends up with a low weight. A skill that appears in only one or two roles (specific, distinctive) ends up with a high weight. That's what lets "kubernetes" pull real signal while "developer" mostly gets ignored.

### Why Cosine Similarity instead of Euclidean distance

Euclidean distance measures straight-line distance between two points, which makes it sensitive to *magnitude* — a role with a long, detailed skill list will look "far away" from a short one even if their skills point in exactly the same direction.

Cosine similarity ignores magnitude and measures the *angle* between two vectors instead:

```
cos(θ) = (A · B) / (‖A‖ ‖B‖)
```

- **1** → identical orientation (perfect match)
- **0** → no shared characteristics
- Since TF-IDF weights are never negative, real scores here land between 0 and 1, which reads naturally as a percentage match.

### Handling the Cold Start problem

A recommendation engine breaks down when it meets something it has no data on:

- **User Cold Start** — a new user's skills don't overlap with anything in the vocabulary at all, so their vector is all zeros, and comparing a zero vector against anything mathematically yields zero.
- **Item Cold Start** — a newly added role with no skills tagged yet is invisible to the similarity math. Content-based filtering is naturally resistant to this side, since a new role just needs its skill list added and it's immediately matchable.

For the user side, this project falls back to a short list of trending, broadly popular roles (Full Stack Developer, Data Scientist, DevOps Engineer) whenever a query produces zero matches, instead of returning nothing.

## Project structure

```
tech_stack_recommender/
├── tech_stack_recommender.py   # TechStackRecommender class + CLI
├── raw_skills.csv              # dataset: job roles → required skills
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Interactive mode:**

```bash
python tech_stack_recommender.py
```

```
Enter at least 3 of your skills (comma-separated).
Example: python, sql, machine learning

Your skills: figma, wireframing, user research
```

**Single query via flag:**

```bash
python tech_stack_recommender.py --skills "aws,docker,kubernetes"
```

**Run the built-in demo (no input needed — good for a quick sanity check):**

```bash
python tech_stack_recommender.py --demo
```

**Other options:**

```bash
python tech_stack_recommender.py --skills "java,sql,git" --top 5     # change how many results come back
python tech_stack_recommender.py --data my_roles.csv --demo          # use a different dataset
```

## Extending it

- Swap `raw_skills.csv` for a bigger or domain-specific dataset — nothing in the code is hardcoded to these 18 roles.
- Add an `experience_level` or `industry` column and fold it into the TF-IDF document per role for finer-grained matching.
- Layer in collaborative filtering later, once enough real user interaction data has accumulated, and blend both scores.

## Author

**Sawera Saeed**
[GitHub](https://github.com/sawerasaeed00-lab) · [LinkedIn](https://linkedin.com/in/sawera-saeed)
