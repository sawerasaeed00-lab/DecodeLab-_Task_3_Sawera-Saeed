"""
Tech Stack Recommender
=======================
A content-based recommendation engine that maps a user's raw skills and
career interests to the most relevant tech career paths (job roles).

Architecture (Input -> Process -> Output):
    1. Ingestion  : capture at least 3 user skills
    2. Scoring    : TF-IDF vectorize skills, score with Cosine Similarity
    3. Sorting    : rank job roles by descending similarity score
    4. Filtering  : return the Top-N most relevant roles

DecodeLabs AI Industrial Training Kit — Project 3 (AI Recommendation Logic)
Author: Sawera Saeed
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TechStackRecommender:
    """
    Content-based Tech Stack / Career Path recommender.

    Job roles are treated as "items". Each item's skill list is converted
    into a TF-IDF weighted vector inside a shared vocabulary space, and a
    user's skill input is projected into that same space so the two can be
    compared with Cosine Similarity.
    """

    # Used to bypass the "User Cold Start" problem: if a user's skills
    # share nothing with the dataset vocabulary, we fall back to a
    # short list of broadly popular / trending roles instead of returning
    # nothing at all.
    TRENDING_FALLBACK = ["Full Stack Developer", "Data Scientist", "DevOps Engineer"]

    # Keeps tokens like "c++", "c#", "node.js", ".net" intact instead of
    # being mangled by the default word-boundary tokenizer.
    TOKEN_PATTERN = r"[a-zA-Z0-9\+\#\.]+"

    def __init__(self, dataset_path: str | Path):
        self.dataset_path = Path(dataset_path)
        self.roles: List[str] = []
        self.documents: List[str] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.item_matrix = None

        self._load_dataset()
        self._fit_vectorizer()

    # ------------------------------------------------------------------ #
    # Step 1: Ingestion (of the item dataset)
    # ------------------------------------------------------------------ #
    def _load_dataset(self) -> None:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        with open(self.dataset_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "role" not in reader.fieldnames or "skills" not in reader.fieldnames:
                raise ValueError("CSV must contain 'role' and 'skills' columns.")

            for row in reader:
                role = (row.get("role") or "").strip()
                skills = (row.get("skills") or "").strip()
                if role and skills:
                    self.roles.append(role)
                    # Turn "python,sql,machine learning" into a plain-text
                    # "document" so TF-IDF can tokenize and weight it.
                    self.documents.append(skills.lower().replace(",", " "))

        if not self.documents:
            raise ValueError("Dataset is empty or malformed.")

    def _fit_vectorizer(self) -> None:
        self.vectorizer = TfidfVectorizer(token_pattern=self.TOKEN_PATTERN)
        self.item_matrix = self.vectorizer.fit_transform(self.documents)

    def _vectorize_user(self, user_skills: List[str]):
        text = " ".join(skill.strip().lower() for skill in user_skills)
        # transform (not fit_transform): the user profile MUST be projected
        # into the exact same vocabulary space as the items, or the
        # similarity math breaks down.
        return self.vectorizer.transform([text])

    # ------------------------------------------------------------------ #
    # Steps 2-4: Scoring, Sorting, Filtering
    # ------------------------------------------------------------------ #
    def recommend(self, user_skills: List[str], top_n: int = 3) -> List[Tuple[str, float]]:
        """
        Run the full pipeline and return the Top-N (role, score) pairs,
        sorted by descending relevance. Score is a 0-1 cosine similarity.
        """
        if len(user_skills) < 3:
            raise ValueError("Please provide at least 3 skills for accurate matching.")

        user_vector = self._vectorize_user(user_skills)

        # --- Cold Start check: none of the user's terms exist in the
        # vocabulary at all, so every dimension is zero. ---
        if user_vector.nnz == 0:
            return self._cold_start_fallback(top_n)

        # --- Step 2: Scoring ---
        scores = cosine_similarity(user_vector, self.item_matrix).flatten()

        # --- Step 3: Sorting (descending) ---
        ranked_indices = np.argsort(scores)[::-1]

        # --- Step 4: Filtering (Top-N, positive matches only) ---
        results = [
            (self.roles[i], round(float(scores[i]), 4))
            for i in ranked_indices[:top_n]
            if scores[i] > 0
        ]

        return results if results else self._cold_start_fallback(top_n)

    def _cold_start_fallback(self, top_n: int) -> List[Tuple[str, float]]:
        fallback = [role for role in self.TRENDING_FALLBACK if role in self.roles]
        return [(role, 0.0) for role in fallback[:top_n]]


# ---------------------------------------------------------------------- #
# CLI
# ---------------------------------------------------------------------- #
def _print_results(user_skills: List[str], results: List[Tuple[str, float]]) -> None:
    is_cold_start = bool(results) and all(score == 0.0 for _, score in results)

    print("\n" + "=" * 55)
    print(f"Your skills: {', '.join(user_skills)}")
    print("-" * 55)

    if not results:
        print("No matches or fallback roles available in the dataset.")
    elif is_cold_start:
        print("No direct skill overlap found (Cold Start).")
        print("Showing trending career paths instead:\n")
        for rank, (role, _) in enumerate(results, start=1):
            print(f"  {rank}. {role}")
    else:
        print("Top Career Path Recommendations:\n")
        for rank, (role, score) in enumerate(results, start=1):
            print(f"  {rank}. {role:<26} match: {round(score * 100, 1)}%")

    print("=" * 55 + "\n")


def _run_demo(recommender: TechStackRecommender, top_n: int) -> None:
    demo_queries = [
        ["python", "sql", "machine learning"],
        ["aws", "docker", "kubernetes"],
        ["javascript", "react", "css"],
        ["astrology", "underwater basket weaving", "medieval jousting"],  # forces cold start
    ]
    print("\nRunning built-in demo queries...")
    for skills in demo_queries:
        results = recommender.recommend(skills, top_n=top_n)
        _print_results(skills, results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tech Stack Recommender - DecodeLabs AI Project 3 (Content-Based Filtering)"
    )
    parser.add_argument(
        "--skills",
        type=str,
        help="Comma-separated skills, e.g. \"python,sql,cloud computing\"",
    )
    parser.add_argument("--top", type=int, default=3, help="Number of recommendations to return (default: 3)")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo queries and exit")
    parser.add_argument("--data", type=str, default=None, help="Path to a custom skills dataset CSV")
    args = parser.parse_args()

    dataset_path = args.data or (Path(__file__).parent / "raw_skills.csv")
    recommender = TechStackRecommender(dataset_path)

    print("=" * 55)
    print("   TECH STACK RECOMMENDER  |  DecodeLabs AI Kit")
    print("=" * 55)

    if args.demo:
        _run_demo(recommender, args.top)
        return

    if args.skills:
        user_skills = [s.strip() for s in args.skills.split(",") if s.strip()]
    else:
        print("\nEnter at least 3 of your skills (comma-separated).")
        print("Example: python, sql, machine learning\n")
        raw = input("Your skills: ").strip()
        user_skills = [s.strip() for s in raw.split(",") if s.strip()]

    try:
        results = recommender.recommend(user_skills, top_n=args.top)
    except ValueError as e:
        print(f"\nError: {e}")
        sys.exit(1)

    _print_results(user_skills, results)


if __name__ == "__main__":
    main()
