"""
Evaluation queries and lightweight ground-truth definitions.
relevant_terms are matched against article.terms in the corpus.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class EvalQuery:
    query: str
    relevant_terms: List[str]
    label: str = field(default="")  # short description


EVAL_QUERIES: List[EvalQuery] = [
    EvalQuery(
        query="What are the latest guidelines for managing type 2 diabetes?",
        relevant_terms=["type 2 diabetes mellitus"],
        label="T2DM guidelines",
    ),
    EvalQuery(
        query="How is acute otitis media treated in children?",
        relevant_terms=["acute otitis media"],
        label="Pediatric otitis media",
    ),
    EvalQuery(
        query="Iron supplementation dosing for anemia during pregnancy",
        relevant_terms=["iron deficiency anemia", "gestational diabetes"],
        label="Iron deficiency in pregnancy",
    ),
    EvalQuery(
        query="What are the diagnostic criteria for celiac disease?",
        relevant_terms=["celiac disease diagnosis"],
        label="Celiac diagnosis",
    ),
    EvalQuery(
        query="Antibiotic resistance patterns in community acquired pneumonia",
        relevant_terms=["community acquired pneumonia"],
        label="Community-acquired pneumonia",
    ),
]
