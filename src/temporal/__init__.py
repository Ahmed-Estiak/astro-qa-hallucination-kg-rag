"""Temporal overlay T0/T1/T2 for S2 and S3 (proposal §6.8).

System code: reads only the question text and evidence metadata, never evaluation data
(AGENTS.md "No answer leakage").
"""
from src.temporal.kg_time import facts_in_range, facts_valid_at, latest_facts, select_kg_facts
from src.temporal.rerank import CONDITIONS, Candidate, RerankSettings, Selected, group_counts, rerank
from src.temporal.target_date import TargetDate, reference_date, resolve_target_date, target_range

__all__ = [
    "CONDITIONS", "Candidate", "RerankSettings", "Selected", "TargetDate", "facts_in_range", "facts_valid_at", "group_counts",
    "latest_facts", "reference_date", "rerank", "resolve_target_date", "select_kg_facts", "target_range",
]
