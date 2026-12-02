"""Shared question analysis (proposal §6.2, §6.5).

System code: reads only the question text, the config lexicons and the KG registry labels, never
evaluation data (AGENTS.md "No answer leakage", "No question peeking").
"""
from src.analysis_q.analyze import AnalysisSettings, QuestionAnalysis, QuestionAnalyzer, Registry, analyze

__all__ = ["AnalysisSettings", "QuestionAnalysis", "QuestionAnalyzer", "Registry", "analyze"]
