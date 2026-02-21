"""
LLM synthesizer — called only for COLLABORATIVE mode (<=4 rows).
Mirrors the OpenAI / Anthropic call pattern used in run_evaluation.py.
"""

import logging
from typing import Any

import config as cfg

logger = logging.getLogger(__name__)

_PROMPT = """\
You are a wind-turbine maintenance expert reconciling two answers to the same question.

QUESTION: {question}

ANSWER FROM KNOWLEDGE GRAPH (structured, high reliability):
{kg_answer}

SUPPORTING KG CONTEXT:
{kg_context}

ANSWER FROM MAINTENANCE MANUAL (unstructured retrieval):
{vec_answer}

SUPPORTING MANUAL CONTEXT:
{vec_context}

TASK
1. If the answers agree: merge them into one concise, complete answer (<=200 words).
2. If they conflict: trust the Knowledge Graph answer and briefly note the discrepancy.
3. Output the synthesized answer only — no preamble, no source labels.
"""


def synthesize(
    question:    str,
    kg_answer:   str,
    kg_context:  str,
    vec_answer:  str,
    vec_context: str,
    llm_client:  Any,
) -> str:
    """
    Fuse KG and Vector answers via an LLM call.
    Falls back to kg_answer on any error so the pipeline never crashes.
    """
    prompt = _PROMPT.format(
        question    = question,
        kg_answer   = kg_answer,
        kg_context  = kg_context,
        vec_answer  = vec_answer,
        vec_context = vec_context,
    )

    try:
        if cfg.LLM_PROVIDER == "openai":
            response = llm_client.chat.completions.create(
                model       = cfg.OPENAI_MODEL,
                messages    = [{"role": "user", "content": prompt}],
                temperature = cfg.OPENAI_TEMP,
                max_tokens  = 400,
            )
            return response.choices[0].message.content.strip()
        else:  # anthropic — same pattern as run_evaluation.py
            response = llm_client.messages.create(
                model       = cfg.ANTHROPIC_MODEL,
                max_tokens  = 400,
                temperature = cfg.ANTHROPIC_TEMP,
                messages    = [{"role": "user", "content": prompt}],
            )
            return response.content[0].text.strip()

    except Exception as exc:
        logger.error("synthesize() failed: %s — falling back to KG answer", exc)
        return kg_answer  # safe fallback
