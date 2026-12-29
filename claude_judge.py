#!/usr/bin/env python3
"""
LLM-as-a-judge scoring for the TNPSC RAG evaluation, using DeepEval's GEval
metric backed by Claude (instead of DeepEval's OpenAI default) so the whole
pipeline — generation and judging — stays on the Anthropic API.

Replaces strict keyword/substring matching (which fails a correct answer like
"850" just because it didn't also restate a "750 written + 100 interview"
breakdown that wasn't asked for) with a reasoning judge that reads the
question, the expected answer, and the generated answer, and decides whether
the core fact asked for was actually given.
"""

import os
from anthropic import Anthropic
from dotenv import load_dotenv
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from anthropic_utils import extract_text

load_dotenv()

JUDGE_MODEL = os.getenv("CLAUDE_JUDGE_MODEL", "claude-sonnet-5")

CORRECTNESS_CRITERIA = """Determine whether the "actual output" correctly answers the "input" question,
using the "expected output" as the reference answer.

- Mark it correct if the actual output states the specific fact(s) the question asks for, and that
  core fact matches the expected output — even if phrased differently, formatted differently, or
  presented with extra context (like a source citation).
- Do NOT penalize the actual output for omitting additional details that are present in the expected
  output but were not explicitly asked for in the question (e.g. if the question asks for total marks
  and the actual output gives only the total, don't penalize it for not also restating a written/interview
  breakdown that was in the reference answer but not requested).
- Mark it incorrect if the actual output states a fact that contradicts the expected output, or if it
  says the information could not be found while the expected output shows a real answer exists."""


class ClaudeJudge(DeepEvalBaseLLM):
    """Minimal DeepEvalBaseLLM adapter around the Anthropic Messages API."""

    def __init__(self, model_name: str = JUDGE_MODEL):
        self.model_name = model_name
        super().__init__(model=model_name)

    def load_model(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set (checked environment and .env).")
        return Anthropic(api_key=api_key)

    def generate(self, prompt: str, schema=None, **kwargs) -> str:
        # `schema` is accepted (and ignored) so DeepEvalBaseLLM.generate_with_schema's
        # fallback path works; GEval's own prompt already asks for JSON output, and
        # deepeval's trimAndLoadJson() tolerates markdown fences around it.
        message = self.model.messages.create(
            model=self.model_name,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return extract_text(message)

    async def a_generate(self, prompt: str, schema=None, **kwargs) -> str:
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self) -> str:
        return self.model_name


_metric = None


def get_correctness_metric() -> GEval:
    """Singleton GEval metric so the (LLM-generated) evaluation steps are
    synthesized once from CORRECTNESS_CRITERIA and reused across questions,
    instead of re-derived on every single call."""
    global _metric
    if _metric is None:
        _metric = GEval(
            name="Correctness",
            criteria=CORRECTNESS_CRITERIA,
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            model=ClaudeJudge(),
            threshold=0.7,
        )
    return _metric


def judge_correctness(question: str, generated: str, expected: str):
    """Returns (is_correct: bool, score: float, reason: str)."""
    metric = get_correctness_metric()
    test_case = LLMTestCase(input=question, actual_output=generated, expected_output=expected)
    metric.measure(test_case)
    return metric.score >= metric.threshold, metric.score, metric.reason
