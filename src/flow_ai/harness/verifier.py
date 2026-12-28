"""Multi-stage verifiers for math, code execution, and structural constraints."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from flow_ai.harness.tools import SafePythonTool, safe_eval_math


@dataclass
class VerificationResult:
    """Outcome of verifying a candidate model response."""

    passed: bool
    score: float
    reason: str
    feedback: str = ""
    extracted_answer: str | None = None


def _extract_boxed(text: str) -> str | None:
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def extract_final_answer(text: str) -> str | None:
    """Extract final answer from structured tags, boxed LaTeX, or trailing values."""
    if "<|answer|>" in text:
        after = text.split("<|answer|>")[-1]
        for end_marker in ("<|/answer|>", "<|eos|>", "\n\n"):
            if end_marker in after:
                after = after.split(end_marker, 1)[0]
        cleaned = after.strip()
        if cleaned:
            return cleaned

    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed

    match = re.findall(r"(?im)^(?:final\s+answer|answer)\s*:\s*(.+)$", text)
    if match:
        return match[-1].strip()

    # Fall back to last standalone number if text is short/arithmetic
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    if nums:
        return nums[-1]
    return text.strip() or None


def extract_code_block(text: str, language: str = "python") -> str | None:
    """Extract fenced code block (preferring matching language) or raw Python code."""
    pattern = rf"```(?:{re.escape(language)}|py)?\s*\n(.*?)```"
    matches = re.findall(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    if "def " in text or "return " in text:
        return text.strip()
    return None


def normalize_math_value(raw: str) -> Fraction | float | str:
    """Canonicalize numbers, percentages, fractions, or simple arithmetic expressions."""
    s = raw.strip().strip("$").strip()
    s = s.rstrip(".,;")
    s = s.replace(",", "")
    if s.endswith("%"):
        try:
            return float(s[:-1].strip()) / 100.0
        except ValueError:
            pass
    try:
        if "/" in s and all(p.lstrip("+-").isdigit() for p in s.split("/", 1)):
            return Fraction(s)
        val = safe_eval_math(s)
        if isinstance(val, int):
            return Fraction(val, 1)
        return val
    except Exception:
        return re.sub(r"\s+", " ", s.lower())


def math_answers_equivalent(pred: str, expected: str, tol: float = 1e-6) -> bool:
    """Check mathematical equivalence across integers, fractions, decimals, and strings."""
    a = normalize_math_value(pred)
    b = normalize_math_value(expected)
    if isinstance(a, (int, float, Fraction)) and isinstance(b, (int, float, Fraction)):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    return str(a) == str(b)


class MathVerifier:
    """Verifies mathematical answers against ground truth OR checks explicit arithmetic steps."""

    def __init__(self, expected_answer: str | None = None) -> None:
        self.expected_answer = expected_answer

    def verify(self, response: str) -> VerificationResult:
        extracted = extract_final_answer(response)
        if extracted is None:
            return VerificationResult(
                passed=False,
                score=0.0,
                reason="No answer found",
                feedback="Provide a clear final answer using 'ANSWER: <value>' or '\\boxed{<value>}'.",
                extracted_answer=None,
            )

        if self.expected_answer is not None:
            ok = math_answers_equivalent(extracted, self.expected_answer)
            return VerificationResult(
                passed=ok,
                score=1.0 if ok else 0.0,
                reason="Matches expected value" if ok else f"Expected {self.expected_answer}, got {extracted}",
                feedback="" if ok else f"Answer mismatch: got '{extracted}', re-check with calculator.",
                extracted_answer=extracted,
            )

        # Reference-free self-verification: audit all `lhs = rhs` arithmetic claims in the trace!
        eq_claims = re.findall(
            r"([0-9\s\+\-\*\/\^\(\)\.]+)=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)",
            response,
        )
        mismatches: list[str] = []
        checked = 0
        for lhs, rhs in eq_claims:
            lhs_s = lhs.strip()
            if not any(op in lhs_s for op in ("+", "-", "*", "/", "^")):
                continue
            try:
                lhs_val = safe_eval_math(lhs_s)
                rhs_val = safe_eval_math(rhs)
                checked += 1
                if not math.isclose(float(lhs_val), float(rhs_val), rel_tol=1e-6, abs_tol=1e-6):
                    mismatches.append(f"{lhs_s} = {lhs_val}, not {rhs}")
            except Exception:
                continue

        if mismatches:
            return VerificationResult(
                passed=False,
                score=0.1,
                reason="Arithmetic error detected in reasoning trace",
                feedback="Fix arithmetic error(s): " + "; ".join(mismatches),
                extracted_answer=extracted,
            )

        # Higher confidence when reasoning includes verified steps or tool output
        base_score = 0.85 if checked > 0 or "<|tool_result|>" in response else 0.65
        return VerificationResult(
            passed=True,
            score=base_score,
            reason=f"Verified {checked} arithmetic step(s)" if checked else "Format valid",
            extracted_answer=extracted,
        )


class CodeTestVerifier:
    """Extracts Python code and executes unit test assertions in ``SafePythonTool``."""

    def __init__(self, tests: Sequence[str], python_tool: SafePythonTool | None = None) -> None:
        self.tests = list(tests)
        self.python_tool = python_tool or SafePythonTool()

    def verify(self, response: str) -> VerificationResult:
        code = extract_code_block(response)
        if not code:
            return VerificationResult(
                passed=False,
                score=0.0,
                reason="No Python code block found",
                feedback="Wrap your solution in a ```python ... ``` block.",
                extracted_answer=None,
            )

        passed_count = 0
        failures: list[str] = []
        for idx, test_stmt in enumerate(self.tests):
            combined = f"{code}\n\n{test_stmt}"
            res = self.python_tool.run(combined)
            if res.success:
                passed_count += 1
            else:
                failures.append(f"Test {idx + 1} failed: {res.error}")

        total = max(1, len(self.tests))
        score = passed_count / float(total)
        all_ok = passed_count == len(self.tests)
        return VerificationResult(
            passed=all_ok,
            score=score,
            reason=f"Passed {passed_count}/{len(self.tests)} unit tests",
            feedback="\n".join(failures),
            extracted_answer=code,
        )


class ConstraintVerifier:
    """Verifies JSON validity, required fields, regex pattern, or custom predicate."""

    def __init__(
        self,
        require_json: bool = False,
        required_keys: Sequence[str] | None = None,
        regex_pattern: str | None = None,
        predicate: Callable[[str], bool] | None = None,
    ) -> None:
        self.require_json = require_json
        self.required_keys = list(required_keys or [])
        self.regex_pattern = regex_pattern
        self.predicate = predicate

    def verify(self, response: str) -> VerificationResult:
        text = response.strip()
        if not text:
            return VerificationResult(False, 0.0, "Empty response", "Produce a non-empty response.")

        if self.require_json:
            candidate = text
            if "```json" in text:
                candidate = text.split("```json", 1)[1].split("```", 1)[0].strip()
            try:
                parsed: Any = json.loads(candidate)
            except json.JSONDecodeError as exc:
                return VerificationResult(
                    False,
                    0.0,
                    "Invalid JSON",
                    f"Output valid JSON only. Parse error: {exc}",
                )
            if self.required_keys:
                if not isinstance(parsed, dict):
                    return VerificationResult(
                        False, 0.2, "JSON is not an object", "Return a JSON object."
                    )
                missing = [k for k in self.required_keys if k not in parsed]
                if missing:
                    return VerificationResult(
                        False,
                        0.4,
                        f"Missing JSON keys: {missing}",
                        f"Include required keys: {', '.join(missing)}.",
                    )

        if self.regex_pattern and not re.search(self.regex_pattern, text, flags=re.MULTILINE):
            return VerificationResult(
                False,
                0.2,
                "Regex constraint failed",
                f"Output must match pattern: {self.regex_pattern}",
            )

        if self.predicate is not None and not self.predicate(text):
            return VerificationResult(
                False,
                0.2,
                "Custom predicate failed",
                "Verify all output constraints are satisfied.",
            )

        return VerificationResult(True, 1.0, "All constraints satisfied", extracted_answer=text)


class VerifierSuite:
    """Composes multiple verifiers and aggregates their score and feedback."""

    def __init__(self, verifiers: Sequence[Any]) -> None:
        self.verifiers = list(verifiers)

    def verify(self, response: str) -> VerificationResult:
        if not self.verifiers:
            ans = extract_final_answer(response)
            ok = bool(response.strip())
            return VerificationResult(
                passed=ok,
                score=0.6 if ok else 0.0,
                reason="Basic non-empty check",
                extracted_answer=ans,
            )

        results = [v.verify(response) for v in self.verifiers]
        all_passed = all(r.passed for r in results)
        avg_score = sum(r.score for r in results) / len(results)
        reasons = "; ".join(r.reason for r in results)
        feedbacks = [r.feedback for r in results if r.feedback]
        extracted = next((r.extracted_answer for r in results if r.extracted_answer is not None), None)
        return VerificationResult(
            passed=all_passed,
            score=avg_score,
            reason=reasons,
            feedback="\n".join(feedbacks),
            extracted_answer=extracted,
        )
