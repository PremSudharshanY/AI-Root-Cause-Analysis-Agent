"""
AI Analyst for the uploaded dataset.

Uses OpenAI Responses API when OPENAI_API_KEY is available.
Falls back to deterministic answers so the dashboard remains usable offline.
"""

from __future__ import annotations

import json
import os
from typing import Any

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class AnalystChatbot:
    def __init__(self, analysis: dict[str, Any], model: str | None = None):
        self.analysis = analysis
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.5")
        self.history: list[dict[str, str]] = []
        self.client = None
        if OpenAI is not None and os.getenv("OPENAI_API_KEY"):
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def _context(self) -> str:
        # Only send analytical context, not the entire raw dataset.
        context = self.analysis.get("chatbot_context", {})
        return json.dumps(context, ensure_ascii=False, default=str)[:50000]

    def answer(self, question: str) -> str:
        q = question.strip()
        if not q:
            return "Please ask a question about the uploaded dataset."

        if self.client:
            instructions = """You are the AI Analyst inside a business root-cause analysis application.
Answer ONLY from the supplied analysis context. Never invent metrics.
If the requested number is not present, say it is not available and explain what data would be needed.
Use concise business language. Show calculations when useful.
You can explain root causes, KPIs, trends, discount impact, predictions, data quality,
recommendations, and what the user should investigate next.
The Python analytics engine is authoritative for numbers; you are the interpretation layer."""
            prompt = f"""ANALYSIS CONTEXT:
{self._context()}

USER QUESTION:
{q}"""
            try:
                response = self.client.responses.create(
                    model=self.model,
                    instructions=instructions,
                    input=prompt,
                )
                answer = response.output_text
                self.history.append({"role": "user", "content": q})
                self.history.append({"role": "assistant", "content": answer})
                return answer
            except Exception as exc:
                fallback = self._fallback(q)
                return f"{fallback}\n\n*LLM unavailable for this response: {type(exc).__name__}.*"

        return self._fallback(q)

    def _fallback(self, q: str) -> str:
        ql = q.lower()
        k = self.analysis.get("kpis", {})
        roots = self.analysis.get("root_causes", [])
        preds = self.analysis.get("predictions", {}).get("summary", {})

        if "revenue" in ql:
            return self._metric("Revenue", k.get("revenue"))
        if "profit" in ql and ("margin" not in ql):
            if "predict" in ql and "profit" in preds:
                p = preds["profit"]
                return f"**Profit prediction:** approximately **{p['baseline_prediction']:,.2f}** for a typical feature profile. Model R²: **{p['metrics']['r2']:.3f}**, MAE: **{p['metrics']['mae']:,.2f}**."
            return self._metric("Profit", k.get("profit"))
        if "margin" in ql:
            return self._metric("Profit margin", k.get("profit_margin"), suffix="%")
        if "discount" in ql:
            for r in roots:
                if "discount" in r.get("root_cause", "").lower():
                    return f"### Discount impact\n\n{r['evidence']}"
            return "No strong discount-related root cause was detected."
        if "root cause" in ql or "why" in ql:
            if roots:
                return "### Top root causes\n\n" + "\n".join(
                    f"**{i+1}. {r['root_cause']}** — {r['severity']}\n{r['evidence']}"
                    for i, r in enumerate(roots[:5])
                )
        if "recommend" in ql or "what should" in ql:
            recs = self.analysis.get("recommendations", [])
            return "### Recommended actions\n\n" + "\n".join(
                f"**{r.get('priority', i+1)}. {r['action']}** — {r['reason']}"
                for i, r in enumerate(recs[:7])
            )
        if "predict" in ql:
            if preds:
                return "### Available prediction models\n\n" + "\n".join(
                    f"- **{role.title()}**: R² {v['metrics']['r2']:.3f}, MAE {v['metrics']['mae']:,.2f}, typical prediction {v['baseline_prediction']:,.2f}"
                    for role, v in preds.items()
                )
            return "No trainable prediction target was detected in this CSV."

        return "I can answer questions about revenue, profit, margin, discounts, root causes, recommendations, data quality, and available prediction models."

    @staticmethod
    def _metric(name: str, value: Any, suffix: str = "") -> str:
        if value is None:
            return f"{name} is not available because the uploaded dataset does not contain a recognizable {name.lower()} column."
        return f"**{name}:** {float(value):,.2f}{suffix}"


def create_chatbot(analysis: dict[str, Any]) -> AnalystChatbot:
    return AnalystChatbot(analysis)
