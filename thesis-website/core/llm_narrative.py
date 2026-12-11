"""LLM-based narrative generation with template fallback."""
import os
import json
import requests
from dotenv import load_dotenv

from .template_narrative import generate_template_narrative, DISEASE_INFO
from .config import LLM_PROVIDER, LLM_API_KEY, CLASS_FULLNAMES

load_dotenv()

SYSTEM_PROMPT = """You are a medical AI assistant helping explain skin lesion analysis results.
Rules:
- Never make a definitive diagnosis
- Always recommend consulting a qualified dermatologist
- Use simple, compassionate language (avoid medical jargon)
- Be honest about uncertainty when confidence is low
- Keep the response under 120 words
- Do NOT use markdown formatting — plain text only"""

USER_PROMPT_TEMPLATE = """A hybrid quantum-classical AI model analyzed a dermoscopy image.

Results:
- Predicted class: {predicted_class} ({fullname})
- Confidence: {confidence:.1f}%
- Top 3 predictions: {top3_str}
- Model attention: {gradcam_region}
- Severity level: {severity}
- Disease context: {description}

Write a brief, patient-friendly explanation of these results. Include what the condition is, what the AI focused on, what to do next, and an honest note about AI limitations."""


class LLMNarrativeGenerator:
    def __init__(self, provider: str | None = None):
        self.provider = provider or os.getenv("LLM_PROVIDER", LLM_PROVIDER)
        self.api_key = os.getenv("LLM_API_KEY", LLM_API_KEY)

    def generate(self, prediction_results: dict) -> str:
        if self.provider == "template":
            return generate_template_narrative(prediction_results)
        try:
            prompt = self._build_prompt(prediction_results)
            if self.provider == "claude":
                return self._call_claude(prompt)
            elif self.provider == "openai":
                return self._call_openai(prompt)
            else:
                return generate_template_narrative(prediction_results)
        except Exception as e:
            print(f"[LLM] Error ({type(e).__name__}): {e} — using template fallback")
            return generate_template_narrative(prediction_results)

    def _build_prompt(self, results: dict) -> str:
        cls = results["predicted_class"]
        info = DISEASE_INFO.get(cls, {})
        top3_str = ", ".join(
            f"{CLASS_FULLNAMES.get(c, c)} {p*100:.1f}%"
            for c, p in results.get("top_3", [])
        )
        return USER_PROMPT_TEMPLATE.format(
            predicted_class=cls,
            fullname=CLASS_FULLNAMES.get(cls, cls),
            confidence=results["confidence"] * 100,
            top3_str=top3_str,
            gradcam_region=results.get("gradcam_region", "the lesion area"),
            severity=results.get("severity", "unknown"),
            description=info.get("description", "a skin condition"),
        )

    def _call_claude(self, user_prompt: str) -> str:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 200,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"].strip()

    def _call_openai(self, user_prompt: str) -> str:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": "gpt-4o-mini",
                "max_tokens": 200,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
