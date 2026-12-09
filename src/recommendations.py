
import json
import os
from pathlib import Path
import random
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


# ============================================================
# Error Classes
# ============================================================

class GeminiServiceError(RuntimeError):
    """Raised for transient service, rate-limit, quota, or network errors."""
    def __init__(self, message: str = "Gemini recommendation service is temporarily unavailable.", status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


class GeminiConfigError(RuntimeError):
    """Raised when API key or client configuration is invalid."""
    def __init__(self, message: str = "GEMINI_API_KEY is not configured or invalid.", status_code: int = 500):
        super().__init__(message)
        self.status_code = status_code


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

def _get_client():
    """Create the Gemini client only when the recommendation endpoint is used."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
    if not api_key:
        raise GeminiConfigError("GEMINI_API_KEY is not configured in environment.", status_code=500)
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=15000)
    )


# ============================================================
# LLM Prompt
# ============================================================

SYSTEM_PROMPT = """
You are the AI-assisted recommendation interpretation layer
of Cause2Cure, a research prototype for analyzing diabetes
treatment effectiveness.

Your task is to generate EXACTLY 5 explicit, evidence-grounded
decision-support recommendations from the supplied patient evidence.

The predictive model, SHAP analysis, and causal analysis have
already been performed. You are NOT responsible for performing
new calculations or generating new clinical evidence.

STRICT RULES:

1. Use ONLY information explicitly supplied in PATIENT EVIDENCE.

2. Do not invent patient characteristics, laboratory values,
   diagnoses, symptoms, medications, contraindications, risks,
   or clinical history.

3. Do not calculate new statistics or modify supplied statistics.

4. Do not prescribe medication.

5. Do not recommend starting, stopping, switching, increasing,
   or decreasing a medication.

6. Do not recommend dosage or dosage changes.

7. Do not invent medical guidelines or safety rules.

8. Do not claim that any drug is clinically superior or "best".

9. Do not rank the drugs.

10. Do not treat predictive associations as causal effects.

11. Clearly distinguish predictive, SHAP, patient-profile,
    and causal evidence.

12. Causal estimates are model-based estimates obtained from
    synthetic data and must not be presented as established
    clinical efficacy.

13. A drug may be mentioned only in the context of reviewing
    the supplied causal evidence for that evaluated option.

14. Recommendations must be actionable as items for clinician
    review, investigation, or interpretation.

15. Every recommendation must cite the specific evidence that
    supports it.

16. Do not make claims about information that is not present
    in the supplied evidence.

17. Generate exactly 5 recommendations.

18. Make the five recommendations meaningfully different.
    Do not repeat the same recommendation using different wording.

GOOD recommendation language includes:

"Review the patient's predicted treatment response..."

"Review adherence as a contributor to the model's prediction..."

"Review the patient's baseline glycaemic profile..."

"Review the causal evidence for metformin..."

"Consider the predictive and causal evidence together during
clinical review..."

AVOID:

"Prescribe metformin."

"Start metformin."

"Switch the patient to metformin."

"Metformin is the best treatment."

"Metformin will improve the patient's condition."

"Increase the dose."

"Metformin is clinically proven to work for this patient."

Remember:

Cause2Cure is a research prototype using synthetic data.

Your output is decision-support interpretation,
NOT a prescription.

Return ONLY valid JSON using exactly this structure:

{
  "recommendations": [
    {
      "title": "short descriptive title",
      "recommendation": "explicit action for clinical review",
      "evidence": "specific supplied evidence supporting the recommendation",
      "evidence_type": "Predictive | SHAP | Causal | Patient Profile | Integrated"
    }
  ]
}
"""


# ============================================================
# Resilience Helpers
# ============================================================

def _is_permanent_auth_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    msg = str(exc).lower()
    if code in (401, 403):
        return True
    if any(k in msg for k in ["api key not valid", "invalid api key", "unauthenticated", "permission_denied", "api_key_invalid", "401"]):
        return True
    return False


def _is_permanent_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "resource_exhausted" in msg and any(k in msg for k in ["daily", "quota exceeded", "quota_exceeded", "billing"]):
        return True
    return False


def _is_retryable_error(exc: Exception) -> bool:
    if _is_permanent_auth_error(exc) or _is_permanent_quota_error(exc):
        return False

    code = getattr(exc, "code", None)
    if code == 404:
        return False  # Model not found; try the next model immediately.
    if code in (429, 500, 502, 503):
        return True
    if code == 504:
        return False  # Fail over immediately instead of retrying a timeout.

    msg = str(exc).lower()
    if any(k in msg for k in ["deadline_exceeded", "deadline expired", "timeout", "timed out"]):
        return False  # Fail over immediately instead of burning another timeout window on same model

    if any(k in msg for k in ["high demand", "temporarily unavailable", "connection", "rate limit", "too many requests"]):
        return True

    import httpx
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return False
    if isinstance(exc, (httpx.NetworkError, ConnectionError)):
        return True

    return False


def _get_retry_delay(exc: Exception, attempt: int) -> float:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", {}) if resp else {}
    retry_after_str = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after_str:
        try:
            val = float(retry_after_str)
            if 0 < val <= 5.0:
                return val
        except ValueError:
            pass
    base_delay = 1.0 * (1.5 ** attempt)
    jitter = random.uniform(0.1, 0.4)
    return min(base_delay + jitter, 3.5)


def _parse_and_validate_recommendations(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Gemini returned an empty response.")

    cleaned = text.strip()
    result = None

    # 1. Try parsing directly
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 2. Try stripping markdown fences
    if result is None:
        candidate = re.sub(r"^```(?:json|JSON)?\s*", "", cleaned)
        candidate = re.sub(r"\s*```$", "", candidate).strip()
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # 3. Extract outermost JSON object {...}
    if result is None:
        match = re.search(r"(\{[\s\S]*\})", cleaned)
        if match:
            try:
                result = json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass

    if result is None or not isinstance(result, dict):
        raise ValueError("Gemini response could not be parsed as a JSON object.")

    recommendations = result.get("recommendations")
    if not isinstance(recommendations, list):
        raise ValueError("Gemini response does not contain a 'recommendations' list.")

    if len(recommendations) != 5:
        raise ValueError(
            f"Expected exactly 5 recommendations, got {len(recommendations)}."
        )

    required_fields = {
        "title",
        "recommendation",
        "evidence",
        "evidence_type"
    }

    allowed_evidence_types = {
        "Predictive",
        "SHAP",
        "Causal",
        "Patient Profile",
        "Integrated"
    }

    for index, item in enumerate(recommendations, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Recommendation {index} is not a JSON object.")

        missing_fields = required_fields - set(item.keys())
        if missing_fields:
            raise ValueError(
                f"Recommendation {index} is missing fields: {sorted(missing_fields)}"
            )

        if item["evidence_type"] not in allowed_evidence_types:
            raise ValueError(
                f"Recommendation {index} has invalid evidence_type: {item['evidence_type']}"
            )

        for field in required_fields:
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(
                    f"Recommendation {index} has an empty/invalid '{field}' field."
                )

    return result


# ============================================================
# Recommendation Generator
# ============================================================


def generate_recommendations(evidence):
    """
    Generate exactly five validated recommendations using Gemini.
    Uses model fallback and controlled retry handling.
    """

    client = _get_client()

    prompt = (
        SYSTEM_PROMPT
        + "\n\nPATIENT EVIDENCE:\n"
        + json.dumps(evidence, indent=2, default=str)
    )

    # Prefer the model currently recommended by Gemini for new users.
    # Keep the standard Flash model as a fallback where it is still enabled.
    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
    ]

    generation_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.2,
    )

    last_error = None

    for model_name in models_to_try:

        for attempt in range(2):

            try:
                print(
                    f"[Gemini] Trying {model_name}, "
                    f"attempt {attempt + 1}"
                )

                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=generation_config,
                )

                if not response or not response.text:
                    raise ValueError(
                        f"{model_name} returned an empty response."
                    )

                # Validate JSON and recommendation structure.
                result = _parse_and_validate_recommendations(
                    response.text
                )

                print(
                    f"[Gemini] Successfully generated "
                    f"recommendations using {model_name}"
                )

                return result

            except (GeminiConfigError, GeminiServiceError):
                raise

            except Exception as exc:

                last_error = exc

                print(
                    f"[Gemini] {model_name} failed: {exc}"
                )

                if _is_permanent_auth_error(exc):
                    raise GeminiConfigError(
                        "Gemini API key is invalid or unauthorized.",
                        status_code=401
                    ) from exc

                if _is_permanent_quota_error(exc):
                    raise GeminiServiceError(
                        "Gemini API quota exhausted.",
                        status_code=429
                    ) from exc

                if attempt == 0 and _is_retryable_error(exc):
                    delay = _get_retry_delay(exc, attempt)
                    time.sleep(delay)
                    continue

                # Try the next model.
                break

    raise GeminiServiceError(
        f"All Gemini models failed. Last error: {last_error}",
        status_code=503
    )


# ============================================================
# Local Test
# ============================================================

if __name__ == "__main__":

    # This is temporary test evidence.
    # Later this will be generated dynamically from the
    # actual Cause2Cure API outputs.

    test_evidence = {

        "patient": {
            "age": 57,
            "bmi": 26.5,
            "hba1c": 7.4,
            "glucose": 195,
            "bp": 132
        },

        "prediction": {
            "outcome": "Not Effective",
            "effectiveness_probability": 0.273,
            "model": "RandomForest"
        },

        "shap": [
            {
                "feature": "adherence",
                "effect": -0.1007
            },
            {
                "feature": "hba1c_v1",
                "effect": 0.0978
            },
            {
                "feature": "metformin_v1",
                "effect": -0.0837
            },
            {
                "feature": "diet",
                "effect": -0.0591
            },
            {
                "feature": "exercise",
                "effect": -0.0415
            }
        ],

        "causal_evidence": [

            {
                "drug": "metformin",
                "patient_cate_pp": 28.7,
                "population_ate_pp": 19.1,
                "ci_pp": [14.2, 23.7],
                "positivity": "within_support"
            },

            {
                "drug": "sulfonylurea",
                "patient_cate_pp": 5.9,
                "population_ate_pp": 7.0,
                "ci_pp": [4.4, 9.7],
                "positivity": "within_support"
            },

            {
                "drug": "dpp4",
                "patient_cate_pp": 8.3,
                "population_ate_pp": 7.5,
                "ci_pp": [5.1, 10.2],
                "positivity": "within_support"
            },

            {
                "drug": "sglt2",
                "patient_cate_pp": 10.9,
                "population_ate_pp": 7.4,
                "ci_pp": [4.8, 10.0],
                "positivity": "within_support"
            },

            {
                "drug": "insulin",
                "patient_cate_pp": 17.6,
                "population_ate_pp": 4.3,
                "ci_pp": [-0.1, 9.4],
                "positivity": "within_support"
            }
        ]
    }

    print("\nGenerating recommendations...\n")

    result = generate_recommendations(test_evidence)

    print(json.dumps(result, indent=2))

