import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from api import PatientInput, ai_recommendations
from recommendations import (
    GeminiConfigError,
    GeminiServiceError,
    _get_retry_delay,
    _is_permanent_auth_error,
    _is_permanent_quota_error,
    _is_retryable_error,
    _parse_and_validate_recommendations,
    generate_recommendations,
)

SAMPLE_EVIDENCE = {
    "patient_profile": {"age": 55, "bmi": 28.0},
    "prediction": {"label": "Effective", "effectiveness_probability": 0.8},
}

VALID_5_RECS = {
    "recommendations": [
        {
            "title": f"Rec {i}",
            "recommendation": f"Action {i}",
            "evidence": f"Evidence {i}",
            "evidence_type": "Predictive" if i == 1 else "Causal" if i == 2 else "SHAP" if i == 3 else "Patient Profile" if i == 4 else "Integrated",
        }
        for i in range(1, 6)
    ]
}


class TestRecommendationsResilience(unittest.TestCase):

    def test_parse_valid_raw_json(self):
        text = json.dumps(VALID_5_RECS)
        result = _parse_and_validate_recommendations(text)
        self.assertEqual(len(result["recommendations"]), 5)

    def test_parse_markdown_fenced_json(self):
        text = f"```json\n{json.dumps(VALID_5_RECS)}\n```"
        result = _parse_and_validate_recommendations(text)
        self.assertEqual(len(result["recommendations"]), 5)

    def test_parse_markdown_with_preamble(self):
        text = f"Here is the synthesized clinical evidence:\n```json\n{json.dumps(VALID_5_RECS)}\n```\nHope this helps!"
        result = _parse_and_validate_recommendations(text)
        self.assertEqual(len(result["recommendations"]), 5)

    def test_parse_empty_or_whitespace_raises_value_error(self):
        with self.assertRaises(ValueError):
            _parse_and_validate_recommendations("")
        with self.assertRaises(ValueError):
            _parse_and_validate_recommendations("   \n\t  ")

    def test_parse_invalid_count_raises_value_error(self):
        invalid = {"recommendations": VALID_5_RECS["recommendations"][:4]}
        with self.assertRaises(ValueError):
            _parse_and_validate_recommendations(json.dumps(invalid))

    def test_parse_invalid_evidence_type_raises_value_error(self):
        invalid = json.loads(json.dumps(VALID_5_RECS))
        invalid["recommendations"][0]["evidence_type"] = "InvalidType"
        with self.assertRaises(ValueError):
            _parse_and_validate_recommendations(json.dumps(invalid))

    def test_error_classification(self):
        auth_err = Exception("API key not valid. Please pass a valid API key.")
        self.assertTrue(_is_permanent_auth_error(auth_err))
        self.assertFalse(_is_retryable_error(auth_err))

        quota_err = Exception("Resource_exhausted: Daily quota exceeded for project.")
        self.assertTrue(_is_permanent_quota_error(quota_err))
        self.assertFalse(_is_retryable_error(quota_err))

        transient_503 = Exception("503 UNAVAILABLE: This model is currently experiencing high demand.")
        self.assertTrue(_is_retryable_error(transient_503))

        rate_limit = Exception("429 Too Many Requests: Rate limit exceeded.")
        self.assertTrue(_is_retryable_error(rate_limit))

    @patch("recommendations._get_client")
    def test_generate_recommendations_success(self, mock_get_client):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps(VALID_5_RECS)
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = generate_recommendations(SAMPLE_EVIDENCE)
        self.assertEqual(len(result["recommendations"]), 5)
        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    @patch("recommendations._get_client")
    def test_model_fallback_on_503(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            Exception("503 UNAVAILABLE: high demand"),
            Exception("503 UNAVAILABLE: high demand"),
            MagicMock(text=json.dumps(VALID_5_RECS)),
        ]
        mock_get_client.return_value = mock_client

        with patch("time.sleep"):  # do not wait in test
            result = generate_recommendations(SAMPLE_EVIDENCE)
        self.assertEqual(len(result["recommendations"]), 5)
        self.assertEqual(mock_client.models.generate_content.call_count, 3)

    @patch("recommendations._get_client")
    def test_fails_fast_on_invalid_api_key(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("401 API key not valid")
        mock_get_client.return_value = mock_client

        with self.assertRaises(GeminiConfigError) as ctx:
            generate_recommendations(SAMPLE_EVIDENCE)
        self.assertEqual(ctx.exception.status_code, 401)
        # Verify it didn't retry or loop through all models
        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    @patch("recommendations._get_client")
    def test_all_models_failing_raises_gemini_service_error(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("503 UNAVAILABLE: Spikes in demand")
        mock_get_client.return_value = mock_client

        with patch("time.sleep"):
            with self.assertRaises(GeminiServiceError) as ctx:
                generate_recommendations(SAMPLE_EVIDENCE)
        self.assertEqual(ctx.exception.status_code, 503)

    @patch("api.generate_recommendations")
    def test_api_recommendations_maps_gemini_service_error_to_503(self, mock_gen):
        mock_gen.side_effect = GeminiServiceError("Model temporarily unavailable", status_code=503)
        patient = PatientInput(
            age=50, gender=1, bmi=25.0, hba1c_v1=7.0, glucose_v1=150, bp_v1=120,
            metformin_v1=1, sulfonylurea_v1=0, dpp4_v1=0, sglt2_v1=0, insulin_v1=0,
            adherence=1, diet=1, exercise=1
        )
        with self.assertRaises(HTTPException) as ctx:
            ai_recommendations(patient)
        self.assertEqual(ctx.exception.status_code, 503)

    @patch("api.generate_recommendations")
    def test_api_recommendations_maps_gemini_config_error_to_401(self, mock_gen):
        mock_gen.side_effect = GeminiConfigError("Invalid API key", status_code=401)
        patient = PatientInput(
            age=50, gender=1, bmi=25.0, hba1c_v1=7.0, glucose_v1=150, bp_v1=120,
            metformin_v1=1, sulfonylurea_v1=0, dpp4_v1=0, sglt2_v1=0, insulin_v1=0,
            adherence=1, diet=1, exercise=1
        )
        with self.assertRaises(HTTPException) as ctx:
            ai_recommendations(patient)
        self.assertEqual(ctx.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
