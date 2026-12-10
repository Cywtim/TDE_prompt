import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
from openai.types import CompletionUsage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import classify


def response(label, preference):
    raw = json.dumps({"classification": {"label": label, "unsure_preference": preference}})
    return raw, CompletionUsage(prompt_tokens=7, completion_tokens=3, total_tokens=10)


@pytest.mark.parametrize("preferred", ["TDE", "SN", "AGN", "Others"])
def test_v5_accepts_each_physical_alternative(monkeypatch, preferred):
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v5")
    with patch.object(classify, "call_api", return_value=response("Unsure", preferred)) as api:
        parsed, _, _ = classify.request_classification([])
    api.assert_called_once()
    assert parsed["classification"] == {"label": "Unsure", "unsure_preference": preferred}


def test_incomplete_preference_is_corrected_once_and_tokens_include_both_calls(monkeypatch):
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v5")
    original = [{"role": "user", "content": "target photometry"}]
    replies = [response("Unsure", None), response("Unsure", "SN")]
    with patch.object(classify, "call_api", side_effect=replies) as api:
        parsed, raw, usage = classify.request_classification(original)
    assert api.call_count == 2
    assert api.call_args.args[0][0] == original[0] and len(original) == 1
    assert raw == replies[-1][0]
    assert parsed["classification"]["unsure_preference"] == "SN" and usage.total_tokens == 20


@pytest.mark.parametrize("second", [("Unsure", None), ("Unsure", "Unsure"), ("AGN", None)])
def test_unusable_correction_is_reported_as_failure(monkeypatch, second):
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v5")
    with patch.object(classify, "call_api", side_effect=[response("Unsure", "unknown"), response(*second)]):
        parsed, _, _ = classify.request_classification([])
    assert "error" in parsed


def test_v4_allows_null_and_v5_does_not_save_an_incomplete_unsure(monkeypatch, tmp_path):
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v4")
    with patch.object(classify, "call_api", return_value=response("Unsure", None)) as api:
        parsed, raw, usage = classify.request_classification([])
    assert parsed["classification"]["unsure_preference"] is None and api.call_count == 1
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v5")
    monkeypatch.setattr(classify.config, "RESULTS_DIR", tmp_path)
    with pytest.raises(ValueError, match="preference"):
        classify.save_result("source", parsed, raw, usage, "text", "model", [])
    assert not list(tmp_path.iterdir())
