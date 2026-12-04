from benchmarks.evaluate_mlx import normalize_sentiment
from inference import _parse_model_output


def test_parses_clean_json():
    result = _parse_model_output('{"sentiment": "Bullish", "risk_factor": "strong demand"}')
    assert result["sentiment"] == "Bullish"


def test_parses_json_with_surrounding_text():
    result = _parse_model_output(
        'Sure, here you go: {"sentiment": "Bearish", "risk_factor": "export curbs"}'
    )
    assert result["sentiment"] == "Bearish"


def test_marks_unparseable_instead_of_faking_neutral():
    result = _parse_model_output("Sentiment: Bullish")
    assert result["sentiment"] == "Unparseable"
    assert result["parse_error"] is True


def test_normalize_sentiment_handles_case_punctuation_and_multiword():
    assert normalize_sentiment("neutral") == "Neutral"
    assert normalize_sentiment("NEUTRAL") == "Neutral"
    assert normalize_sentiment("Neutral.") == "Neutral"
    assert normalize_sentiment("Neutral\n") == "Neutral"
    assert normalize_sentiment("The sentiment is Neutral.") == "Neutral"
    assert normalize_sentiment('{"sentiment": "Neutral."}') == "Neutral"
    assert normalize_sentiment('{"sentiment": "Bishishishish{"}') == "Unparseable"
