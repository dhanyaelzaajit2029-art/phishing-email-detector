"""Automated test suite for Phishing Email Detection Pipeline."""

import os
import sys
import tempfile
import pytest
import pandas as pd
import numpy as np

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import (
    normalize_text,
    extract_urls,
    is_ip_url,
    is_shortened_url,
    has_suspicious_tld,
    standardize_label,
    detect_columns,
    load_and_validate_dataset
)
from src.feature_extraction import (
    NumericalFeatureExtractor,
    build_feature_union_pipeline,
    explain_features
)
from src.train import train_and_evaluate
from src.predict import EmailPredictor


def test_normalize_text():
    """Test text normalization and handling of nulls/whitespaces."""
    assert normalize_text(None) == ""
    assert normalize_text("   Hello   World   \n\t  ") == "Hello World"
    assert normalize_text(12345) == "12345"


def test_url_extraction_and_detection():
    """Test regex extraction of regular URLs, IP addresses, shorteners, and suspicious TLDs."""
    sample_text = (
        "Check http://192.168.1.1/login or https://bit.ly/secure-auth "
        "and visit http://phish-site.xyz/update for details."
    )
    urls = extract_urls(sample_text)
    assert len(urls) >= 3
    
    assert any(is_ip_url(u) for u in urls)
    assert any(is_shortened_url(u) for u in urls)
    assert any(has_suspicious_tld(u) for u in urls)
    
    assert not is_ip_url("https://www.google.com/search")
    assert not is_shortened_url("https://github.com/scikit-learn")
    assert not has_suspicious_tld("https://microsoft.com/en-us")


def test_label_standardization():
    """Test flexible mapping of various label representations."""
    assert standardize_label("phishing") == 1
    assert standardize_label("phish") == 1
    assert standardize_label("spam") == 1
    assert standardize_label(1) == 1
    assert standardize_label("1") == 1
    
    assert standardize_label("safe") == 0
    assert standardize_label("ham") == 0
    assert standardize_label("legitimate") == 0
    assert standardize_label(0) == 0
    assert standardize_label("0") == 0
    
    assert standardize_label("unknown_garbage_123") is None


def test_numerical_feature_extractor():
    """Test custom scikit-learn NumericalFeatureExtractor transformer."""
    extractor = NumericalFeatureExtractor()
    sample_texts = [
        "URGENT: Verify your bank account password at http://192.168.1.5/login immediately!!!",
        "Hi team, let's meet tomorrow at 10 AM to discuss Q3 roadmap."
    ]
    features = extractor.transform(sample_texts)
    
    assert isinstance(features, np.ndarray)
    assert features.shape == (2, len(extractor.feature_names_))
    
    # First sample has high exclamation and urgent keyword
    single_feat1 = extractor.extract_single(sample_texts[0])
    assert single_feat1["exclamation_count"] >= 3
    assert single_feat1["ip_url_count"] >= 1
    assert single_feat1["urgency_keyword_count"] >= 1


def test_explain_features():
    """Test feature breakdown dictionary."""
    text = "Action required: Confirm your billing invoice at http://tinyurl.com/pay-bill within 24 hours!"
    explain = explain_features(text)
    
    assert "stats" in explain
    assert len(explain["url_details"]) >= 1
    assert explain["has_shorteners"] is True
    assert len(explain["matched_phishing_keywords"]) >= 1 or len(explain["matched_urgency_keywords"]) >= 1


def test_dataset_loader_and_validation():
    """Test load_and_validate_dataset on synthetic CSV."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("email_body,target\n")
        for i in range(10):
            f.write(f"Urgent alert please verify account {i} http://192.168.1.{i}/auth,phishing\n")
            f.write(f"Hey team here is the weekly project status report {i},safe\n")
        temp_csv = f.name

    try:
        df = load_and_validate_dataset(temp_csv)
        assert "text" in df.columns
        assert "label" in df.columns
        assert len(df) == 20
        assert set(df["label"].unique()) == {0, 1}
    finally:
        if os.path.exists(temp_csv):
            os.remove(temp_csv)


def test_end_to_end_training_and_prediction():
    """Test complete training pipeline and EmailPredictor inference."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "test_emails.csv")
        model_path = os.path.join(tmpdir, "model.joblib")
        metrics_path = os.path.join(tmpdir, "metrics.json")
        plot_path = os.path.join(tmpdir, "cm.png")

        # Create small test dataset
        data = []
        for i in range(25):
            data.append({"text": f"URGENT: Bank account suspended verify password {i} http://10.0.0.{i}/login", "label": "phishing"})
            data.append({"text": f"Hi team, please review the Q{i%4+1} architecture design document.", "label": "safe"})
        pd.DataFrame(data).to_csv(data_path, index=False)

        metrics = train_and_evaluate(
            data_path=data_path,
            model_output_path=model_path,
            metrics_output_path=metrics_path,
            plot_output_path=plot_path,
            random_state=42
        )

        assert os.path.exists(model_path)
        assert os.path.exists(metrics_path)
        assert os.path.exists(plot_path)
        assert metrics["accuracy"] >= 0.80

        # Predictor test
        predictor = EmailPredictor(model_path=model_path)
        
        phish_result = predictor.predict("URGENT: Your account is locked! Verify password at http://10.0.0.1/login")
        assert phish_result["is_phishing"] is True
        assert phish_result["confidence"] > 0.5
        assert phish_result["risk_level"] in ["CRITICAL RISK", "HIGH RISK", "SUSPICIOUS / MODERATE"]
        
        safe_result = predictor.predict("Hi team, please review the design doc for tomorrow's sprint meeting.")
        assert safe_result["is_phishing"] is False
        assert safe_result["label"] == "Safe"


def test_edge_cases():
    """Test predictor with empty, purely punctuation, or unusual inputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "test_emails.csv")
        model_path = os.path.join(tmpdir, "model.joblib")
        
        data = []
        for i in range(15):
            data.append({"text": f"Urgent security verify account {i} http://10.0.0.{i}/a", "label": "phishing"})
            data.append({"text": f"Team meeting notes agenda {i}", "label": "safe"})
        pd.DataFrame(data).to_csv(data_path, index=False)

        train_and_evaluate(data_path=data_path, model_output_path=model_path, plot_output_path=os.path.join(tmpdir, "cm.png"))
        predictor = EmailPredictor(model_path=model_path)

        empty_res = predictor.predict("")
        assert empty_res["label"] == "Safe"

        whitespace_res = predictor.predict("   \n\t   ")
        assert whitespace_res["label"] == "Safe"

        punct_res = predictor.predict("!@#$%^&*()_+ ??? !!!")
        assert isinstance(punct_res["label"], str)
