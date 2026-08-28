"""Inference engine and explainability module for Phishing Email Detection."""

import os
import sys
import argparse
from typing import Dict, Any, Union, Optional
import joblib

# Add parent directory to path if run as script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import normalize_text
from src.feature_extraction import explain_features


class EmailPredictor:
    """Loads a trained phishing detection pipeline and classifies emails with explainable insights."""

    def __init__(self, model_path: str = "models/phishing_detector_model.joblib"):
        self.model_path = model_path
        self.pipeline = None
        self._load_model()

    def _load_model(self):
        """Load the serialized Scikit-learn pipeline."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Trained model not found at '{self.model_path}'. "
                "Please train the model first by running 'python src/train.py'."
            )
        self.pipeline = joblib.load(self.model_path)

    def predict(self, raw_text: str) -> Dict[str, Any]:
        """
        Analyze an email and return classification, confidence, risk score, and detected indicators.
        """
        clean_text = normalize_text(raw_text)
        
        if not clean_text:
            return {
                "label": "Safe",
                "is_phishing": False,
                "confidence": 0.50,
                "confidence_percent": "50.0%",
                "risk_level": "UNKNOWN",
                "risk_color": "#6c757d",
                "reasons": ["Email content was empty or contained only whitespace."],
                "features": explain_features("")
            }

        # Model prediction
        pred_label_idx = self.pipeline.predict([clean_text])[0]
        is_phishing = bool(pred_label_idx == 1)

        # Confidence calculation
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([clean_text])[0]
            phishing_prob = float(probs[1])
            safe_prob = float(probs[0])
            confidence = phishing_prob if is_phishing else safe_prob
        else:
            confidence = 0.90 if is_phishing else 0.90
            phishing_prob = 1.0 if is_phishing else 0.0

        # Feature explanation
        feat_explain = explain_features(clean_text)
        stats = feat_explain["stats"]
        
        # Risk level categorization
        if is_phishing:
            if phishing_prob >= 0.85 or feat_explain["has_ip_urls"] or len(feat_explain["matched_phishing_keywords"]) >= 2:
                risk_level = "CRITICAL RISK"
                risk_color = "#dc3545"  # Red
            elif phishing_prob >= 0.65:
                risk_level = "HIGH RISK"
                risk_color = "#e65100"  # Dark Orange
            else:
                risk_level = "SUSPICIOUS / MODERATE"
                risk_color = "#ff9800"  # Amber
        else:
            if phishing_prob <= 0.15:
                risk_level = "SAFE"
                risk_color = "#28a745"  # Green
            elif phishing_prob <= 0.35:
                risk_level = "LOW RISK"
                risk_color = "#20c997"  # Teal
            else:
                risk_level = "POTENTIALLY SUSPICIOUS"
                risk_color = "#ffc107"  # Yellow

        # Build user-friendly explanation bullets
        reasons = []
        if feat_explain["has_ip_urls"]:
            reasons.append("Contains raw IP address in URL links (common phishing evasion technique).")
        if feat_explain["has_shorteners"]:
            reasons.append("Uses shortened URL links (often used to obscure destination domains).")
        if feat_explain["has_suspicious_tlds"]:
            reasons.append("Links to high-risk or unusual domain extensions (.xyz, .top, .click, etc.).")
        if feat_explain["matched_phishing_keywords"]:
            kws = ", ".join([f"'{k}'" for k in feat_explain["matched_phishing_keywords"][:4]])
            reasons.append(f"Contains {len(feat_explain['matched_phishing_keywords'])} suspicious phishing phrase(s): {kws}.")
        if feat_explain["matched_urgency_keywords"]:
            kws = ", ".join([f"'{k}'" for k in feat_explain["matched_urgency_keywords"][:3]])
            reasons.append(f"Uses artificial urgency coercion tactics: {kws}.")
        if stats["has_javascript"]:
            reasons.append("Detected embedded JavaScript execution code.")
        if stats["has_form"]:
            reasons.append("Detected HTML form inputs designed for credential collection.")
        if stats["has_hidden_elements"]:
            reasons.append("Contains hidden CSS styling patterns.")
        if feat_explain["high_uppercase"]:
            reasons.append(f"High uppercase letter ratio ({stats['uppercase_ratio']*100:.1f}%), indicating coercive tone.")
        if feat_explain["high_exclamation"]:
            reasons.append(f"Excessive exclamation marks ({stats['exclamation_count']}).")

        if not is_phishing and not reasons:
            reasons.append("No suspicious URLs, urgency keywords, or malicious structural patterns detected.")
            reasons.append("Email text matches typical legitimate transactional or business correspondence patterns.")

        return {
            "label": "Phishing" if is_phishing else "Safe",
            "is_phishing": is_phishing,
            "confidence": confidence,
            "confidence_percent": f"{confidence * 100:.1f}%",
            "phishing_probability": phishing_prob,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "reasons": reasons,
            "features": feat_explain
        }


def format_cli_output(result: Dict[str, Any]) -> str:
    """Format prediction dictionary for command-line terminal display."""
    tag = "[!] PHISHING DETECTED" if result["is_phishing"] else "[+] SAFE / LEGITIMATE"
    lines = [
        "=" * 60,
        f"  PREDICTION RESULT: {tag}",
        "=" * 60,
        f"  Confidence:     {result['confidence_percent']}",
        f"  Risk Level:     {result['risk_level']}",
        f"  Phishing Prob:  {result['phishing_probability']*100:.1f}%",
        "-" * 60,
        "  Detected Indicators & Key Factors:"
    ]
    for r in result["reasons"]:
        lines.append(f"   * {r}")

    stats = result["features"]["stats"]
    lines.extend([
        "-" * 60,
        "  Structural Statistics:",
        f"   * Length: {stats['char_length']} chars, {stats['word_count']} words",
        f"   * Total URLs: {stats['url_count']} (IPs: {stats['ip_url_count']}, Shortened: {stats['shortened_url_count']})",
        f"   * Phishing Keywords: {stats['suspicious_keyword_count']} | Urgency Keywords: {stats['urgency_keyword_count']}",
        f"   * Exclamations: {stats['exclamation_count']} | Uppercase Ratio: {stats['uppercase_ratio']*100:.1f}%",
        "=" * 60
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    # Ensure UTF-8 output when possible on Windows terminals
    if sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Predict if an email is Phishing or Safe.")
    parser.add_argument("--text", type=str, help="Email text string to analyze")
    parser.add_argument("--file", type=str, help="Path to text file containing email to analyze")
    parser.add_argument("--model", type=str, default="models/phishing_detector_model.joblib", help="Path to model file")
    
    args = parser.parse_args()

    email_input = ""
    if args.text:
        email_input = args.text
    elif args.file:
        with open(args.file, "r", encoding="utf-8", errors="replace") as f:
            email_input = f.read()
    else:
        # Default sample for interactive testing
        email_input = (
            "URGENT: Your account has been suspended! "
            "Please verify your credentials immediately at http://192.168.1.1/login or your funds will be lost."
        )
        print("No --text or --file provided. Using demonstration email sample...\n")

    predictor = EmailPredictor(model_path=args.model)
    res = predictor.predict(email_input)
    print(format_cli_output(res))
