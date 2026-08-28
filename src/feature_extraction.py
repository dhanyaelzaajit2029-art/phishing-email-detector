"""Feature extraction and custom Scikit-learn transformers for Phishing Email Detection."""

import re
from typing import List, Dict, Any, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.preprocessing import (
    extract_urls,
    is_ip_url,
    is_shortened_url,
    has_suspicious_tld,
    extract_html_patterns,
    normalize_text
)

# Comprehensive list of phishing keywords across common attack vectors
PHISHING_KEYWORDS = [
    # Account & Security Alerts
    "account suspended", "verify your account", "action required", "security alert",
    "unauthorized access", "unusual activity", "compromised", "verify identity",
    "login immediately", "confirm password", "password expired", "reset password",
    "update billing", "reactivate", "account locked", "validation required",
    "security notice", "immediate verification", "identity confirmation",
    # Coercion / Urgency
    "urgent", "immediately", "within 24 hours", "within 48 hours", "limited time",
    "final warning", "failure to respond", "terminated", "suspended permanently",
    "expires today", "act now", "immediate action", "last reminder",
    # Financial & Scams
    "wire transfer", "cryptocurrency", "bitcoin", "claim your prize", "lottery winner",
    "inheritance", "bank transfer", "overdue payment", "invoice attached",
    "tax refund", "irs refund", "ssn", "social security", "credit card",
    "paypal", "wallet address", "unclaimed funds", "million dollars", "grant money",
    "gift card", "compensation", "payout", "western union", "beneficiary",
    # Phishing calls to action
    "click here", "click below", "follow link", "open attachment",
    "download document", "scan qr", "fill out form", "secure login",
    "access portal", "submit details"
]

FINANCIAL_KEYWORDS = [
    "invoice", "receipt", "payment", "bank", "billing", "credit card",
    "debit", "transaction", "balance", "dollar", "usd", "euro", "bitcoin",
    "crypto", "wallet", "payout", "refund", "remittance", "wire", "fee"
]

URGENCY_KEYWORDS = [
    "urgent", "immediately", "critical", "warning", "expire", "suspended",
    "terminate", "danger", "alert", "threat", "risk", "deadline", "final",
    "hurry", "asap", "locked", "restricted"
]


class NumericalFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts handcrafted domain-specific cybersecurity and structural features from raw email text.
    Compatible with Scikit-learn Pipeline and FeatureUnion.
    """
    
    def __init__(self):
        self.feature_names_ = [
            "char_length",
            "word_count",
            "url_count",
            "ip_url_count",
            "shortened_url_count",
            "suspicious_tld_count",
            "suspicious_keyword_count",
            "financial_keyword_count",
            "urgency_keyword_count",
            "special_char_count",
            "special_char_ratio",
            "digit_count",
            "digit_ratio",
            "exclamation_count",
            "question_count",
            "uppercase_count",
            "uppercase_ratio",
            "html_tag_count",
            "has_javascript",
            "has_form",
            "has_hidden_elements"
        ]
        
    def fit(self, X, y=None):
        return self
        
    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)

    @staticmethod
    def extract_single(text: str) -> Dict[str, Union[int, float]]:
        """Extract all numerical features from a single text string."""
        text = str(text) if text is not None else ""
        norm_text = normalize_text(text)
        lower_text = norm_text.lower()
        
        char_length = len(norm_text)
        words = norm_text.split()
        word_count = len(words)
        
        # URL analysis
        urls = extract_urls(norm_text)
        url_count = len(urls)
        ip_url_count = sum(1 for u in urls if is_ip_url(u))
        shortened_url_count = sum(1 for u in urls if is_shortened_url(u))
        suspicious_tld_count = sum(1 for u in urls if has_suspicious_tld(u))
        
        # Keyword matching
        suspicious_keyword_count = sum(lower_text.count(kw) for kw in PHISHING_KEYWORDS)
        financial_keyword_count = sum(lower_text.count(kw) for kw in FINANCIAL_KEYWORDS)
        urgency_keyword_count = sum(lower_text.count(kw) for kw in URGENCY_KEYWORDS)
        
        # Characters & Digits
        special_chars = "!@#$%^&*()_+-=[]{}|;:,.<>?/`~'\"\\"
        special_char_count = sum(1 for c in norm_text if c in special_chars)
        special_char_ratio = (special_char_count / char_length) if char_length > 0 else 0.0
        
        digit_count = sum(1 for c in norm_text if c.isdigit())
        digit_ratio = (digit_count / char_length) if char_length > 0 else 0.0
        
        exclamation_count = norm_text.count('!')
        question_count = norm_text.count('?')
        
        # Uppercase statistics
        alpha_chars = sum(1 for c in norm_text if c.isalpha())
        uppercase_count = sum(1 for c in norm_text if c.isupper())
        uppercase_ratio = (uppercase_count / alpha_chars) if alpha_chars > 0 else 0.0
        
        # HTML & Script Patterns
        html_tags = extract_html_patterns(norm_text)
        html_tag_count = len(html_tags)
        has_javascript = 1 if bool(re.search(r'<script|javascript:|eval\(', norm_text, re.IGNORECASE)) else 0
        has_form = 1 if bool(re.search(r'<form|<input|<button', norm_text, re.IGNORECASE)) else 0
        has_hidden_elements = 1 if bool(re.search(r'display\s*:\s*none|visibility\s*:\s*hidden', norm_text, re.IGNORECASE)) else 0
        
        return {
            "char_length": char_length,
            "word_count": word_count,
            "url_count": url_count,
            "ip_url_count": ip_url_count,
            "shortened_url_count": shortened_url_count,
            "suspicious_tld_count": suspicious_tld_count,
            "suspicious_keyword_count": suspicious_keyword_count,
            "financial_keyword_count": financial_keyword_count,
            "urgency_keyword_count": urgency_keyword_count,
            "special_char_count": special_char_count,
            "special_char_ratio": special_char_ratio,
            "digit_count": digit_count,
            "digit_ratio": digit_ratio,
            "exclamation_count": exclamation_count,
            "question_count": question_count,
            "uppercase_count": uppercase_count,
            "uppercase_ratio": uppercase_ratio,
            "html_tag_count": html_tag_count,
            "has_javascript": has_javascript,
            "has_form": has_form,
            "has_hidden_elements": has_hidden_elements
        }

    def transform(self, X):
        """Transform an iterable/array of texts into a 2D numpy array."""
        if isinstance(X, pd.Series):
            X_list = X.tolist()
        elif isinstance(X, np.ndarray):
            X_list = X.flatten().tolist()
        elif isinstance(X, list):
            X_list = X
        else:
            X_list = [str(X)]
            
        features = [self.extract_single(text) for text in X_list]
        df_feat = pd.DataFrame(features, columns=self.feature_names_)
        return df_feat.values.astype(np.float64)


def build_feature_union_pipeline() -> FeatureUnion:
    """
    Constructs a FeatureUnion that executes TF-IDF extraction and Handcrafted Feature extraction in parallel.
    """
    tfidf_pipe = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=4000,
            sublinear_tf=True,
            min_df=2,
            max_df=0.98,
            stop_words='english'
        ))
    ])
    
    num_pipe = Pipeline([
        ('num_extract', NumericalFeatureExtractor()),
        ('scaler', StandardScaler(with_mean=False))  # with_mean=False preserves sparse compatibility
    ])
    
    combined_features = FeatureUnion([
        ('tfidf_features', tfidf_pipe),
        ('numerical_features', num_pipe)
    ])
    
    return combined_features


def explain_features(text: str) -> Dict[str, Any]:
    """
    Analyzes an email text and returns detailed explainable feature breakdowns
    for user-friendly display in UI and reports.
    """
    norm_text = normalize_text(text)
    lower_text = norm_text.lower()
    stats = NumericalFeatureExtractor.extract_single(norm_text)
    
    # Identify specific matched keywords
    matched_phishing_kws = [kw for kw in PHISHING_KEYWORDS if kw in lower_text]
    matched_urgency_kws = [kw for kw in URGENCY_KEYWORDS if kw in lower_text]
    matched_financial_kws = [kw for kw in FINANCIAL_KEYWORDS if kw in lower_text]
    
    # Identify specific URLs and their flags
    urls = extract_urls(norm_text)
    url_details = []
    for u in urls:
        url_details.append({
            "url": u,
            "is_ip": is_ip_url(u),
            "is_shortened": is_shortened_url(u),
            "suspicious_tld": has_suspicious_tld(u)
        })
        
    return {
        "stats": stats,
        "matched_phishing_keywords": matched_phishing_kws,
        "matched_urgency_keywords": matched_urgency_kws,
        "matched_financial_keywords": matched_financial_kws,
        "url_details": url_details,
        "has_ip_urls": any(u["is_ip"] for u in url_details),
        "has_shorteners": any(u["is_shortened"] for u in url_details),
        "has_suspicious_tlds": any(u["suspicious_tld"] for u in url_details),
        "high_uppercase": stats["uppercase_ratio"] > 0.3 and stats["char_length"] > 30,
        "high_exclamation": stats["exclamation_count"] >= 3
    }
