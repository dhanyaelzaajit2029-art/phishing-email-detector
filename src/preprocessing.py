"""Preprocessing and text cleaning utilities for Phishing Email Detection."""

import re
import unicodedata
from typing import List, Tuple, Union, Optional
import pandas as pd
import numpy as np

# Common URL Shortener domains frequently abused in phishing
URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "is.gd", "ow.ly", "buff.ly", 
    "adf.ly", "goo.gl", "bitly.com", "tiny.cc", "rebrand.ly", 
    "cutt.ly", "soo.gd", "s.id", "trib.al", "qr.ae"
}

# High-risk / suspicious top-level domains frequently seen in spam/phishing campaigns
SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".work", ".click", ".loan", ".gq", ".cf", ".tk", 
    ".ml", ".buzz", ".rest", ".fit", ".live", ".support", ".accountant",
    ".bid", ".stream", ".download", ".racing", ".win", ".party", ".date"
}

# Regex Patterns
URL_REGEX = re.compile(
    r'(?:https?:\/\/|www\d{0,3}[.]|[a-zA-Z0-9.\-]+[.][a-zA-Z]{2,4}\/)(?:[^\s()<>]+|\(([^\s()<>]+|(\([^\s()<>]+\)))\))+(?:\(([^\s()<>]+|(\([^\s()<>]+\)))\)|[^\s`!()\[\]{};:\'\".,<>?«»“”‘’])',
    re.IGNORECASE
)
IP_REGEX = re.compile(r'https?:\/\/(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:\/[^\s]*)?', re.IGNORECASE)
EMAIL_REGEX = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+', re.IGNORECASE)
HTML_TAG_REGEX = re.compile(r'<[^>]+>', re.IGNORECASE)


def normalize_text(text: Union[str, float, None]) -> str:
    """Clean and normalize raw text string."""
    if text is None or pd.isna(text):
        return ""
    if not isinstance(text, str):
        text = str(text)
    
    # Normalize unicode characters
    text = unicodedata.normalize("NFKD", text)
    
    # Normalize excessive newlines and whitespace
    text = re.sub(r'[\r\n\t]+', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    
    return text.strip()


def extract_urls(text: str) -> List[str]:
    """Extract all URLs found in the text."""
    if not text:
        return []
    matches = URL_REGEX.findall(text)
    # URL_REGEX with groups might return tuples; reconstruct or findall directly
    # Use re.finditer for clean full-match strings
    urls = [m.group(0) for m in URL_REGEX.finditer(text)]
    ip_urls = [m.group(0) for m in IP_REGEX.finditer(text)]
    return list(set(urls + ip_urls))


def is_ip_url(url: str) -> bool:
    """Check if the URL hostname is an IPv4 address."""
    return bool(re.search(r'https?:\/\/(?:\d{1,3}\.){3}\d{1,3}', url, re.IGNORECASE))


def is_shortened_url(url: str) -> bool:
    """Check if URL uses a known URL shortening service."""
    url_lower = url.lower()
    return any(shortener in url_lower for shortener in URL_SHORTENERS)


def has_suspicious_tld(url: str) -> bool:
    """Check if URL ends with or contains suspicious TLD."""
    url_lower = url.lower().split('?')[0].split('#')[0]
    return any(tld in url_lower for tld in SUSPICIOUS_TLDS)


def extract_html_patterns(text: str) -> List[str]:
    """Extract HTML tags or markup snippets from text."""
    if not text:
        return []
    return HTML_TAG_REGEX.findall(text)


def standardize_label(val: Union[str, int, float]) -> Optional[int]:
    """
    Standardize various label formats into binary:
    1 = Phishing (phish, spam, malicious, bad, 1, '1', True)
    0 = Safe (safe, legit, legitimate, ham, normal, good, 0, '0', False)
    """
    if pd.isna(val):
        return None
        
    val_str = str(val).strip().lower()
    
    phishing_keywords = {"1", "1.0", "phishing", "phish", "spam", "malicious", "bad", "fraud", "true", "yes"}
    safe_keywords = {"0", "0.0", "safe", "legit", "legitimate", "ham", "normal", "good", "clean", "false", "no"}
    
    if val_str in phishing_keywords:
        return 1
    if val_str in safe_keywords:
        return 0
    
    # Try integer parsing
    try:
        val_int = int(float(val_str))
        if val_int == 1:
            return 1
        elif val_int == 0:
            return 0
    except ValueError:
        pass
        
    return None


def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """
    Auto-detect text and label column names in a DataFrame.
    """
    cols = [str(c) for c in df.columns]
    
    # 1. Exact / Substring candidate matching
    text_candidates = ["text", "email", "body", "message", "content", "subject", "mail", "description", "data"]
    label_candidates = ["label", "target", "class", "category", "is_phishing", "spam", "type", "verdict", "status", "result"]
    
    detected_text_col = None
    detected_label_col = None
    
    # Check exact matches first
    for col in cols:
        col_clean = col.strip().lower()
        if col_clean in text_candidates:
            detected_text_col = col
            break
            
    for col in cols:
        col_clean = col.strip().lower()
        if col_clean in label_candidates:
            detected_label_col = col
            break
            
    # Check partial / substring matches if not found
    if not detected_text_col:
        for col in cols:
            col_clean = col.strip().lower()
            if any(cand in col_clean for cand in text_candidates):
                detected_text_col = col
                break
                
    if not detected_label_col:
        for col in cols:
            col_clean = col.strip().lower()
            if col != detected_text_col and any(cand in col_clean for cand in label_candidates):
                detected_label_col = col
                break
                
    # Fallbacks based on data characteristics
    if not detected_label_col:
        for col in cols:
            if col != detected_text_col and df[col].nunique() <= 5:
                detected_label_col = col
                break
                
    if not detected_text_col:
        for col in cols:
            if col != detected_label_col:
                detected_text_col = col
                break

    if not detected_text_col or not detected_label_col:
        raise ValueError(f"Could not automatically detect text and label columns from: {cols}. Expected columns like 'text' and 'label'.")

    return detected_text_col, detected_label_col


def load_and_validate_dataset(csv_path_or_file) -> pd.DataFrame:
    """
    Load CSV dataset, validate, clean, and standardize to ['text', 'label'].
    """
    if isinstance(csv_path_or_file, str):
        df = pd.read_csv(csv_path_or_file, encoding_errors="replace")
    else:
        df = pd.read_csv(csv_path_or_file, encoding_errors="replace")
        
    text_col, label_col = detect_columns(df)
    
    # Extract subset
    clean_df = pd.DataFrame()
    clean_df["text"] = df[text_col].astype(str).apply(normalize_text)
    clean_df["label"] = df[label_col].apply(standardize_label)
    
    # Drop missing labels or empty text
    clean_df = clean_df.dropna(subset=["label"])
    clean_df["label"] = clean_df["label"].astype(int)
    clean_df = clean_df[clean_df["text"].str.strip().str.len() > 0]
    
    # Remove duplicate entries if any
    clean_df = clean_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    
    if len(clean_df) < 10:
        raise ValueError(f"Dataset too small ({len(clean_df)} valid rows). Please provide at least 10 valid email samples.")
        
    if clean_df["label"].nunique() < 2:
        raise ValueError("Dataset must contain both Phishing (1) and Safe (0) samples.")
        
    return clean_df
