"""Streamlit Web Application for Phishing Email Detection."""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
import streamlit as st

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.preprocessing import load_and_validate_dataset
from src.predict import EmailPredictor
from src.train import train_and_evaluate
from data.generate_dataset import generate_dataset

# ----------------- Page Configuration & Styling -----------------
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern cybersecurity styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #6c757d;
        margin-bottom: 25px;
    }
    .status-card {
        padding: 24px;
        border-radius: 12px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .status-phish {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        border-left: 8px solid #d32f2f;
    }
    .status-safe {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-left: 8px solid #2e7d32;
    }
    .badge-chip {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 16px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 3px;
    }
    .badge-danger {
        background-color: #ffcdd2;
        color: #b71c1c;
        border: 1px solid #ef9a9a;
    }
    .badge-warning {
        background-color: #ffe0b2;
        color: #e65100;
        border: 1px solid #ffcc80;
    }
    .badge-success {
        background-color: #c8e6c9;
        color: #1b5e20;
        border: 1px solid #a5d6a7;
    }
    .metric-container {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a237e;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #757575;
        text-transform: uppercase;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Preset Email Samples -----------------
PRESETS = {
    "Select an example template...": "",
    "🚨 Urgent Bank Account Locked (Phishing)": (
        "Subject: URGENT: Your Chase Bank Online Access is Suspended\n\n"
        "Dear Customer,\n\n"
        "We detected 3 unauthorized login attempts to your account from an unrecognized IP address (185.220.101.5).\n"
        "Your debit card and online transactions have been temporarily frozen for your security.\n\n"
        "Please verify your identity and confirm your account password immediately by clicking below:\n"
        "http://192.168.1.100/chase-security-verify\n\n"
        "WARNING: Failure to verify your account within 24 hours will result in permanent account termination.\n\n"
        "Thank you,\nChase Fraud Prevention Department"
    ),
    "💳 Netflix Billing Payment Failed (Phishing)": (
        "Subject: Action Required: Update your Netflix payment method\n\n"
        "Hi valued member,\n\n"
        "We were unable to process your monthly subscription payment of $19.99 for your Netflix account.\n"
        "Your streaming access will be suspended within 48 hours unless your billing information is updated.\n\n"
        "Click here to update your credit card details:\n"
        "http://netflix-billing-update.top/card-auth\n\n"
        "Happy streaming,\nThe Netflix Team"
    ),
    "🪙 Crypto Airdrop & Wallet Verification (Phishing)": (
        "Subject: You have received 2.50 ETH ($7,500 USD) Airdrop!\n\n"
        "Congratulations! Your decentralized wallet has been randomly selected for our Web3 Community Grant.\n\n"
        "To claim your tokens before the 12-hour expiration window closes, connect your wallet here:\n"
        "http://bit.ly/claim-crypto-airdrop\n\n"
        "Enter your secret recovery phrase to verify ownership and claim the funds immediately."
    ),
    "💼 Sprint Planning & Team Meeting (Safe)": (
        "Subject: Sprint Planning & Roadmap Discussion for Q3\n\n"
        "Hi team,\n\n"
        "Hope everyone is having a great week! Just a reminder that our bi-weekly sprint planning meeting is scheduled for tomorrow at 10:30 AM in Conference Room 3.\n\n"
        "Please make sure to update your Jira tickets and review the architecture document prior to the call.\n"
        "Google Meet Link: https://meet.google.com/abc-defg-hij\n\n"
        "Best regards,\nSarah Jenkins\nEngineering Team Lead"
    ),
    "📦 Amazon Order & Shipping Confirmation (Safe)": (
        "Subject: Your Amazon.com order #114-8920194-2849102 has shipped!\n\n"
        "Hello,\n\n"
        "Your package containing 'Ergonomic Bluetooth Keyboard' is on the way and scheduled for delivery on Monday by 8:00 PM.\n\n"
        "You can track your package directly inside the official Amazon app or check your order history on amazon.com.\n\n"
        "Thank you for shopping with us!\nAmazon Customer Support"
    ),
    "📰 Tech Weekly Newsletter (Safe)": (
        "Subject: Python & Machine Learning Weekly - Issue #512\n\n"
        "Welcome to this week's digest of machine learning tutorials and Python releases!\n\n"
        "In this issue:\n"
        "- Optimizing Scikit-learn pipelines for production inference\n"
        "- Understanding precision-recall tradeoffs in imbalanced datasets\n"
        "- 10 useful VS Code extensions for data scientists\n\n"
        "Read the full newsletter online or unsubscribe at any time via your account settings."
    )
}

MODEL_PATH = os.path.join(BASE_DIR, "models", "phishing_detector_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
PLOT_PATH = os.path.join(BASE_DIR, "models", "confusion_matrix.png")
DATA_PATH = os.path.join(BASE_DIR, "data", "emails.csv")


@st.cache_resource
def get_predictor():
    """Cache and load the email predictor model."""
    if not os.path.exists(MODEL_PATH):
        # Auto-train if model does not exist yet
        with st.spinner("Initializing and training baseline Phishing Detection Model..."):
            train_and_evaluate(
                data_path=DATA_PATH,
                model_output_path=MODEL_PATH,
                metrics_output_path=METRICS_PATH,
                plot_output_path=PLOT_PATH
            )
    return EmailPredictor(model_path=MODEL_PATH)


def load_metrics_data():
    """Load cached metrics from JSON."""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ----------------- Sidebar -----------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/security-checked.png", width=70)
    st.markdown("### 🛡️ **CyberShield AI**")
    st.caption("Machine Learning Phishing Protection")
    st.divider()

    st.markdown("#### **Model Status**")
    if os.path.exists(MODEL_PATH):
        st.success("🟢 Model Ready & Active")
    else:
        st.warning("🟡 Model Not Found (Will auto-train)")

    metrics_info = load_metrics_data()
    if metrics_info:
        st.markdown(f"**Algorithm:** `{metrics_info.get('model_type', 'random_forest')}`")
        st.markdown(f"**Test Accuracy:** `{metrics_info.get('accuracy', 0)*100:.1f}%`")
        st.markdown(f"**F1-Score:** `{metrics_info.get('f1_score', 0)*100:.1f}%`")
        st.markdown(f"**Dataset Size:** `{metrics_info.get('dataset_samples', 'N/A')} emails`")

    st.divider()
    st.markdown("#### **Key Capabilities**")
    st.markdown("""
    - 🔍 **TF-IDF NLP Analysis** (Unigrams/Bigrams)
    - 🚩 **Urgency & Coercion Detection**
    - 🌐 **Suspicious URL & IP Scanner**
    - 🕵️ **Shortener & High-Risk TLD Checks**
    - 📊 **Structural & Case Ratio Analysis**
    """)
    st.divider()
    st.caption("Built with Python & Scikit-learn")


# ----------------- Header -----------------
st.markdown('<p class="main-header">🛡️ Phishing Email Detection System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analyze email text for deceptive links, urgency tactics, credential harvesting, and fraudulent patterns using Machine Learning.</p>', unsafe_allow_html=True)

# ----------------- Navigation Tabs -----------------
tab_scan, tab_perf, tab_dataset, tab_guide = st.tabs([
    "🔍 **Email Analyzer**",
    "📊 **Model Performance**",
    "📁 **Dataset & Retrain**",
    "🛡️ **Phishing Defense Guide**"
])


# ==============================================================================
# TAB 1: EMAIL ANALYZER
# ==============================================================================
with tab_scan:
    col_input, col_meta = st.columns([7, 3])
    
    with col_input:
        # Sample selection
        selected_preset = st.selectbox(
            "Quickly load a sample email template or paste your own below:",
            options=list(PRESETS.keys())
        )
        
        default_text = PRESETS[selected_preset] if selected_preset else ""
        
        email_content = st.text_area(
            "Email Subject and Content:",
            value=default_text,
            height=240,
            placeholder="Paste raw email subject, headers, and body here..."
        )
        
        col_btn1, col_btn2 = st.columns([3, 7])
        with col_btn1:
            analyze_clicked = st.button("🔍 **Check Email**", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("Clear Input", use_container_width=False):
                st.rerun()

    with col_meta:
        st.markdown("#### **Detection Checklist**")
        st.info("""
        **What the model looks for:**
        1. **Deceptive URLs**: IP addresses, URL shorteners, fake domains.
        2. **Urgency Tactics**: 'Account suspended', 'Within 24 hours', 'Act now'.
        3. **Financial Coercion**: Fake invoices, wire transfers, crypto airdrops.
        4. **Structural Anomalies**: Excessive caps, unusual punctuation, HTML forms.
        """)

    # Prediction Execution
    if analyze_clicked or (email_content and selected_preset != "Select an example template..."):
        if not email_content.strip():
            st.warning("⚠️ Please enter or paste some email text before analyzing.")
        else:
            predictor = get_predictor()
            result = predictor.predict(email_content)
            
            st.divider()
            
            # Main Result Banner
            is_phish = result["is_phishing"]
            conf_pct = result["confidence_percent"]
            risk_lvl = result["risk_level"]
            
            if is_phish:
                st.markdown(f"""
                <div class="status-card status-phish">
                    <h2 style="color: #b71c1c; margin:0;">🔴 PHISHING DETECTED ({risk_lvl})</h2>
                    <p style="font-size: 1.15rem; color: #5f2120; margin-top: 6px; margin-bottom: 0;">
                        <b>Confidence: {conf_pct}</b> — This email exhibits strong characteristics of a fraudulent or phishing attack.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-card status-safe">
                    <h2 style="color: #1b5e20; margin:0;">🟢 SAFE / LEGITIMATE EMAIL ({risk_lvl})</h2>
                    <p style="font-size: 1.15rem; color: #1e4620; margin-top: 6px; margin-bottom: 0;">
                        <b>Confidence: {conf_pct}</b> — No significant phishing or coercion indicators detected.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # Confidence Progress Bar
            prob_phish = result["phishing_probability"]
            st.write(f"**Phishing Risk Score:** `{prob_phish * 100:.1f}%`")
            st.progress(prob_phish)

            # Key Reasons & Factors
            st.markdown("### 📋 **Analysis Summary & Reasons**")
            for reason in result["reasons"]:
                if is_phish:
                    st.markdown(f"- ⚠️ **{reason}**")
                else:
                    st.markdown(f"- ✅ **{reason}**")

            # Detailed Feature Inspector
            feat = result["features"]
            stats = feat["stats"]

            st.markdown("### 🔬 **Deep Inspection & Extracted Features**")
            
            col_f1, col_f2, col_f3, col_f4 = st.columns(4)
            with col_f1:
                st.markdown(f"""
                <div class="metric-container">
                    <div class="metric-label">Extracted URLs</div>
                    <div class="metric-value">{stats['url_count']}</div>
                </div>
                """, unsafe_allow_html=True)
            with col_f2:
                st.markdown(f"""
                <div class="metric-container">
                    <div class="metric-label">Phishing Keywords</div>
                    <div class="metric-value">{stats['suspicious_keyword_count']}</div>
                </div>
                """, unsafe_allow_html=True)
            with col_f3:
                st.markdown(f"""
                <div class="metric-container">
                    <div class="metric-label">Urgency Markers</div>
                    <div class="metric-value">{stats['urgency_keyword_count']}</div>
                </div>
                """, unsafe_allow_html=True)
            with col_f4:
                st.markdown(f"""
                <div class="metric-container">
                    <div class="metric-label">Uppercase Ratio</div>
                    <div class="metric-value">{stats['uppercase_ratio']*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            st.write("")
            
            # Highlighted Keywords Breakdown
            if feat["matched_phishing_keywords"] or feat["matched_urgency_keywords"] or feat["matched_financial_keywords"]:
                st.markdown("#### 🏷️ **Triggered Threat Keywords**")
                badges_html = ""
                for kw in feat["matched_phishing_keywords"]:
                    badges_html += f'<span class="badge-chip badge-danger">🚨 Phishing: {kw}</span>'
                for kw in feat["matched_urgency_keywords"]:
                    badges_html += f'<span class="badge-chip badge-warning">⏳ Urgency: {kw}</span>'
                for kw in feat["matched_financial_keywords"]:
                    badges_html += f'<span class="badge-chip badge-warning">💰 Financial: {kw}</span>'
                st.markdown(badges_html, unsafe_allow_html=True)
                st.write("")

            # URL Analysis Details
            if feat["url_details"]:
                st.markdown("#### 🌐 **URL Link Security Inspection**")
                url_data = []
                for u in feat["url_details"]:
                    flags = []
                    if u["is_ip"]:
                        flags.append("🚨 IP Address Host")
                    if u["is_shortened"]:
                        flags.append("⚠️ Shortened URL")
                    if u["suspicious_tld"]:
                        flags.append("⚠️ High-Risk TLD")
                    if not flags:
                        flags.append("✅ Standard Domain")
                    
                    url_data.append({
                        "Extracted URL": u["url"],
                        "Risk Assessment": ", ".join(flags)
                    })
                st.table(pd.DataFrame(url_data))


# ==============================================================================
# TAB 2: MODEL PERFORMANCE
# ==============================================================================
with tab_perf:
    st.markdown("### 📊 **Model Evaluation & Performance Metrics**")
    st.write("Performance measured on an unseen stratified test set (20% split) with Scikit-learn.")
    
    metrics = load_metrics_data()
    
    if not metrics:
        st.info("Metrics not found. Training model to generate evaluation report...")
        with st.spinner("Training baseline model..."):
            metrics = train_and_evaluate()
            st.rerun()

    # Metric Cards
    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    with m_col1:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">Accuracy</div>
            <div class="metric-value">{metrics['accuracy']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col2:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">Precision</div>
            <div class="metric-value">{metrics['precision']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col3:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">Recall</div>
            <div class="metric-value">{metrics['recall']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col4:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">F1-Score</div>
            <div class="metric-value">{metrics['f1_score']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col5:
        cv_f1 = metrics.get('cv_f1_mean', metrics['f1_score']) * 100
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">5-Fold CV F1</div>
            <div class="metric-value">{cv_f1:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    # Confusion Matrix & Classification Report side by side
    col_cm, col_cr = st.columns([1, 1])

    with col_cm:
        st.markdown("#### 🎯 **Confusion Matrix**")
        if os.path.exists(PLOT_PATH):
            st.image(PLOT_PATH, caption="Confusion Matrix on Test Split", use_container_width=True)
        else:
            cm = metrics["confusion_matrix"]
            st.write(f"**True Negatives (Safe):** {cm['tn']} | **False Positives:** {cm['fp']}")
            st.write(f"**False Negatives:** {cm['fn']} | **True Positives (Phishing):** {cm['tp']}")

    with col_cr:
        st.markdown("#### 📑 **Detailed Classification Report**")
        cr = metrics.get("classification_report", {})
        if cr:
            cr_data = {
                "Category": ["Safe Emails (0)", "Phishing Emails (1)", "Weighted Average"],
                "Precision": [
                    f"{cr.get('Safe', {}).get('precision', 0)*100:.1f}%",
                    f"{cr.get('Phishing', {}).get('precision', 0)*100:.1f}%",
                    f"{cr.get('weighted avg', {}).get('precision', 0)*100:.1f}%"
                ],
                "Recall": [
                    f"{cr.get('Safe', {}).get('recall', 0)*100:.1f}%",
                    f"{cr.get('Phishing', {}).get('recall', 0)*100:.1f}%",
                    f"{cr.get('weighted avg', {}).get('recall', 0)*100:.1f}%"
                ],
                "F1-Score": [
                    f"{cr.get('Safe', {}).get('f1-score', 0)*100:.1f}%",
                    f"{cr.get('Phishing', {}).get('f1-score', 0)*100:.1f}%",
                    f"{cr.get('weighted avg', {}).get('f1-score', 0)*100:.1f}%"
                ],
                "Support (Count)": [
                    cr.get('Safe', {}).get('support', '-'),
                    cr.get('Phishing', {}).get('support', '-'),
                    cr.get('weighted avg', {}).get('support', '-')
                ]
            }
            st.dataframe(pd.DataFrame(cr_data), hide_index=True, use_container_width=True)

        st.markdown("#### ⚙️ **Model Architecture Details**")
        st.markdown(f"""
        - **Algorithm**: `{metrics.get('model_type', 'Random Forest')}`
        - **Total Dataset Size**: `{metrics.get('dataset_samples', 'N/A')}` samples
        - **Training Set Split**: `{metrics.get('train_samples', 'N/A')}` samples (80%)
        - **Testing Set Split**: `{metrics.get('test_samples', 'N/A')}` samples (20%)
        - **Reproducibility**: Seed `random_state={metrics.get('random_state', 42)}`
        """)


# ==============================================================================
# TAB 3: DATASET & RETRAINING
# ==============================================================================
with tab_dataset:
    st.markdown("### 📁 **Dataset Management & Live Retraining**")
    st.write("Inspect existing dataset or upload your own CSV to retrain the Scikit-learn model.")

    if os.path.exists(DATA_PATH):
        df_current = pd.read_csv(DATA_PATH)
        phish_cnt = sum(df_current["label"].str.lower() == "phishing") if "label" in df_current else 0
        safe_cnt = sum(df_current["label"].str.lower() == "safe") if "label" in df_current else 0

        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.metric("Total Emails in Dataset", len(df_current))
        with col_d2:
            st.metric("Phishing Emails", phish_cnt)
        with col_d3:
            st.metric("Safe Emails", safe_cnt)

        st.markdown("#### **Dataset Preview**")
        st.dataframe(df_current.head(10), use_container_width=True)

    st.divider()
    st.markdown("#### 🚀 **Train / Retrain Model**")
    
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        algo_choice = st.selectbox(
            "Select Machine Learning Algorithm:",
            options=["random_forest", "logistic_regression", "gradient_boosting"],
            format_func=lambda x: {
                "random_forest": "Random Forest Classifier (Ensemble)",
                "logistic_regression": "Logistic Regression (L2 Regularized)",
                "gradient_boosting": "Gradient Boosting Classifier"
            }[x]
        )
    with col_opt2:
        seed_choice = st.number_input("Random State Seed:", min_value=1, max_value=9999, value=42)

    # Custom CSV upload
    uploaded_file = st.file_uploader("Upload Custom CSV Dataset (Optional):", type=["csv"])
    
    if st.button("🚀 Train Model Now", type="primary"):
        target_csv = DATA_PATH
        if uploaded_file is not None:
            # Save uploaded CSV
            temp_custom_path = os.path.join(BASE_DIR, "data", "custom_uploaded_emails.csv")
            with open(temp_custom_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            target_csv = temp_custom_path
            st.success(f"Custom dataset uploaded successfully!")

        with st.spinner("Training Scikit-learn Pipeline and computing cross-validation..."):
            try:
                new_metrics = train_and_evaluate(
                    data_path=target_csv,
                    model_output_path=MODEL_PATH,
                    metrics_output_path=METRICS_PATH,
                    plot_output_path=PLOT_PATH,
                    model_type=algo_choice,
                    random_state=seed_choice
                )
                # Clear cached predictor so it reloads the new model
                st.cache_resource.clear()
                st.success(f"🎉 Model retrained successfully! Test Accuracy: {new_metrics['accuracy']*100:.1f}%, F1: {new_metrics['f1_score']*100:.1f}%")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Training failed: {str(e)}")


# ==============================================================================
# TAB 4: PHISHING DEFENSE GUIDE
# ==============================================================================
with tab_guide:
    st.markdown("### 🛡️ **Phishing Defense & Threat Awareness Guide**")
    st.markdown("""
    Phishing is the most prevalent initial attack vector used by cyber adversaries. Attackers use psychological manipulation (social engineering) rather than technical exploits to trick victims into revealing sensitive credentials, transferring money, or installing malware.
    """)

    col_g1, col_g2 = st.columns(2)
    
    with col_g1:
        st.markdown("#### 🚩 **Common Red Flags to Watch For**")
        st.markdown("""
        - ⚠️ **Artificial Urgency**: Deadlines like *"Within 24 hours"* or *"Account will be suspended immediately"* designed to induce panic and bypass logical thinking.
        - 🌐 **Mismatched / Suspicious URLs**: Hyperlinks displaying text like `chase.com` that point to IP addresses (`http://192.168.1.1/login`) or weird TLDs (`.xyz`, `.top`, `.click`).
        - 🔒 **Requests for Sensitive Credentials**: Legitimate institutions (banks, IT support, PayPal) will **never** ask you to email your password, SSN, or PIN.
        - 💰 **Unsolicited Invoices & Prize Claims**: Unexpected receipts for Norton/Geek Squad or lottery winnings you never entered.
        - 👔 **Executive Impersonation (CEO Fraud)**: Fake emails from leadership asking you to purchase gift cards or execute urgent wire transfers.
        """)

    with col_g2:
        st.markdown("#### 🛡️ **Best Practices for Email Safety**")
        st.markdown("""
        1. **Hover Before Clicking**: Always inspect the destination URL before clicking any link.
        2. **Navigate Independently**: Never log in via an email link. Open a new browser tab and type the official website address directly.
        3. **Enable Multi-Factor Authentication (MFA)**: MFA protects your account even if your password is compromised.
        4. **Verify Out-of-Band**: If a colleague or supervisor asks for wire transfers or gift cards, call or Slack them directly to verify.
        5. **Report Suspicious Emails**: Forward suspicious messages to your organization's security team.
        """)
