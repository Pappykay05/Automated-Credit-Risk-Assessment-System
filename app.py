import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


st.set_page_config(
    page_title="FinScore | Credit Risk Intelligence",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
        background-color: #F8FAFC;
    }
    
    .stApp {
        background-color: #F8FAFC;
    }

    /* Minimalist Header Banner */
    .top-header {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 1.8rem 2rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04);
        margin-bottom: 2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .top-header h1 {
        font-weight: 700;
        margin: 0;
        font-size: 1.8rem;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    
    .top-header p {
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
        color: #64748B;
    }

    .system-badge {
        background-color: #F1F5F9;
        color: #334155;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        border: 1px solid #CBD5E1;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    
    .content-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.03);
        margin-bottom: 1.5rem;
    }

    .card-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 1rem;
        letter-spacing: -0.01em;
    }

    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: left;
    }

    .metric-card-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        font-weight: 600;
        color: #64748B;
        letter-spacing: 0.05em;
    }

    .metric-card-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.2rem;
    }

    /* Refined Status Indicators */
    .badge-approved {
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        font-size: 1.1rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    .badge-review {
        background-color: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        font-size: 1.1rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    .badge-rejected {
        background-color: #FFF1F2;
        color: #BE123C;
        border: 1px solid #FECDD3;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        font-size: 1.1rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    .stButton button {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.4rem !important;
        border: none !important;
        font-size: 0.9rem !important;
        transition: all 0.15s ease-in-out !important;
    }

    .stButton button:hover {
        background-color: #334155 !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15) !important;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* Hide Streamlit footer & default menu clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# MODEL LOAD & INFERENCE LOGIC
@st.cache_resource
def load_trained_pipeline():
    try:
        model_path = "modelbb.pkl"
        if os.path.exists(model_path):
            pipeline = joblib.load(model_path)
            return pipeline
        else:
            st.error("Model pickle 'modelbb.pkl' not found. Please ensure notebook execution was completed.")
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

pipeline = load_trained_pipeline()

def preprocess_and_engineer_input(input_dict):
    df = pd.DataFrame([input_dict])
    
    # Feature Engineering
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["EMI"] = df["LoanAmount"] / (df["Loan_Amount_Term"].replace(0, np.nan))
    df["BalanceIncome"] = df["TotalIncome"] - (df["EMI"] * 1000)
    df["LoanAmountLog"] = np.log1p(df["LoanAmount"])
    df["TotalIncomeLog"] = np.log1p(df["TotalIncome"])
    df["DebtToIncome"] = df["LoanAmount"] / (df["TotalIncome"] + 1e-6)
    df["IncomePerDependent"] = df["TotalIncome"] / (df["Dependents"].fillna(0) + 1)
    df["CreditWorthiness"] = df["Credit_History"].fillna(0) * df["TotalIncome"]
    df["IncomeLoanInteraction"] = df["TotalIncome"] * df["LoanAmount"]
    df["ApplicantIncomeLog"] = np.log1p(df["ApplicantIncome"])
    
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

# NAVIGATION CONSTANTS
NAV_ASSESSMENT = "Credit Assessment Engine"
NAV_ANALYTICS = "Research Analytics & Reports"

# Sidebar
with st.sidebar:
    st.markdown("### FinScore Risk Engine")
    st.caption("Credit Decision Support System")
    st.markdown("---")
    
    app_mode = st.radio(
        "Navigation",
        [NAV_ASSESSMENT, NAV_ANALYTICS]
    )

    st.markdown("---")
    st.markdown("#### Threshold Controls")
    approve_threshold = st.slider("Min Approval Prob (%)", 50, 90, 65, step=5) / 100.0
    pod_warn_threshold = st.slider("Max PoD Limit (%)", 10, 50, 35, step=5) / 100.0

    st.markdown("---")

# header section
st.markdown("""
<div class="top-header">
    <div>
        <h1>FinScore Loan Management System</h1>
        <p>Automated Credit Risk Analytics & Real-Time Decision Engine</p>
    </div>
</div>
""", unsafe_allow_html=True)


if app_mode == NAV_ASSESSMENT:
    
    # Preset Selection Section
    st.markdown("<div class=\"card-title\">Quick Profile Selector</div>", unsafe_allow_html=True)
    col_p1, col_p2, col_p3 = st.columns(3)
    preset_choice = None
    with col_p1:
        if st.button("Prime Profile (Low Risk)", use_container_width=True):
            preset_choice = "prime"
    with col_p2:
        if st.button("Borderline Profile (Moderate Risk)", use_container_width=True):
            preset_choice = "borderline"
    with col_p3:
        if st.button("Subprime Profile (High Risk)", use_container_width=True):
            preset_choice = "subprime"
            
    # Default values based on preset choice
    if preset_choice == "prime":
        d_gender, d_married, d_dep, d_edu, d_emp, d_prop = "Male", "Yes", 0, "Graduate", "No", "Semiurban"
        d_app_inc, d_co_inc, d_loan_amt, d_term, d_credit = 6500, 2500, 120.0, 360, 1.0
    elif preset_choice == "borderline":
        d_gender, d_married, d_dep, d_edu, d_emp, d_prop = "Female", "Yes", 2, "Graduate", "No", "Urban"
        d_app_inc, d_co_inc, d_loan_amt, d_term, d_credit = 3500, 1000, 160.0, 360, 1.0
    elif preset_choice == "subprime":
        d_gender, d_married, d_dep, d_edu, d_emp, d_prop = "Male", "No", 3, "Not Graduate", "Yes", "Rural"
        d_app_inc, d_co_inc, d_loan_amt, d_term, d_credit = 2200, 0, 200.0, 360, 0.0
    else:
        d_gender, d_married, d_dep, d_edu, d_emp, d_prop = "Male", "Yes", 1, "Graduate", "No", "Semiurban"
        d_app_inc, d_co_inc, d_loan_amt, d_term, d_credit = 5000, 1500, 140.0, 360, 1.0

    st.markdown("<br>", unsafe_allow_html=True)

    with st.form("assessment_form"):
        st.markdown("<div class=\"card-title\">Applicant Details & Financial Inputs</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### Socioeconomic Attributes")
            gender = st.selectbox("Gender", ["Male", "Female"], index=0 if d_gender == "Male" else 1)
            married = st.selectbox("Marital Status", ["Yes", "No"], index=0 if d_married == "Yes" else 1)
            dependents = st.selectbox("Dependents Count", [0, 1, 2, 3], index=d_dep)
            education = st.selectbox("Education Level", ["Graduate", "Not Graduate"], index=0 if d_edu == "Graduate" else 1)
            self_employed = st.selectbox("Self Employed", ["No", "Yes"], index=0 if d_emp == "No" else 1)
            property_area = st.selectbox("Property Location", ["Urban", "Semiurban", "Rural"], 
                                         index=["Urban", "Semiurban", "Rural"].index(d_prop))
            
        with col2:
            st.markdown("##### Financial Metrics")
            app_income = st.number_input("Applicant Monthly Income ($)", min_value=0, value=d_app_inc, step=500)
            coapp_income = st.number_input("Co-Applicant Monthly Income ($)", min_value=0, value=d_co_inc, step=500)
            loan_amount = st.number_input("Loan Amount Requested ($ In Thousands)", min_value=10.0, value=d_loan_amt, step=5.0)
            loan_term = st.selectbox("Loan Duration (Months)", [120, 180, 240, 360, 480], index=3)
            credit_history = st.selectbox("Credit History", [1.0, 0.0], 
                                          format_func=lambda x: "1.0 • Meets Guidelines (Clean History)" if x == 1.0 else "0.0 • History of Default / No Record",
                                          index=0 if d_credit == 1.0 else 1)

        submit_button = st.form_submit_button("Run Risk Assessment & Predict")

    # RESULTS DISPLAY SECTION
    if submit_button or preset_choice is not None:
        raw_input = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "Property_Area": property_area,
            "ApplicantIncome": app_income,
            "CoapplicantIncome": coapp_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history
        }
        
        feature_df = preprocess_and_engineer_input(raw_input)
        
        if pipeline is not None:
            prob_approve = pipeline.predict_proba(feature_df)[:, 1][0]
            pod_score = 1.0 - prob_approve
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div class=\"card-title\">Assessment Output & Decision Recommendation</div>", unsafe_allow_html=True)
            
            res_col1, res_col2 = st.columns([1.2, 1])
            
            with res_col1:
                if prob_approve >= approve_threshold and pod_score <= pod_warn_threshold:
                    st.markdown("""
                    <div class="badge-approved">
                        <span>✓</span>
                        <div>
                            <strong>RECOMMENDED FOR APPROVAL</strong>
                            <div style="font-size: 0.85rem; font-weight: 400; color: #047857; margin-top: 2px;">
                                Applicant satisfies creditworthiness criteria and low default probability thresholds.
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                elif pod_score > pod_warn_threshold and prob_approve >= 0.45:
                    st.markdown("""
                    <div class="badge-review">
                        <span>!</span>
                        <div>
                            <strong>MANUAL CREDIT REVIEW REQUIRED</strong>
                            <div style="font-size: 0.85rem; font-weight: 400; color: #B45309; margin-top: 2px;">
                                Moderate risk metrics detected. Manual underwriting review is advised.
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="badge-rejected">
                        <span>✕</span>
                        <div>
                            <strong>APPLICATION REJECTED</strong>
                            <div style="font-size: 0.85rem; font-weight: 400; color: #BE123C; margin-top: 2px;">
                                Elevated default probability exceeds institution risk tolerance limits.
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Financial Ratios Metrics Grid
                m1, m2, m3, m4 = st.columns(4)
                tot_inc = feature_df["TotalIncome"].iloc[0]
                emi_val = feature_df["EMI"].iloc[0] * 1000
                dti_val = feature_df["DebtToIncome"].iloc[0] * 100
                bal_val = feature_df["BalanceIncome"].iloc[0]
                
                m1.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Total Household Income</div>
                    <div class="metric-card-val">${tot_inc:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)

                m2.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Est. Monthly EMI</div>
                    <div class="metric-card-val">${emi_val:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)

                m3.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Disposable Balance</div>
                    <div class="metric-card-val">${bal_val:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)

                m4.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-label">Debt-To-Income</div>
                    <div class="metric-card-val">{dti_val:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with res_col2:
                st.markdown("##### Probability Breakdown")
                
                credit_score_sim = int(300 + (prob_approve * 550))
                
                st.progress(float(prob_approve), text=f"Approval Score: {prob_approve*100:.1f}%")
                st.progress(float(pod_score), text=f"Probability of Default (PoD): {pod_score*100:.1f}%")
                
                st.markdown(f"""
                <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 0.8rem 1rem; border-radius: 8px; margin-top: 1rem;">
                    <span style="font-size: 0.8rem; text-transform: uppercase; font-weight: 600; color: #64748B;">Simulated Credit Score</span>
                    <div style="font-size: 1.6rem; font-weight: 700; color: #0F172A; margin-top: 2px;">
                        {credit_score_sim} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">/ 850 ({'Prime' if credit_score_sim >= 700 else 'Subprime'})</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Risk Factor Chart (Clean Slate/Charcoal Styling)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("##### Key Risk Factor Evaluation")
            
            indicators = {
                "Credit History Compliance": 90 if credit_history == 1.0 else 15,
                "Income Capacity Index": min(100, int((tot_inc / 8000) * 100)),
                "Debt Burden Safety": max(0, 100 - int(dti_val * 2)),
                "Disposable Balance Margin": min(100, max(0, int((bal_val / 5000) * 100)))
            }
            
            fig_ind, ax_ind = plt.subplots(figsize=(8, 2.8), facecolor='#FFFFFF')
            ax_ind.set_facecolor('#FFFFFF')
            names = list(indicators.keys())
            values = list(indicators.values())
            colors = ["#334155" if v >= 60 else "#64748B" if v >= 40 else "#94A3B8" for v in values]
            
            bars = ax_ind.barh(names, values, color=colors, height=0.45)
            ax_ind.set_xlim(0, 100)
            ax_ind.set_xlabel("Health Index Score (%)", fontsize=9, color="#64748B")
            ax_ind.tick_params(colors="#334155", labelsize=9)
            
            for bar in bars:
                w = bar.get_width()
                ax_ind.text(w + 2, bar.get_y() + bar.get_height()/2, f"{int(w)}%", va='center', fontsize=9, fontweight='600', color='#0F172A')
            
            sns.despine(left=True, bottom=True, ax=ax_ind)
            plt.tight_layout()
            st.pyplot(fig_ind)

# PAGE 2: RESEARCH ANALYTICS & REPORTS
elif app_mode == NAV_ANALYTICS:
    st.markdown("<div class=\"card-title\">Supervised Learning Model Benchmarks</div>", unsafe_allow_html=True)
    st.caption("Empirical performance evaluated across 5-Fold Stratified Cross-Validation on 614 historical application records.")

    summary_data = {
        "Algorithm": ["SVM", "Random Forest", "Tuned Random Forest", "Stacking Ensemble", "Gradient Boosting", "XGBoost", "LightGBM", "Logistic Regression", "Decision Tree"],
        "Test Accuracy": ["87.80%", "86.99%", "84.55%", "83.74%", "82.93%", "81.30%", "81.30%", "81.30%", "80.49%"],
        "Precision": ["88.04%", "88.76%", "88.37%", "83.51%", "86.36%", "89.74%", "86.90%", "83.70%", "90.67%"],
        "Recall": ["95.29%", "92.94%", "90.36%", "95.29%", "89.41%", "82.35%", "85.88%", "90.59%", "80.00%"],
        "F1 Score": ["0.9153", "0.9080", "0.8935", "0.8901", "0.8786", "0.8589", "0.8639", "0.8701", "0.8500"],
        "ROC-AUC": ["0.8421", "0.8362", "0.8446", "0.8285", "0.8319", "0.8520", "0.8176", "0.8127", "0.8412"],
        "5-Fold CV AUC": ["0.7402", "0.7791", "0.7781", "0.7188", "0.7727", "0.7389", "0.7397", "0.6958", "0.7392"]
    }
    
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class=\"card-title\">Publication Asset Gallery (300 DPI)</div>", unsafe_allow_html=True)

    fig_tabs = st.tabs([
        "Target Distribution", "Categorical Features", "Correlation Heatmap",
        "Confusion Matrices", "ROC Curves", "Model Benchmarks", "Feature Importances"
    ])

    with fig_tabs[0]:
        if os.path.exists("figures/01_target_distribution.png"):
            st.image("figures/01_target_distribution.png", caption="Fig 1: Target Variable Imbalance (Loan Status)", use_container_width=True)
    with fig_tabs[1]:
        if os.path.exists("figures/02_categorical_features.png"):
            st.image("figures/02_categorical_features.png", caption="Fig 2: Demographic Attributes Breakdown", use_container_width=True)
    with fig_tabs[2]:
        if os.path.exists("figures/04_correlation_heatmap.png"):
            st.image("figures/04_correlation_heatmap.png", caption="Fig 3: Feature Correlation Matrix Heatmap", use_container_width=True)
    with fig_tabs[3]:
        if os.path.exists("figures/05_confusion_matrices.png"):
            st.image("figures/05_confusion_matrices.png", caption="Fig 4: Grid of Baseline Confusion Matrices", use_container_width=True)
    with fig_tabs[4]:
        if os.path.exists("figures/06_roc_curves_comparison.png"):
            st.image("figures/06_roc_curves_comparison.png", caption="Fig 5: Combined Receiver Operating Characteristic (ROC) Curves", use_container_width=True)
    with fig_tabs[5]:
        if os.path.exists("figures/08_model_performance_comparison.png"):
            st.image("figures/08_model_performance_comparison.png", caption="Fig 6: Model Performance Comparison Bar Plot", use_container_width=True)
    with fig_tabs[6]:
        if os.path.exists("figures/09_feature_importances.png"):
            st.image("figures/09_feature_importances.png", caption="Fig 7: Feature Importance Ranking (Gini Gain)", use_container_width=True)
