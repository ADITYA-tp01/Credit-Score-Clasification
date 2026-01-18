"""
Credit Score Classification - Streamlit Application
A premium, modern UI for predicting credit scores using machine learning.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from huggingface_hub import hf_hub_download
import warnings
warnings.filterwarnings('ignore')

# Hugging Face Repository Configuration
HF_REPO_ID = "AdityaaXD/credit-score-classifier"
MODEL_FILES = [
    "models/final_model.pkl",
    "models/scaler.pkl",
    "models/label_encoder.pkl",
    "models/feature_info.pkl",
    "models/onehot_encoder.pkl"
]

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="Credit Score Classifier",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS STYLING ====================
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Dark Theme */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #e0e0e0;
    }
    
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* All text elements - ensure visibility */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        color: #ffffff !important;
    }
    
    label, .stSelectbox label, .stNumberInput label {
        color: #e0e0e0 !important;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d1b69 100%);
        padding: 2rem 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-header h1 {
        color: #00d4ff;
        font-weight: 700;
        font-size: 2.5rem;
        margin: 0;
        text-shadow: 0 0 20px rgba(0, 212, 255, 0.5);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* Card styling - Dark */
    .metric-card {
        background: linear-gradient(145deg, #1a1a2e 0%, #252542 100%);
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 212, 255, 0.2);
        border-color: rgba(0, 212, 255, 0.4);
    }
    
    .metric-card h4 {
        color: #00d4ff !important;
    }
    
    /* Prediction result cards */
    .prediction-good {
        background: linear-gradient(135deg, #0d4d41 0%, #1a6b5c 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
        border: 1px solid #38ef7d;
    }
    
    .prediction-standard {
        background: linear-gradient(135deg, #4a1942 0%, #693b66 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
        border: 1px solid #f093fb;
    }
    
    .prediction-poor {
        background: linear-gradient(135deg, #4a1a1a 0%, #6b2b2b 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
        border: 1px solid #f45c43;
    }
    
    .prediction-text {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 0 15px rgba(255,255,255,0.3);
    }
    
    .prediction-label {
        color: rgba(255,255,255,0.9);
        font-size: 1rem;
        margin-top: 0.5rem;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a14 0%, #1a1a2e 100%);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }
    
    [data-testid="stSidebar"] label {
        color: #e0e0e0 !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #0099cc 100%);
        color: #0a0a14;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.5);
        background: linear-gradient(135deg, #00e5ff 0%, #00b8e6 100%);
    }
    
    /* Form button specifically */
    .stFormSubmitButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #0099cc 100%);
        color: #0a0a14;
        font-weight: 700;
    }
    
    /* Input styling - Dark */
    .stNumberInput input, .stTextInput input {
        background-color: #1a1a2e !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        border: 2px solid #3a3a5c !important;
        transition: all 0.3s ease;
    }
    
    .stNumberInput input:focus, .stTextInput input:focus {
        border-color: #00d4ff !important;
        box-shadow: 0 0 0 3px rgba(0, 212, 255, 0.2) !important;
    }
    
    /* Selectbox styling - Dark */
    .stSelectbox > div > div {
        background-color: #1a1a2e !important;
        color: #ffffff !important;
        border: 2px solid #3a3a5c !important;
        border-radius: 10px !important;
    }
    
    .stSelectbox [data-baseweb="select"] {
        background-color: #1a1a2e;
    }
    
    .stSelectbox [data-baseweb="select"] > div {
        background-color: #1a1a2e;
        color: #ffffff;
    }
    
    /* Tabs styling - Dark */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #1a1a2e;
        padding: 0.5rem;
        border-radius: 12px;
        border: 1px solid #3a3a5c;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
        color: #e0e0e0;
        background-color: transparent;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d4ff 0%, #0099cc 100%);
        color: #0a0a14 !important;
    }
    
    .stTabs button[data-baseweb="tab"] {
        color: #e0e0e0 !important;
    }
    
    .stTabs button[aria-selected="true"] {
        color: #0a0a14 !important;
    }
    
    /* Info box - Dark */
    .info-box {
        background: linear-gradient(145deg, #1a2a3a 0%, #1e3a4a 100%);
        padding: 1rem 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #00d4ff;
        margin: 1rem 0;
        color: #e0e0e0;
    }
    
    /* Metrics styling */
    [data-testid="stMetricValue"] {
        color: #00d4ff !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #e0e0e0 !important;
    }
    
    /* Success/Warning/Error boxes - Dark theme friendly */
    .stSuccess {
        background-color: rgba(56, 239, 125, 0.1) !important;
        color: #38ef7d !important;
        border: 1px solid #38ef7d;
    }
    
    .stWarning {
        background-color: rgba(255, 193, 7, 0.1) !important;
        color: #ffc107 !important;
        border: 1px solid #ffc107;
    }
    
    .stError {
        background-color: rgba(244, 92, 67, 0.1) !important;
        color: #f45c43 !important;
        border: 1px solid #f45c43;
    }
    
    /* Horizontal rule */
    hr {
        border-color: #3a3a5c;
    }
    
    /* Footer - Dark */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #888;
        font-size: 0.9rem;
        border-top: 1px solid #3a3a5c;
        margin-top: 3rem;
    }
    
    /* Form container */
    [data-testid="stForm"] {
        background: linear-gradient(145deg, #1a1a2e 0%, #252542 100%);
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid #3a3a5c;
    }
    
    /* Expander styling - Dark */
    .streamlit-expanderHeader {
        background: linear-gradient(145deg, #1a1a2e 0%, #252542 100%);
        border-radius: 12px;
        font-weight: 600;
        color: #e0e0e0 !important;
    }
    
    /* Spinner text */
    .stSpinner > div {
        color: #00d4ff !important;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==================== LOAD MODELS ====================
@st.cache_resource
def load_models():
    """Load all saved models and encoders from Hugging Face Hub."""
    
    # Download model files from Hugging Face
    model_path = hf_hub_download(repo_id=HF_REPO_ID, filename="models/final_model.pkl")
    scaler_path = hf_hub_download(repo_id=HF_REPO_ID, filename="models/scaler.pkl")
    label_encoder_path = hf_hub_download(repo_id=HF_REPO_ID, filename="models/label_encoder.pkl")
    feature_info_path = hf_hub_download(repo_id=HF_REPO_ID, filename="models/feature_info.pkl")
    onehot_encoder_path = hf_hub_download(repo_id=HF_REPO_ID, filename="models/onehot_encoder.pkl")
    
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    
    with open(label_encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    
    with open(feature_info_path, "rb") as f:
        feature_info = pickle.load(f)
    
    # Get exact feature names expected by model
    model_features = list(model.feature_names_in_) if hasattr(model, 'feature_names_in_') else []
    
    return model, scaler, label_encoder, feature_info, model_features

# ==================== HELPER FUNCTIONS ====================
def create_probability_bar(probabilities, classes):
    """Create a horizontal bar chart for class probabilities."""
    colors = ['#38ef7d', '#f45c43', '#f093fb']  # Good, Poor, Standard
    
    fig = go.Figure(go.Bar(
        x=probabilities,
        y=classes,
        orientation='h',
        marker=dict(
            color=colors[:len(classes)],
            line=dict(color='rgba(255,255,255,0.2)', width=1),
        ),
        text=[f'{p:.1%}' for p in probabilities],
        textposition='auto',
        textfont=dict(color='white', size=14, family='Inter')
    ))
    
    fig.update_layout(
        title={
            'text': 'Prediction Probabilities',
            'font': {'size': 18, 'family': 'Inter', 'color': '#ffffff'}
        },
        xaxis=dict(
            title=dict(text='Probability', font=dict(color='#e0e0e0')),
            tickformat='.0%',
            range=[0, 1],
            gridcolor='rgba(255,255,255,0.1)',
            tickfont=dict(color='#e0e0e0')
        ),
        yaxis=dict(
            title='',
            tickfont=dict(color='#e0e0e0')
        ),
        height=250,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Inter', 'color': '#e0e0e0'}
    )
    return fig

def prepare_features(numerical_inputs, categorical_inputs, scaler, model_features):
    """Prepare features in the exact order expected by the model."""
    
    # Get numerical feature names from scaler
    numerical_cols = list(scaler.feature_names_in_) if hasattr(scaler, 'feature_names_in_') else list(numerical_inputs.keys())
    
    # Scale numerical features
    num_df = pd.DataFrame([{col: numerical_inputs.get(col, 0) for col in numerical_cols}])
    num_scaled = scaler.transform(num_df)
    num_scaled_dict = dict(zip(numerical_cols, num_scaled[0]))
    
    # Build full feature vector matching model's expected features
    feature_vector = []
    
    for feature_name in model_features:
        if feature_name in num_scaled_dict:
            # Numerical feature (scaled)
            feature_vector.append(num_scaled_dict[feature_name])
        elif '_' in feature_name:
            # This is a one-hot encoded feature
            parts = feature_name.rsplit('_', 1)
            if len(parts) == 2:
                cat_name, cat_value = parts[0], parts[1]
                # Check categorical inputs
                for input_cat, input_val in categorical_inputs.items():
                    expected_col_name = f"{input_cat}_{input_val}"
                    if feature_name == expected_col_name:
                        feature_vector.append(1.0)
                        break
                else:
                    # Check if this category's base matches any input
                    matched = False
                    for input_cat, input_val in categorical_inputs.items():
                        if feature_name.startswith(input_cat + '_'):
                            if feature_name == f"{input_cat}_{input_val}":
                                feature_vector.append(1.0)
                            else:
                                feature_vector.append(0.0)
                            matched = True
                            break
                    if not matched:
                        feature_vector.append(0.0)
            else:
                feature_vector.append(0.0)
        else:
            # Unknown feature type
            feature_vector.append(0.0)
    
    return np.array(feature_vector).reshape(1, -1)

# ==================== MAIN APPLICATION ====================
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>💳 Credit Score Classifier</h1>
        <p>Predict credit scores using advanced machine learning algorithms</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load models
    try:
        model, scaler, label_encoder, feature_info, model_features = load_models()
        model_loaded = True
    except Exception as e:
        st.error(f"⚠️ Error loading models: {str(e)}")
        st.info("Please ensure you have internet access to download models from Hugging Face Hub.")
        model_loaded = False
        return
    
    # Extract feature information
    numerical_cols = list(scaler.feature_names_in_) if hasattr(scaler, 'feature_names_in_') else []
    target_classes = feature_info.get('target_classes', ['Good', 'Poor', 'Standard'])
    
    # Determine categorical columns and their options from model features
    categorical_options = {
        'Month': ['January', 'February', 'March', 'April', 'May', 'June', 
                 'July', 'August', 'September', 'October', 'November', 'December'],
        'Occupation': ['Accountant', 'Architect', 'Developer', 'Doctor', 'Engineer',
                      'Entrepreneur', 'Journalist', 'Lawyer', 'Manager', 'Mechanic',
                      'Media_Manager', 'Musician', 'Scientist', 'Teacher', 'Writer', '________'],
        'Credit_Mix': ['Bad', 'Good', 'Standard', '_'],
        'Payment_of_Min_Amount': ['NM', 'No', 'Yes'],
        'Payment_Behaviour': ['High_spent_Large_value_payments', 'High_spent_Medium_value_payments',
                             'High_spent_Small_value_payments', 'Low_spent_Large_value_payments',
                             'Low_spent_Medium_value_payments', 'Low_spent_Small_value_payments',
                             '!@9#%8']
    }
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📊 Model Info", "ℹ️ About"])
    
    with tab1:
        st.markdown("### Enter Customer Information")
        st.markdown('<div class="info-box">Fill in the customer details below to predict their credit score classification.</div>', unsafe_allow_html=True)
        
        # Create input form
        with st.form("prediction_form"):
            # Numerical inputs
            st.markdown("#### 📈 Numerical Features")
            num_cols_ui = st.columns(3)
            numerical_inputs = {}
            
            # Define reasonable defaults and ranges for numerical features
            numerical_defaults = {
                'Age': {'default': 30, 'min': 14, 'max': 100, 'step': 1},
                'Annual_Income': {'default': 50000.0, 'min': 0.0, 'max': 500000.0, 'step': 1000.0},
                'Monthly_Inhand_Salary': {'default': 4000.0, 'min': 0.0, 'max': 50000.0, 'step': 100.0},
                'Num_Bank_Accounts': {'default': 4, 'min': 0, 'max': 20, 'step': 1},
                'Num_Credit_Card': {'default': 4, 'min': 0, 'max': 15, 'step': 1},
                'Interest_Rate': {'default': 14, 'min': 1, 'max': 50, 'step': 1},
                'Num_of_Loan': {'default': 4, 'min': 0, 'max': 15, 'step': 1},
                'Delay_from_due_date': {'default': 15, 'min': 0, 'max': 60, 'step': 1},
                'Num_of_Delayed_Payment': {'default': 12, 'min': 0, 'max': 30, 'step': 1},
                'Changed_Credit_Limit': {'default': 8.0, 'min': 0.0, 'max': 30.0, 'step': 0.5},
                'Num_Credit_Inquiries': {'default': 5, 'min': 0, 'max': 20, 'step': 1},
                'Outstanding_Debt': {'default': 1500.0, 'min': 0.0, 'max': 10000.0, 'step': 100.0},
                'Credit_Utilization_Ratio': {'default': 32.0, 'min': 0.0, 'max': 100.0, 'step': 1.0},
                'Credit_History_Age_Months': {'default': 200, 'min': 0, 'max': 500, 'step': 1},
                'Total_EMI_per_month': {'default': 80.0, 'min': 0.0, 'max': 2000.0, 'step': 10.0},
                'Amount_invested_monthly': {'default': 150.0, 'min': 0.0, 'max': 5000.0, 'step': 50.0},
                'Monthly_Balance': {'default': 350.0, 'min': 0.0, 'max': 5000.0, 'step': 50.0},
                'Num_Loan_Types': {'default': 3, 'min': 0, 'max': 10, 'step': 1},
            }
            
            for i, col in enumerate(numerical_cols):
                with num_cols_ui[i % 3]:
                    config = numerical_defaults.get(col, {'default': 0.0, 'min': 0.0, 'max': 1000000.0, 'step': 1.0})
                    label = col.replace('_', ' ')
                    if isinstance(config['default'], int):
                        numerical_inputs[col] = st.number_input(
                            label,
                            min_value=config['min'],
                            max_value=config['max'],
                            value=config['default'],
                            step=config['step']
                        )
                    else:
                        numerical_inputs[col] = st.number_input(
                            label,
                            min_value=float(config['min']),
                            max_value=float(config['max']),
                            value=float(config['default']),
                            step=float(config['step'])
                        )
            
            # Categorical inputs
            st.markdown("#### 🏷️ Categorical Features")
            cat_cols_ui = st.columns(3)
            categorical_inputs = {}
            
            for i, (cat_name, options) in enumerate(categorical_options.items()):
                with cat_cols_ui[i % 3]:
                    # Filter out placeholder options for display
                    display_options = [o for o in options if o not in ['________', '_', '!@9#%8']]
                    categorical_inputs[cat_name] = st.selectbox(
                        cat_name.replace('_', ' '),
                        options=display_options if display_options else options
                    )
            
            # Submit button
            submitted = st.form_submit_button("🔮 Predict Credit Score", use_container_width=True)
        
        # Make prediction
        if submitted:
            with st.spinner('🔄 Analyzing customer data...'):
                try:
                    # Prepare features
                    features = prepare_features(numerical_inputs, categorical_inputs, scaler, model_features)
                    
                    # Make prediction
                    prediction = model.predict(features)[0]
                    
                    # Get probabilities if available
                    if hasattr(model, 'predict_proba'):
                        probabilities = model.predict_proba(features)[0]
                    else:
                        probabilities = None
                    
                    # Decode prediction
                    predicted_class = label_encoder.inverse_transform([prediction])[0]
                    
                    # Display results
                    st.markdown("---")
                    st.markdown("### 🎉 Prediction Result")
                    
                    result_cols = st.columns([2, 3])
                    
                    with result_cols[0]:
                        # Display prediction with styling
                        if predicted_class.lower() == 'good':
                            st.markdown(f"""
                            <div class="prediction-good">
                                <p class="prediction-text">✅ {predicted_class}</p>
                                <p class="prediction-label">Credit Score Classification</p>
                            </div>
                            """, unsafe_allow_html=True)
                        elif predicted_class.lower() == 'standard':
                            st.markdown(f"""
                            <div class="prediction-standard">
                                <p class="prediction-text">⚡ {predicted_class}</p>
                                <p class="prediction-label">Credit Score Classification</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="prediction-poor">
                                <p class="prediction-text">⚠️ {predicted_class}</p>
                                <p class="prediction-label">Credit Score Classification</p>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    with result_cols[1]:
                        if probabilities is not None:
                            fig = create_probability_bar(probabilities, target_classes)
                            st.plotly_chart(fig, use_container_width=True)
                    
                    # Recommendations based on prediction
                    st.markdown("### 💡 Recommendations")
                    if predicted_class.lower() == 'good':
                        st.success("""
                        **Excellent credit profile!** This customer demonstrates:
                        - Strong payment history
                        - Responsible credit utilization
                        - Good financial management
                        
                        **Suggested Actions:** Consider premium credit products and loyalty rewards.
                        """)
                    elif predicted_class.lower() == 'standard':
                        st.warning("""
                        **Average credit profile.** Key observations:
                        - Room for improvement in payment patterns
                        - Moderate credit utilization
                        
                        **Suggested Actions:** Encourage on-time payments and credit limit optimization.
                        """)
                    else:
                        st.error("""
                        **Credit profile needs attention.** Areas of concern:
                        - Payment delays or defaults
                        - High credit utilization
                        
                        **Suggested Actions:** Implement payment reminders and consider credit counseling.
                        """)
                        
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")
                    st.info("Please check that all input values are valid and try again.")
    
    with tab2:
        st.markdown("### 📊 Model Information")
        
        info_cols = st.columns(2)
        
        with info_cols[0]:
            st.markdown("""
            <div class="metric-card">
                <h4 style="color: #667eea; margin-bottom: 1rem;">🔢 Numerical Features</h4>
            </div>
            """, unsafe_allow_html=True)
            for col in numerical_cols:
                st.markdown(f"• {col.replace('_', ' ')}")
        
        with info_cols[1]:
            st.markdown("""
            <div class="metric-card">
                <h4 style="color: #667eea; margin-bottom: 1rem;">🏷️ Categorical Features</h4>
            </div>
            """, unsafe_allow_html=True)
            for col in categorical_options.keys():
                st.markdown(f"• {col.replace('_', ' ')}")
        
        st.markdown("---")
        
        # Model details
        st.markdown("### 🔧 Model Configuration")
        model_type = type(model).__name__
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Model Type", model_type)
        with col2:
            st.metric("Total Features", len(model_features))
        with col3:
            st.metric("Target Classes", len(target_classes))
    
    with tab3:
        st.markdown("""
        ### ℹ️ About This Application
        
        This Credit Score Classification system uses machine learning to predict 
        customer credit scores based on various financial and behavioral factors.
        
        #### 🎯 Purpose
        - Automate credit assessment processes
        - Provide consistent and objective credit evaluations
        - Enable faster decision-making for credit applications
        
        #### 🔬 Technology Stack
        - **Frontend:** Streamlit
        - **ML Framework:** Scikit-learn (Random Forest)
        - **Visualization:** Plotly
        - **Data Processing:** Pandas, NumPy
        
        #### 📝 How to Use
        1. Navigate to the **Predict** tab
        2. Enter customer information in the form
        3. Click **Predict Credit Score**
        4. Review the prediction and recommendations
        
        #### ⚠️ Disclaimer
        This tool is for demonstration purposes only. Actual credit decisions 
        should involve comprehensive analysis and human oversight.
        """)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>💳 Credit Score Classifier | Built with ❤️ using Streamlit</p>
        <p style="font-size: 0.8rem; color: #aaa;">© 2026 All rights reserved</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
