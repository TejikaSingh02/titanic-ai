import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from preprocessing import FeatureEngineer

# Page Config
st.set_page_config(
    page_title="Titanic Survival AI",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background: linear-gradient(to right, #f8f9fa, #e0e7ff);
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        color: white;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span, [data-testid="stSidebar"] p {
        color: #e2e8f0 !important;
    }
    
    /* Headings */
    h1 {
        color: #1e293b;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #2563eb, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    h2, h3, h4, h5 {
        color: #334155;
        font-weight: 600;
    }
    
    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        border: 1px solid #e2e8f0;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #2563eb 0%, #1d4ed8 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(37, 99, 235, 0.2);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 8px rgba(37, 99, 235, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Load Model
@st.cache_resource
def load_model():
    return joblib.load('best_model.pkl')

try:
    pipeline = load_model()
except Exception as e:
    st.error(f"Model not found. Please run training script first. Error: {e}")
    st.stop()

# Helper to set session state
def set_passenger(pclass, sex, age, sibsp, parch, fare, title, embarked):
    st.session_state['pclass'] = pclass
    st.session_state['sex'] = sex
    st.session_state['age'] = age
    st.session_state['sibsp'] = sibsp
    st.session_state['parch'] = parch
    st.session_state['fare'] = fare
    st.session_state['title'] = title
    st.session_state['embarked'] = embarked
    st.session_state['run_prediction'] = True

# Initialize Session State Defaults
if 'pclass' not in st.session_state: st.session_state['pclass'] = 3
if 'sex' not in st.session_state: st.session_state['sex'] = 'male'
if 'age' not in st.session_state: st.session_state['age'] = 30.0
if 'sibsp' not in st.session_state: st.session_state['sibsp'] = 0
if 'parch' not in st.session_state: st.session_state['parch'] = 0
if 'fare' not in st.session_state: st.session_state['fare'] = 32.0
if 'title' not in st.session_state: st.session_state['title'] = 'Mr'
if 'embarked' not in st.session_state: st.session_state['embarked'] = 'Southampton'
if 'run_prediction' not in st.session_state: st.session_state['run_prediction'] = False

# Header Section
col1, col2 = st.columns([1, 5])
with col1:
    st.image("https://img.icons8.com/fluency/96/lifebuoy.png", width=80)
with col2:
    st.title("Titanic Survival AI")
    st.markdown("### Advanced Machine learning for maritime safety prediction")

# Sidebar - User Input
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/RMS_Titanic_3.jpg/800px-RMS_Titanic_3.jpg", caption="RMS Titanic")
    st.markdown("---")
    
    st.header("1. Choose a Preset (Optional)")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("Rose 👩"):
            set_passenger(1, 'female', 17.0, 0, 1, 100.0, 'Miss', 'Southampton')
    with col_p2:
        if st.button("Jack 👨"):
            set_passenger(3, 'male', 20.0, 0, 0, 7.0, 'Mr', 'Southampton')

    st.markdown("---")
    st.header("2. Customize Profile")
    
    # Widgets bound to session state keys
    st.selectbox("Ticket Class", [1, 2, 3], key='pclass', format_func=lambda x: f"Class {x}")
    st.radio("Sex", ["male", "female"], key='sex', horizontal=True)
    st.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Dr", "Rev", "Other"], key='title')
    
    st.markdown("---")
    st.subheader("Demographics")
    st.slider("Age", 0.0, 100.0, key='age')
    st.number_input("Siblings/Spouses Aboard", 0, 8, key='sibsp')
    st.number_input("Parents/Children Aboard", 0, 6, key='parch')
    
    st.markdown("---")
    st.subheader("Journey Details")
    st.slider("Fare Price (£)", 0.0, 512.0, key='fare')
    
    emm = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
    # Need custom logic for Selectbox to map back and forth if we want to store the full name in state, 
    # OR store the full name in state and reverse map later.
    # Simpler: Store full name in session state.
    st.selectbox("Port of Embarkation", list(emm.values()), key='embarked')
    
    # Retrieve values
    pclass = st.session_state['pclass']
    sex = st.session_state['sex']
    age = st.session_state['age']
    sibsp = st.session_state['sibsp']
    parch = st.session_state['parch']
    fare = st.session_state['fare']
    title = st.session_state['title']
    embarked_full = st.session_state['embarked']
    
    # Reverse map for model
    embarked_code = [k for k, v in emm.items() if v == embarked_full][0]

    # Construct dataframe
    name = f"Fake, {title}. Name"
    input_data = {
        'PassengerId': [1000],
        'Pclass': [pclass],
        'Name': [name],
        'Sex': [sex],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Ticket': ['FAKE'],
        'Fare': [fare],
        'Cabin': [np.nan],
        'Embarked': [embarked_code]
    }
    input_df = pd.DataFrame(input_data)

# Main Content Area
col_left, col_right = st.columns([2, 1], gap="large")

with col_left:
    with st.container():
        st.markdown("#### Passenger Overview")
        
        # Display input as metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Class", f"{pclass}st", delta_color="off")
        m2.metric("Sex", sex.title(), delta_color="off")
        m3.metric("Age", f"{age:.0f} yo", delta_color="off")
        m4.metric("Fare", f"£{fare:.2f}", delta_color="off")
        
        st.write("") # Spacer
        
        # Check if we should predict
        manual_predict = st.button("Analyze Survival Probability", use_container_width=True, type="primary")
        auto_predict = st.session_state.pop('run_prediction', False)
        
        if manual_predict or auto_predict:
            with st.spinner("Calculating probability..."):
                # FE
                fe = FeatureEngineer()
                input_eng = fe.transform(input_df)
                
                # Predict
                prediction = pipeline.predict(input_eng)
                prediction_proba = pipeline.predict_proba(input_eng)
                
                prob_survive = prediction_proba[0][1]
                prob_perish = prediction_proba[0][0]
                
                st.markdown("---")
                if prediction[0] == 1:
                    st.success("### Prediction: Survived 🟢")
                    st.balloons()
                else:
                    st.error("### Prediction: Did Not Survive 🔴")
                
                # Probability Bar
                st.markdown("##### Survival Confidence")
                st.progress(prob_survive)
                st.caption(f"Estimated Probability of Survival: {prob_survive*100:.1f}%")

                # SHAP
                st.markdown("### 🔍 Model Explanation (SHAP)")
                st.info("How each feature contributed to this prediction:")
                
                try:
                    model = pipeline.named_steps['classifier']
                    preprocessor = pipeline.named_steps['preprocessor']
                    X_transformed = preprocessor.transform(input_eng)
                    feature_names = preprocessor.get_feature_names_out()
                    
                    # SHAP Calculation (Simplified for demo)
                    model_type = type(model).__name__
                    if 'RandomForest' in model_type or 'XGB' in model_type:
                        explainer = shap.TreeExplainer(model)
                        shap_values = explainer.shap_values(X_transformed)
                    else:
                        explainer = shap.LinearExplainer(model, X_transformed, maskers=shap.maskers.Independent(data=X_transformed))
                        shap_values = explainer.shap_values(X_transformed)

                    if isinstance(shap_values, list): sv = shap_values[1]
                    else: sv = shap_values
                    if len(sv.shape) > 1: sv = sv[0]

                    st_shap(shap.force_plot(
                        explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value, 
                        sv, feature_names=feature_names, matplotlib=False
                    ))
                except Exception as e:
                    st.warning(f"Feature explanation unavailable: {e}")

with col_right:
    st.markdown("### 📊 Dataset Insights")
    
    tab1, tab2 = st.tabs(["Survival Factors", "Correlations"])
    
    with tab1:
        st.caption("Survival Rates by Gender")
        st.image("eda_outputs/survival_by_sex.png", use_column_width=True)
        st.caption("Women had a significantly higher survival rate.")

    with tab2:
        st.caption("Feature Correlations")
        st.image("eda_outputs/correlation_heatmap_engineered.png", use_column_width=True)

def st_shap(plot, height=None):
    import streamlit.components.v1 as components
    shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
    components.html(shap_html, height=height)
