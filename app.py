
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.tree import plot_tree

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Startup Profit Prediction",
    page_icon="📊",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #17365D;
}

.subtitle {
    font-size: 15px;
    color: #64748B;
    margin-bottom: 25px;
}

.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #DFE7F0;
    margin-bottom: 15px;
}

.metric-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #17365D;
    font-size: 24px;
    font-weight: 750;
}

.result-card {
    background: #E7F1FF;
    border: 1px solid #C5D9F5;
    border-radius: 14px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    color: #315B91;
    font-size: 16px;
    font-weight: 600;
}

.result-value {
    color: #123D70;
    font-size: 40px;
    font-weight: 800;
}

div.stFormSubmitButton > button {
    background-color: #174A7E;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    width: 100%;
    padding: 12px;
}

div.stFormSubmitButton > button:hover {
    background-color: #0F355C;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #17365D;
}

[data-testid="stSidebar"] * {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD TRAINED RANDOM FOREST MODEL
# ==================================================

@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).parent / "Random_Forest.pkl"
    )

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    return model


try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load Random Forest model: {e}")
    st.stop()


# ==================================================
# FEATURE NAMES
# ==================================================

features = [
    "R&D Spend",
    "Administration",
    "Marketing Spend",
    "State_Florida",
    "State_New York"
]


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 📊 STARTUP ANALYTICS")

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Algorithm:** Random Forest Regressor")

    st.write("**Learning Type:** Supervised Learning")

    st.write("**Problem Type:** Regression")

    st.write("**Dataset:** 50_Startups.csv")

    st.write("**Estimators:** 100")

    st.markdown("---")

    st.markdown("### Input Features")

    st.write("1. R&D Spend")
    st.write("2. Administration")
    st.write("3. Marketing Spend")
    st.write("4. State_Florida")
    st.write("5. State_New York")

    st.markdown("---")

    st.caption("Startup Profit Prediction System")


# ==================================================
# MAIN HEADER
# ==================================================

st.markdown(
    '<div class="main-title">'
    'Startup Profit Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Business Profit Estimation '
    'Using Random Forest Regression'
    '</div>',
    unsafe_allow_html=True
)


# ==================================================
# DASHBOARD METRICS
# ==================================================

c1, c2, c3 = st.columns(3)

with c1:

    st.markdown("""
    <div class="info-card">
        <div class="metric-label">ML ALGORITHM</div>
        <div class="metric-value">Random Forest</div>
    </div>
    """, unsafe_allow_html=True)

with c2:

    st.markdown("""
    <div class="info-card">
        <div class="metric-label">INPUT FEATURES</div>
        <div class="metric-value">05 Features</div>
    </div>
    """, unsafe_allow_html=True)

with c3:

    st.markdown("""
    <div class="info-card">
        <div class="metric-label">DATASET RECORDS</div>
        <div class="metric-value">50 Startups</div>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# STARTUP INPUT FORM
# ==================================================

st.markdown("## Startup Investment Details")

st.write(
    "Enter the investment details and startup location "
    "to estimate the expected profit."
)

with st.form("startup_prediction_form"):

    left, right = st.columns(2)

    with left:

        rd_spend = st.number_input(
            "R&D Spend",
            min_value=0.0,
            value=165349.20,
            step=1000.0,
            format="%.2f"
        )

        administration = st.number_input(
            "Administration Spend",
            min_value=0.0,
            value=136897.80,
            step=1000.0,
            format="%.2f"
        )

    with right:

        marketing_spend = st.number_input(
            "Marketing Spend",
            min_value=0.0,
            value=471784.10,
            step=1000.0,
            format="%.2f"
        )

        state = st.selectbox(
            "Startup Location",
            [
                "California",
                "Florida",
                "New York"
            ]
        )

    st.markdown("---")

    predict_button = st.form_submit_button(
        "Predict Startup Profit",
        use_container_width=True
    )


# ==================================================
# PREDICTION
# ==================================================

if predict_button:

    try:

        # One-hot encoded state values
        state_florida = 1 if state == "Florida" else 0

        state_new_york = 1 if state == "New York" else 0

        # Create input dataframe in exact training order
        input_data = pd.DataFrame(
            [[
                rd_spend,
                administration,
                marketing_spend,
                state_florida,
                state_new_york
            ]],
            columns=features
        )

        # Predict profit
        raw_prediction = model.predict(input_data)

        prediction_values = np.asarray(
            raw_prediction
        ).reshape(-1)

        if prediction_values.size != 1:
            raise ValueError(
                "Expected one profit prediction from the model."
            )

        profit = float(prediction_values[0])

        if not np.isfinite(profit):
            raise ValueError("Invalid prediction generated.")

        # Display prediction
        st.markdown("---")

        st.markdown("## Prediction Results")

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">
                    ESTIMATED STARTUP PROFIT
                </div>
                <div class="result-value">
                    {profit:,.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success("Profit prediction generated successfully!")

        # Input summary
        st.markdown("### Investment Summary")

        summary = pd.DataFrame({
            "Parameter": [
                "R&D Spend",
                "Administration",
                "Marketing Spend",
                "Startup Location"
            ],
            "Entered Value": [
                f"{rd_spend:,.2f}",
                f"{administration:,.2f}",
                f"{marketing_spend:,.2f}",
                state
            ]
        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ==================================================
# RANDOM FOREST FEATURE IMPORTANCE
# ==================================================

st.markdown("---")

st.markdown("## 📈 Feature Importance Analysis")

st.write(
    "Understand how different investment factors "
    "contribute to the Random Forest model's predictions."
)

if hasattr(model, "feature_importances_"):

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df.set_index("Feature"),
        horizontal=True
    )

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("Feature importance is not available for this model.")


# ==================================================
# RANDOM FOREST TREE VISUALIZATION
# ==================================================

st.markdown("---")

st.markdown("## 🌳 Random Forest Tree Visualization")

st.write(
    "Explore one individual Decision Tree from the "
    "trained Random Forest model."
)

if hasattr(model, "estimators_"):

    try:

        st.info(
            "This diagram shows the first tree within "
            "the trained Random Forest, limited to three levels."
        )

        fig, ax = plt.subplots(figsize=(22, 10))

        plot_tree(
            model.estimators_[0],
            feature_names=features,
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=9,
            ax=ax
        )

        ax.set_title(
            "Random Forest - Individual Decision Tree",
            fontsize=17,
            fontweight="bold",
            pad=20
        )

        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    except Exception as e:

        st.error(f"Tree visualization error: {e}")

else:

    st.info("Individual tree visualization is unavailable.")


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;
    color:#64748B; font-size:13px; padding:15px;">

    Startup Profit Prediction System

    <br>

    Developed using Python | Pandas | Scikit-learn | Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
