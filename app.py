
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AquaGuard | Water Quality AI",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071827, #102D42);
    color: #FFFFFF;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F0F7FF !important;
}

p, label, span {
    color: #D5E5F0;
}

[data-testid="stSidebar"] {
    background-color: #0B2235;
}

[data-testid="stMetric"] {
    background: #15364C;
    border: 1px solid #28516A;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #41D6C3;
}

div.stButton > button {
    background: linear-gradient(90deg, #0E9F91, #18B6A3);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 28px;
    font-weight: bold;
    width: 100%;
    transition: 0.3s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #087F73, #0E9F91);
    transform: translateY(-2px);
}

div[data-baseweb="input"] {
    background-color: #15364C;
    border-radius: 8px;
}

div[data-baseweb="input"] input {
    color: white !important;
}

.card {
    background: #15364C;
    border: 1px solid #28516A;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 12px;
}

.hero {
    background: linear-gradient(110deg, #0C344B, #126B70);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #287E83;
}

.hero p {
    color: #D5F7F2;
}

.small-text {
    color: #9CB9C9;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# REFERENCE LIMITS (µg/L)
# ==========================================

LIMITS = {
    "Lead": 10.0,
    "Mercury": 1.0,
    "Chromium": 50.0,
    "Iron": 300.0
}

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("Heavy_Metal.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(
        "Model not found. Please run train_model.py first."
    )
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 💧 AquaGuard AI")

    st.caption("Water Quality Intelligence System")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🔬 Water Safety Prediction",
            "📊 Heavy Metal Analysis",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.markdown("### Model Information")

    st.success("Random Forest Classifier")

    st.write("**Algorithm:** Random Forest")
    st.write("**Trees:** 300")
    st.write("**Input Parameters:** 4")
    st.write("**Output:** Safe / Unsafe")

    st.divider()

    st.caption("Final Year Project | Water Pollution Analysis")


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">
    <h1>💧 AquaGuard AI</h1>
    <h3>Intelligent Heavy Metal Water Quality Monitoring</h3>
    <p>
        Analyze heavy metal concentrations and evaluate
        water samples using Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    st.subheader("📊 Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Algorithm", "Random Forest")
    col2.metric("Heavy Metals", "4")
    col3.metric("Prediction Classes", "2")

    st.divider()

    st.subheader("🔬 Monitored Heavy Metals")

    metals = [
        ("Lead (Pb)", "10 µg/L", "Potentially harmful metal"),
        ("Mercury (Hg)", "1 µg/L", "Toxic environmental contaminant"),
        ("Chromium (Cr)", "50 µg/L", "Metal contamination indicator"),
        ("Iron (Fe)", "300 µg/L", "Water quality indicator")
    ]

    cols = st.columns(4)

    for col, metal in zip(cols, metals):
        with col:
            st.markdown(f"""
            <div class="card">
                <h3>{metal[0]}</h3>
                <h2 style="color:#41D6C3">{metal[1]}</h2>
                <p class="small-text">{metal[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    st.subheader("How the System Works")

    c1, c2, c3 = st.columns(3)

    c1.info("**01. Input**\n\nEnter four heavy metal concentrations.")

    c2.info("**02. Analysis**\n\nRandom Forest analyzes the input.")

    c3.success("**03. Result**\n\nGet a Safe or Unsafe classification.")

    


# ==========================================
# PREDICTION PAGE
# ==========================================

elif page == "🔬 Water Safety Prediction":

    st.subheader("🔬 Water Sample Analysis")

    st.write(
        "Enter the measured concentrations of heavy metals below."
    )

    st.caption("All metal concentrations must be entered in µg/L.")

    with st.container(border=True):

        st.markdown("### Enter Sample Details")

        col1, col2 = st.columns(2)

        with col1:

            lead = st.number_input(
                "Lead (Pb) - µg/L",
                min_value=0.0,
                max_value=100000.0,
                value=0.0,
                step=0.1
            )

            mercury = st.number_input(
                "Mercury (Hg) - µg/L",
                min_value=0.0,
                max_value=100000.0,
                value=0.0,
                step=0.01
            )

        with col2:

            chromium = st.number_input(
                "Chromium (Cr) - µg/L",
                min_value=0.0,
                max_value=100000.0,
                value=0.0,
                step=0.1
            )

            iron = st.number_input(
                "Iron (Fe) - µg/L",
                min_value=0.0,
                max_value=100000.0,
                value=0.0,
                step=0.1
            )

        st.caption(
            "Optional context parameters from the source dataset "
            "are not used by this four-metal prediction model."
        )

        pH = st.number_input(
            "Potential of Hydrogen (pH)",
            min_value=0.0,
            max_value=14.0,
            value=7.0,
            step=0.1
        )

        oxygen = st.number_input(
            "Dissolved Oxygen (mg/L)",
            min_value=0.0,
            max_value=30.0,
            value=6.0,
            step=0.1
        )

        st.divider()

        predict_button = st.button(
            "🔍 Analyze Water Sample",
            type="primary",
            use_container_width=True
        )

    if predict_button:

        # Prepare model input
        new_sample = pd.DataFrame({
            "Lead (µg/L)": [lead],
            "Mercury (µg/L)": [mercury],
            "Chromium (µg/L)": [chromium],
            "Iron (µg/L)": [iron]
        })

        # Model prediction
        prediction = model.predict(new_sample)[0]

        probabilities = model.predict_proba(new_sample)[0]

        classes = list(model.classes_)

        confidence = probabilities[
            classes.index(prediction)
        ] * 100

        st.divider()

        st.subheader("📋 Water Quality Assessment")

        if prediction == "Safe":

            st.success("✅ MODEL RESULT: SAFE")

            st.markdown("""
            <div class="card">
                <h2 style="color:#41D6C3">
                    Water Sample Classified as SAFE
                </h2>
                <p>
                    The machine learning model classified this
                    sample as Safe based on the four input
                    heavy metal concentrations.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.error("⚠️ MODEL RESULT: UNSAFE")

            st.markdown("""
            <div class="card">
                <h2 style="color:#FF7676">
                    Water Sample Classified as UNSAFE
                </h2>
                <p>
                    The machine learning model classified this
                    sample as Unsafe based on the four input
                    heavy metal concentrations.
                </p>
            </div>
            """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        col1.metric("Prediction", prediction)

        col2.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        col3.metric(
            "Metals Exceeding Limits",
            sum([
                lead > LIMITS["Lead"],
                mercury > LIMITS["Mercury"],
                chromium > LIMITS["Chromium"],
                iron > LIMITS["Iron"]
            ])
        )

        st.caption(
            "Model confidence is not the probability that the water "
            "is actually safe. It is the model's predicted class probability."
        )

        st.divider()

        # ==================================
        # REFERENCE LIMIT CHECK
        # ==================================

        st.subheader("📏 Heavy Metal Reference Limit Analysis")

        entered = {
            "Lead": lead,
            "Mercury": mercury,
            "Chromium": chromium,
            "Iron": iron
        }

        for metal, value in entered.items():

            limit = LIMITS[metal]

            if value > limit:

                st.error(
                    f"{metal}: {value:.2f} µg/L — "
                    f"Above illustrative reference value ({limit} µg/L)"
                )

            else:

                st.success(
                    f"{metal}: {value:.2f} µg/L — "
                    f"At or below illustrative reference value ({limit} µg/L)"
                )

        st.caption(
            "These are illustrative dataset-generation thresholds, "
            "not a complete regulatory assessment. Applicable standards "
            "depend on the water-use category and metal specification."
        )

        st.divider()

        # ==================================
        # CONCENTRATION CHART
        # ==================================

        st.subheader("📊 Heavy Metal Concentration Chart")

        fig, ax = plt.subplots(figsize=(10, 4))

        metal_names = list(entered.keys())
        concentrations = list(entered.values())

        bars = ax.bar(
            metal_names,
            concentrations
        )

        ax.set_ylabel("Concentration (µg/L)")
        ax.set_xlabel("Heavy Metals")
        ax.set_title("Heavy Metal Concentration Analysis")

        ax.grid(axis="y", alpha=0.2)

        for bar, value in zip(bars, concentrations):

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom"
            )

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # ==================================
        # INPUT SUMMARY
        # ==================================

        st.subheader("📑 Sample Information")

        summary = pd.DataFrame({
            "Parameter": [
                "Lead (µg/L)",
                "Mercury (µg/L)",
                "Chromium (µg/L)",
                "Iron (µg/L)",
                "pH (context only)",
                "Dissolved Oxygen (mg/L) (context only)"
            ],
            "Entered Value": [
                lead,
                mercury,
                chromium,
                iron,
                pH,
                oxygen
            ]
        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# HEAVY METAL ANALYSIS PAGE
# ==========================================

elif page == "📊 Heavy Metal Analysis":

    st.subheader("📊 Heavy Metal Reference Analysis")

    st.write(
        "Compare the four heavy metals against the illustrative "
        "thresholds used to generate the synthetic dataset."
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    names = list(LIMITS.keys())
    values = list(LIMITS.values())

    ax.bar(names, values)

    ax.set_ylabel("Reference value (µg/L)")
    ax.set_title("Illustrative Heavy Metal Thresholds")

    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        pd.DataFrame({
            "Heavy Metal": names,
            "Illustrative Threshold (µg/L)": values
        }),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    st.subheader("ℹ️ About AquaGuard AI")

    st.markdown("""
    ### Project Description

    AquaGuard AI is a Machine Learning-based water quality
    classification system designed to demonstrate the analysis
    of heavy metal concentrations.

    ### Technologies Used

    - Python
    - Pandas
    - Scikit-learn
    - Random Forest Classifier
    - Streamlit
    - Matplotlib
    - Joblib

    ### Heavy Metals Monitored

    1. Lead (Pb)
    2. Mercury (Hg)
    3. Chromium (Cr)
    4. Iron (Fe)

    ### Model Output

    - Safe
    - Unsafe

    ### Important Limitation

    The current model is trained on synthetic heavy metal
    concentrations and generated labels. It is an academic
    demonstration, not a validated environmental prediction model.
    """)

    st.info(
        "Future enhancement: Train and validate the model "
        "using actual laboratory-tested water quality data."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#8EAAB9;padding:15px">
        AquaGuard AI | Heavy Metal Water Quality Monitoring<br>
        Final Year Academic Project
    </div>
    """,
    unsafe_allow_html=True
)
