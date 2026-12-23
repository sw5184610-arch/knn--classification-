
import streamlit as st
import pickle
import numpy as np

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Employee Leave Prediction",
    page_icon="✦",
    layout="wide"
)

# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    return model, scaler, encoders


try:
    model, scaler, encoders = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #080c24,
        #171044,
        #251052
    );
    color: white;
}

.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #c4a1ff;
}

.subtitle {
    text-align: center;
    color: #c2c3df;
    margin-bottom: 30px;
}

div[data-testid="stForm"] {
    background: rgba(255,255,255,0.07);
    padding: 25px;
    border: 1px solid #53527d;
    border-radius: 18px;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #8be9fd, #c4a1ff);
    color: #10102b;
    font-weight: bold;
    border-radius: 10px;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# HEADER
# --------------------------------

st.markdown(
    '<div class="main-title">✦ Employee Leave Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Employee Prediction System | KNN Classification</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Employee Information")

st.write("Enter employee details to predict whether the employee is likely to leave or stay.")


# --------------------------------
# ENCODER OPTIONS
# --------------------------------

education_options = list(encoders["Education"].classes_)
city_options = list(encoders["City"].classes_)
gender_options = list(encoders["Gender"].classes_)
benched_options = list(encoders["EverBenched"].classes_)


def default_index(options, preferred):
    return options.index(preferred) if preferred in options else 0


# --------------------------------
# INPUT FORM
# --------------------------------

with st.form("employee_form"):

    col1, col2 = st.columns(2)

    with col1:

        education = st.selectbox(
            "Education",
            education_options,
            index=default_index(education_options, "Bachelors")
        )

        joining_year = st.number_input(
            "Joining Year",
            min_value=2000,
            max_value=2035,
            value=2020
        )

        city = st.selectbox(
            "City",
            city_options,
            index=default_index(city_options, "Pune")
        )

        payment_tier = st.selectbox(
            "Payment Tier",
            [1, 2, 3],
            index=2
        )

    with col2:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=80,
            value=25
        )

        gender = st.selectbox(
            "Gender",
            gender_options,
            index=default_index(gender_options, "Male")
        )

        ever_benched = st.selectbox(
            "Ever Benched?",
            benched_options,
            index=default_index(benched_options, "No")
        )

        experience = st.number_input(
            "Experience in Current Domain",
            min_value=0,
            max_value=50,
            value=2
        )

    predict_button = st.form_submit_button(
        "✨ Predict Employee Status",
        use_container_width=True
    )


# --------------------------------
# PREDICTION
# --------------------------------

if predict_button:

    try:

        # Encode categorical values

        education_encoded = encoders["Education"].transform(
            [education]
        )[0]

        city_encoded = encoders["City"].transform(
            [city]
        )[0]

        gender_encoded = encoders["Gender"].transform(
            [gender]
        )[0]

        benched_encoded = encoders["EverBenched"].transform(
            [ever_benched]
        )[0]


        # Prepare input features
        features = np.array([[
            education_encoded,
            joining_year,
            city_encoded,
            payment_tier,
            age,
            gender_encoded,
            benched_encoded,
            experience
        ]])


        # Scale features
        features_scaled = scaler.transform(features)


        # Predict
        result = int(model.predict(features_scaled)[0])


        st.divider()
        st.subheader("Prediction Result")

        if result == 1:

            st.error("⚠️ Employee is likely to Leave")

        else:

            st.success("✅ Employee is likely to Stay")


        # Prediction confidence
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(features_scaled)[0]

            confidence = round(
                float(max(probabilities)) * 100, 2
            )

            st.metric(
                "Model Confidence",
                f"{confidence}%"
            )

        st.info(
            "Prediction generated using the trained KNN Classification model."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#aaa9c8;">
        Built with Python • Streamlit • Scikit-learn • KNN Classification
    </div>
    """,
    unsafe_allow_html=True
)
