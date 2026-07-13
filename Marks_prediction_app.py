import streamlit as st
import pickle
import pandas as pd


# Page Configuration

st.set_page_config(
    page_title="Marks Prediction System",
    page_icon="📚",
    layout="centered"
)


# Load Model

@st.cache_resource
def load_model():

    with open(
        "marks_prediction_model.pkl",
        "rb"
    ) as file:

        model = pickle.load(file)

    return model


model = load_model()



# Application Title

st.title("📚 Student Marks Prediction")

st.write(
    """
    Predict student marks based on study hours
    using Machine Learning.
    """
)



# User Input

hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.5
)



# Prediction

if st.button("Predict Marks"):


    input_data = pd.DataFrame(
        {
            "Input":[hours]
        }
    )


    prediction = model.predict(
        input_data
    )


    marks = prediction[0]


    st.success(
        f"Predicted Marks: {marks:.2f}"
    )


# Sidebar

st.sidebar.title("Project Information")

st.sidebar.info(
    """
    Project:
    Student Marks Prediction


    Algorithm:
    Linear Regression


    Input:
    Study Hours


    Output:
    Predicted Marks
    """
)
