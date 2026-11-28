
import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import os

# Page configuration
st.set_page_config(
    page_title="Student Marks Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    with open("models/model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# Load dataset
data = pd.read_csv("dataset/student_data.csv")

# Title
st.title("🎓 Student Marks Prediction System")
st.write("Machine Learning Based Student Performance Prediction")

st.divider()

# Sidebar
st.sidebar.header("Student Details")

study_hours = st.sidebar.slider(
    "Daily Study Hours", 0, 12, 5
)

attendance = st.sidebar.slider(
    "Attendance (%)", 0, 100, 75
)

previous_marks = st.sidebar.slider(
    "Previous Marks", 0, 100, 60
)

assignment_score = st.sidebar.slider(
    "Assignment Score", 0, 100, 65
)

sleep_hours = st.sidebar.slider(
    "Sleep Hours", 0, 12, 7
)

# Tabs
tab1, tab2, tab3 = st.tabs(
    ["Prediction", "Dataset", "Visualization"]
)

# Prediction tab
with tab1:
    st.subheader("Predict Student Final Marks")

    if st.button("Predict Marks"):
        input_data = pd.DataFrame([{
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "sleep_hours": sleep_hours
        }])

        prediction = model.predict(input_data)[0]
        prediction = max(0, min(100, prediction))

        st.success(
            f"Predicted Final Marks: {prediction:.2f} / 100"
        )

        if prediction >= 75:
            st.write("Performance: Excellent")
        elif prediction >= 50:
            st.write("Performance: Good")
        else:
            st.write("Performance: Needs Improvement")

# Dataset tab
with tab2:
    st.subheader("Student Dataset")
    st.dataframe(data, use_container_width=True)

    st.write("Total Student Records:", len(data))

# Visualization tab
with tab3:
    st.subheader("Data Visualization")

    fig1, ax1 = plt.subplots()
    ax1.scatter(
        data["study_hours"],
        data["final_marks"]
    )
    ax1.set_xlabel("Study Hours")
    ax1.set_ylabel("Final Marks")
    ax1.set_title("Study Hours vs Final Marks")

    st.pyplot(fig1)
    plt.close(fig1)

    fig2, ax2 = plt.subplots()
    ax2.hist(data["final_marks"], bins=8)
    ax2.set_xlabel("Final Marks")
    ax2.set_ylabel("Number of Students")
    ax2.set_title("Distribution of Final Marks")

    st.pyplot(fig2)
    plt.close(fig2)

st.divider()

st.caption(
    "Student Marks Prediction | Machine Learning Mini Project"
)