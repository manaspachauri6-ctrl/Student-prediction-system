
import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.title("Student Result Prediction System")

# Load dataset
url = "https://raw.githubusercontent.com/Sainathmudigonda/Student-Result-Analysis/main/student_exam_scores.csv"
df = pd.read_csv(url)

# Input and output
X = df[["hours_studied", "sleep_hours", "previous_scores"]]
y = (df["exam_score"] >= 40).astype(int)

# Train model
model = LogisticRegression()
model.fit(X, y)

st.write("Enter Student Details")

hours = st.number_input("Study Hours", min_value=0.0, max_value=24.0, value=8.0)
sleep = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=8.0)
previous = st.number_input("Previous Score", min_value=0.0, max_value=100.0, value=70.0)

if st.button("Predict Result"):

    student = pd.DataFrame({
        "hours_studied": [hours],
        "sleep_hours": [sleep],
        "previous_scores": [previous]
    })

    result = model.predict(student)
    probability = model.predict_proba(student)

    if result[0] == 1:
        st.success("Student Result: PASS")
    else:
        st.error("Student Result: FAIL")

    st.write("Fail Probability:", round(probability[0][0] * 100, 2), "%")
    st.write("Pass Probability:", round(probability[0][1] * 100, 2), "%")
  
