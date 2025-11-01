import streamlit as st
import numpy as np
import joblib
ridge = joblib.load('models/ridge_model.pkl')
lasso = joblib.load('models/lasso_model.pkl')
scaler = joblib.load('models/scaler.pkl')
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
st.title("🎓 Student Performance Prediction Dashboard")
st.markdown("---")
col1, col2 = st.columns([1.3, 1])
with col1:
    st.header("🧾 Enter Student Details")
    study_hours = st.number_input("Study Hours per Day", 1.0, 10.0, 5.0, 0.5)
    attendance = st.slider("Attendance (%)", 50, 100, 85, 1)
    previous_score = st.slider("Previous Exam Score", 30, 100, 70, 1)
    parent_education = st.slider("Parental Education Level (1-5)", 1, 5, 3, 1)
    health = st.slider("Health Level (1-5)", 1, 5, 4, 1)
    internet_access = st.selectbox("Internet Access", ["No", "Yes"])
    extra_activities = st.selectbox("Extra Activities", ["No", "Yes"])
    internet_access = 1 if internet_access == "Yes" else 0
    extra_activities = 1 if extra_activities == "Yes" else 0
    predict_btn = st.button("🔍 Predict Performance")
with col2:
    st.header("📊 Prediction Results")
    st.markdown("###")
    if predict_btn:        
        features = np.array([[study_hours, attendance, previous_score,
                              parent_education, health, internet_access,
                              extra_activities]])
        scaled_features = scaler.transform(features)
        ridge_pred = ridge.predict(scaled_features)[0]
        lasso_pred = lasso.predict(scaled_features)[0]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("🎯 Ridge Model")
            st.metric(label="Predicted Score", value=f"{ridge_pred:.2f}")
            st.progress(int(min(ridge_pred, 100)))
        with c2:
            st.subheader("📈 Lasso Model")
            st.metric(label="Predicted Score", value=f"{lasso_pred:.2f}")
            st.progress(int(min(lasso_pred, 100)))
        st.markdown("### 🧠 Performance Feedback")
        if ridge_pred >= 85:
            st.success("🌟 Excellent performance expected!")
        elif ridge_pred >= 70:
            st.info("🙂 Better performance — can improve with more effort.")
        elif ridge_pred >= 50:
            st.info("🙂 Average performance — steady progress! A bit more effort can lead to great results.")
        else:
            st.warning("⚠️ Needs improvement — with regular practice and better focus, you can reach higher scores!")
    else:
        st.info("Enter student details and click **Predict Performance** to view results.")
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/4712/4712139.png", width=150)
st.sidebar.markdown("""
### 💡 About this System
- Uses **Ridge & Lasso Regression**
- Predicts student performance out of 100
- Considers key factors like:
  - Study Hours
  - Attendance
  - Previous Scores
  - Internet Access & Activities
""")