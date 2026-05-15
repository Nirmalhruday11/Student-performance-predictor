# Student Performance Predictor 🎓

A Machine Learning web application built with Streamlit that predicts student academic performance based on previous marks, attendance, and study behavior. The system identifies at-risk students early and provides personalized guidance.

## 🚀 Features

*   **🔍 Predict Student:** Predict an individual student's pass/fail probability using key inputs like previous marks (G1, G2), absences, study time, and more. Provides a personalized risk assessment and actionable guidance.
*   **📊 Class Analytics:** Upload a class dataset (`student-mat.csv`) to visualize overall class performance, pass/fail rates, grade distributions, and the impact of study time and absences on final grades.
*   **📋 Batch Risk Report:** Upload a batch of student records to generate a comprehensive risk report, identifying students at high, medium, and low risk of failing.

## 🛠️ Technology Stack

*   **Frontend:** Streamlit (Python)
*   **Machine Learning:** Scikit-learn, Pandas, NumPy
*   **Data Visualization:** Matplotlib, Seaborn

## 📂 Project Structure

*   `app.py`: The main Streamlit web application script.
*   `model.py`: Script used to train and evaluate the machine learning model.
*   `data_analysis.py`: Exploratory Data Analysis (EDA) script for understanding the dataset.
*   `best_model.pkl`: The trained machine learning model.
*   `feature_names.pkl`: Saved feature names used by the model.
*   `student-mat.csv`: The dataset used for training and class analytics.
*   `*.png`: Generated visualizations from the data analysis phase.

## 💻 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Nirmalhruday11/Student-performance-predictor.git
   cd Student-performance-predictor
   ```

2. **Install the required dependencies:**
   Make sure you have Python installed. You can install the required libraries using pip:
   ```bash
   pip install streamlit pandas numpy scikit-learn matplotlib seaborn
   ```

3. **Run the Streamlit app:**
   ```bash
   python -m streamlit run app.py
   ```
   *The app will open automatically in your browser at `http://localhost:8501`.*

## 📸 Screenshots

### 🎓 Grade Distribution
![Grade Distribution](grade_distribution.png)

### ✅ Pass vs Fail
![Pass vs Fail](pass_fail.png)

### 📈 Previous Marks vs Final Grade
![Previous Marks vs Grade](previous_marks_vs_grade.png)

### 📊 Attendance vs Grade
![Attendance vs Grade](attendance_vs_grade.png)

### ⏱️ Study Time vs Grade
![Study Time vs Grade](studytime_vs_grade.png)

### 🔥 Correlation Heatmap
![Correlation Heatmap](correlation_heatmap.png)

### 🏆 Model Comparison
![Model Comparison](model_comparison.png)

### 🎯 Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### 🌟 Feature Importance
![Feature Importance](feature_importance.png)

## 🎓 About
This project was developed as an AI/ML BTech academic project to assist educators in identifying and helping at-risk students proactively.
