import pandas as pd
import numpy as np
np.random.seed(42)
n = 800
# Generate features
study_hours = np.random.choice(np.arange(1.0, 10.5, 0.5), n)      
attendance = np.random.choice(np.arange(50, 101, 1), n)          
previous_score = np.random.choice(np.arange(30, 101, 1), n)     
parent_education = np.random.randint(1, 6, n)                    
health = np.random.randint(1, 6, n)                              
internet_access = np.random.choice([0, 1], n, p=[0.3, 0.7])      
extra_activities = np.random.choice([0, 1], n, p=[0.6, 0.4])     
# Normalize features
def norm(x, minv, maxv):
    return (x - minv) / (maxv - minv)
s = norm(study_hours, 1, 10)
a = norm(attendance, 50, 100)
p = norm(previous_score, 30, 100)
pe = norm(parent_education, 1, 5)
h = norm(health, 1, 5)
inet = internet_access
extra = extra_activities
# Weights (sum to 1)
weights = {
    'study': 0.20,
    'attendance': 0.15,
    'previous': 0.25,
    'parent': 0.15,
    'health': 0.10,
    'internet': 0.05,
    'extra': 0.10
}
# Weighted formula for performance
score = 100 * (
    weights['study'] * s +
    weights['attendance'] * a +
    weights['previous'] * p +
    weights['parent'] * pe +
    weights['health'] * h +
    weights['internet'] * inet +
    weights['extra'] * extra
) + np.random.normal(0, 2, n)
score = np.clip(score, 0, 100).round(2)
# Create dataset
df = pd.DataFrame({
    'StudyHours': study_hours,
    'Attendance': attendance,
    'PreviousScore': previous_score,
    'ParentalEducation': parent_education,
    'Health': health,
    'InternetAccess': internet_access,
    'ExtraActivities': extra_activities,
    'FinalScore': score
})
df.to_csv('data/student_performance.csv', index=False)
print("✅ Dataset created and saved to data/student_performance.csv")
