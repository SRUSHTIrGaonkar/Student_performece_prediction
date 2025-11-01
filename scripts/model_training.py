import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
import joblib

df = pd.read_csv('data/student_performance.csv')
X = df.drop(columns=['FinalScore'])
y = df['FinalScore']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1)
ridge.fit(X_train_scaled, y_train)
lasso.fit(X_train_scaled, y_train)
ridge_pred = ridge.predict(X_test_scaled)
lasso_pred = lasso.predict(X_test_scaled)
print("Ridge R²:", r2_score(y_test, ridge_pred))
print("Lasso R²:", r2_score(y_test, lasso_pred))
joblib.dump(ridge, 'models/ridge_model.pkl')
joblib.dump(lasso, 'models/lasso_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("✅ Models saved successfully in 'models/'")
