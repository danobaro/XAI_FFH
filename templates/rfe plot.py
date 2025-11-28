#%%writefile app.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt
import seaborn as sns

# Load your dataset here
data = pd.read_csv('uploads/test_sample_2.csv')

# Preprocess the data
drop_columns = ['Incident Date', 'Incident Time', 
                'Medical Examinations','Type of Injury',
'Injury Severity', 'Time to Medical Assistance',
'Workers Condition Post-Incident', 'Root Cause Analysis',
'Corrective Actions Taken', 'Lessons Learned',
'Crowded Area',
'Machinery Defects',
'Suitable Environment',
'Language Barrier',
'Adequate Communication',
'Aware of Safety Directions',
'Clarity of Safety Message',
'Understanding of Safety Signs',
'Safety Policies in Place',
'Bad Weather',
'Attitude Towards Safety',
'Priority to Safety Practices',
'Accident Type','Fall']  # Adjust as per your data
features = data.drop(drop_columns, axis=1)

# Convert categorical columns if needed
features_encoded = pd.get_dummies(features)

# Target column
target = data['Fall'].map({'Yes': 1, 'No': 0})

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(features_encoded, target, test_size=0.2, random_state=42)

# Apply RFE with RandomForest
model = RandomForestClassifier(n_estimators=100, random_state=42)
rfe = RFE(model, n_features_to_select=10)
rfe.fit(X_train, y_train)

# Get rankings
ranking = rfe.ranking_
feature_names = X_train.columns

# Create DataFrame
feature_ranking_df = pd.DataFrame({'Feature': feature_names, 'Ranking': ranking}).sort_values(by='Ranking')

# Plot
plt.figure(figsize=(10, 8))
sns.barplot(x='Ranking', y='Feature', data=feature_ranking_df, palette='viridis')
plt.title('Feature Importance Rankings (Top 10 Features)', fontsize=14)
plt.xlabel('Ranking', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.show()

# %%
