import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


f1 = pd.read_csv("Trail1_extracted_features_acceleration_m1ai1.csv")
f2 = pd.read_csv("Trail2_extracted_features_acceleration_m1ai1.csv")
f3 = pd.read_csv("Trail3_extracted_features_acceleration_m2ai0.csv")

df = pd.concat([f1, f2, f3], ignore_index=True)

print("\nCombined dataset shape:", df.shape)



drop_cols = ['start_time','axle','cluster','tsne_1','tsne_2']
df = df.drop(columns=drop_cols, errors='ignore')

# Replace events: normal = 0, others = 1
df['event'] = df['event'].apply(lambda x: 0 if x == 'normal' else 1)

X = df.drop(columns=['event'])
y = df['event']

print("Features:", X.shape)



scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)



svm = SVC(kernel='rbf')
svm.fit(X_train, y_train)

pred = svm.predict(X_test)

acc_split = accuracy_score(y_test, pred)
print("\n80/20 Split Accuracy:", acc_split)

# Confusion matrix
cm = confusion_matrix(y_test, pred)
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()



cv_scores = cross_val_score(svm, X_scaled, y, cv=5)
print("Cross-validation Accuracy:", cv_scores.mean())



# --- 1. Pearson Correlation (Filter) ---
corr = df.corr()['event'].abs().sort_values(ascending=False)
print("\nTop Pearson Features:\n", corr.head(6))

# --- 2. Chi-square (Filter) ---
chi = SelectKBest(chi2, k=5)
chi.fit(abs(X_scaled), y)
chi_features = X.columns[chi.get_support()]
print("\nChi-square selected features:", chi_features)

# --- 3. Recursive Feature Elimination (Wrapper) ---
rfe = RFE(SVC(kernel='linear'), n_features_to_select=5)
rfe.fit(X_scaled, y)
rfe_features = X.columns[rfe.support_]
print("\nRFE selected features:", rfe_features)

# --- 4. LASSO (Embedded) ---
lasso = Lasso(alpha=0.01)
lasso.fit(X_scaled, y)

lasso_importance = pd.Series(abs(lasso.coef_), index=X.columns)
print("\nTop LASSO Features:\n",
      lasso_importance.sort_values(ascending=False).head(5))

# --- 5. Random Forest (Embedded) ---
rf = RandomForestClassifier()
rf.fit(X_scaled, y)

importance = pd.Series(rf.feature_importances_, index=X.columns)
print("\nTop Random Forest Features:\n",
      importance.sort_values(ascending=False).head(5))

print("\nFeature selection completed.")

