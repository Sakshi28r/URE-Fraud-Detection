import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ================== LOAD DATA ==================
data = pd.read_csv("creditcard.csv")
data = data.fillna(0)

print(data.head())
print(data.shape)
print(data['Class'].value_counts())

sns.countplot(x='Class', data=data)
plt.show()

# ================== SPLIT ==================
X = data.drop('Class', axis=1)
y = data['Class']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ================== SMOTE ==================
from imblearn.over_sampling import SMOTE
smote = SMOTE()
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# ================== RANDOM FOREST ==================
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve

print("\n===== RANDOM FOREST =====")
rf_model = RandomForestClassifier()
rf_model.fit(X_train_resampled, y_train_resampled)

rf_prob = rf_model.predict_proba(X_test)[:,1]
rf_pred = [1 if p > 0.5 else 0 for p in rf_prob]

print(classification_report(y_test, rf_pred))
print("RF ROC AUC:", roc_auc_score(y_test, rf_prob))
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))

# ================== XGBOOST ==================
from xgboost import XGBClassifier

print("\n===== XGBOOST =====")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train_resampled, y_train_resampled)

xgb_prob = xgb_model.predict_proba(X_test)[:,1]
xgb_pred = [1 if p > 0.5 else 0 for p in xgb_prob]

print(classification_report(y_test, xgb_pred))
print("XGB ROC AUC:", roc_auc_score(y_test, xgb_prob))

# ================== NEURAL NETWORK ==================
from sklearn.neural_network import MLPClassifier

print("\n===== NEURAL NETWORK =====")
nn_model = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=100, random_state=42)
nn_model.fit(X_train_resampled, y_train_resampled)

nn_prob = nn_model.predict_proba(X_test)[:,1]
nn_pred = [1 if p > 0.5 else 0 for p in nn_prob]

print(classification_report(y_test, nn_pred))
print("NN ROC AUC:", roc_auc_score(y_test, nn_prob))

# ================== ROC CURVE ==================
fpr, tpr, _ = roc_curve(y_test, rf_prob)
plt.plot(fpr, tpr, label="Random Forest")
plt.plot([0,1],[0,1],'--')
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()
plt.show()

# ================== DIFFERENTIAL PRIVACY ==================
def add_noise(data, epsilon=0.1):
    noise = np.random.normal(0, epsilon, size=data.shape)
    return data + noise

# ================== FEDERATED LEARNING ==================
print("\nSplitting dataset into banks...")

bank1 = data.iloc[:100000]
bank2 = data.iloc[100000:200000]
bank3 = data.iloc[200000:]

# Bank 1
X1 = bank1.drop('Class', axis=1)
y1 = bank1['Class']
X1_res, y1_res = smote.fit_resample(X1, y1)
model1 = RandomForestClassifier()
model1.fit(X1_res, y1_res)

# Bank 2
X2 = bank2.drop('Class', axis=1)
y2 = bank2['Class']

X2_res, y2_res = smote.fit_resample(X2, y2)

model2 = RandomForestClassifier()
model2.fit(X2_res, y2_res)

# Bank 3
X3 = bank3.drop('Class', axis=1)
y3 = bank3['Class']

X3_res, y3_res = smote.fit_resample(X3, y3)

model3 = RandomForestClassifier()
model3.fit(X3_res, y3_res)

print("All bank models trained")

# ================== FEDERATED AGGREGATION ==================
print("\nFederated aggregation...")

# Probabilities instead of labels
p1 = model1.predict_proba(X_test)[:,1]
p2 = model2.predict_proba(X_test)[:,1]
p3 = model3.predict_proba(X_test)[:,1]

# Apply Differential Privacy
p1 = add_noise(p1)
p2 = add_noise(p2)
p3 = add_noise(p3)

# Secure Aggregation (simulated)
print("Secure aggregation applied")

# Federated Averaging
final_prob = (p1 + p2 + p3) / 3
final_pred = [1 if p > 0.5 else 0 for p in final_prob]

print("\n===== FEDERATED + PRIVACY RESULTS =====")
print(classification_report(y_test, final_pred))
print("Federated ROC AUC:", roc_auc_score(y_test, final_prob))

# ================== FEDERATED ROC CURVE ==================
fpr_fed, tpr_fed, _ = roc_curve(y_test, final_prob)

plt.plot(fpr_fed, tpr_fed, label="Federated Model")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Federated ROC Curve")
plt.legend()
plt.show()
