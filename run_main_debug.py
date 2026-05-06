import time
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier

print('START: loading data', flush=True)
data = pd.read_csv('creditcard.csv')
data = data.fillna(0)
print('loaded', data.shape, flush=True)
print(data.head(), flush=True)
print(data['Class'].value_counts(), flush=True)

print('START: splitting', flush=True)
X = data.drop('Class', axis=1)
y = data['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print('START: SMOTE', flush=True)
smote = SMOTE()
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print('SMOTE done', X_train_resampled.shape, flush=True)

print('START: RandomForest', flush=True)
rf_model = RandomForestClassifier()
rf_model.fit(X_train_resampled, y_train_resampled)
rf_prob = rf_model.predict_proba(X_test)[:, 1]
rf_pred = [1 if p > 0.5 else 0 for p in rf_prob]
print('RANDOM FOREST done', flush=True)
print(classification_report(y_test, rf_pred), flush=True)
print('RF ROC AUC:', roc_auc_score(y_test, rf_prob), flush=True)
print('Confusion Matrix:\n', confusion_matrix(y_test, rf_pred), flush=True)

print('START: XGBoost', flush=True)
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train_resampled, y_train_resampled)
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
xgb_pred = [1 if p > 0.5 else 0 for p in xgb_prob]
print('XGBOOST done', flush=True)
print(classification_report(y_test, xgb_pred), flush=True)
print('XGB ROC AUC:', roc_auc_score(y_test, xgb_prob), flush=True)

print('START: Neural Network', flush=True)
nn_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, random_state=42)
nn_model.fit(X_train_resampled, y_train_resampled)
nn_prob = nn_model.predict_proba(X_test)[:, 1]
nn_pred = [1 if p > 0.5 else 0 for p in nn_prob]
print('NEURAL NETWORK done', flush=True)
print(classification_report(y_test, nn_pred), flush=True)
print('NN ROC AUC:', roc_auc_score(y_test, nn_prob), flush=True)

print('START: federated sim', flush=True)
bank1 = data.iloc[:100000]
bank2 = data.iloc[100000:200000]
bank3 = data.iloc[200000:]

for i, bank in enumerate([bank1, bank2, bank3], start=1):
    print(f'BANK {i}: SMOTE', flush=True)
    Xb = bank.drop('Class', axis=1)
    yb = bank['Class']
    Xb_res, yb_res = smote.fit_resample(Xb, yb)
    print(f'BANK {i}: RF fit', flush=True)
    model = RandomForestClassifier()
    model.fit(Xb_res, yb_res)
    print(f'BANK {i}: done', flush=True)
    if i == 1:
        p1 = model.predict_proba(X_test)[:, 1]
    elif i == 2:
        p2 = model.predict_proba(X_test)[:, 1]
    else:
        p3 = model.predict_proba(X_test)[:, 1]

print('Federated aggregation', flush=True)
p1 = p1 + np.random.normal(0, 0.1, size=p1.shape)
p2 = p2 + np.random.normal(0, 0.1, size=p2.shape)
p3 = p3 + np.random.normal(0, 0.1, size=p3.shape)
final_prob = (p1 + p2 + p3) / 3
final_pred = [1 if p > 0.5 else 0 for p in final_prob]
print(classification_report(y_test, final_pred), flush=True)
print('Federated ROC AUC:', roc_auc_score(y_test, final_prob), flush=True)
print('COMPLETE', flush=True)
