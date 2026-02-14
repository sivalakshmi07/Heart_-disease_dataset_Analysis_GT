#!/usr/bin/env python
# coding: utf-8

# In[8]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split,cross_val_score,KFold,StratifiedKFold,validation_curve 
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV 
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.metrics import accuracy_score

import shap
import lime
import lime.lime_tabular
warnings.filterwarnings('ignore')
np.random.seed(42)
print('Libraries Loaded.')


# In[9]:


import pandas as pd

df = pd.read_csv("heart_disease_10k.csv")

print(df.head())
print(df.shape)


# In[10]:


X = df.iloc[:, :-1]   
y = df.iloc[:, -1]   


# In[24]:


models = {
    "Logistic Regression": LogisticRegression(),
    "Support Vector Machine": SVC(),
    "Random Forest": RandomForestClassifier(random_state=42)
}

print("Running Model Contest (5-Fold CV)...")
for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
    print(f"{name}: Mean Accuracy={scores.mean():.4f} (+/- {scores.std():.4f})")


# In[25]:


param_range = np.arange(1, 21, 2)

train_scores, test_scores = validation_curve(
    RandomForestClassifier(random_state=42),
    X, y, param_name="max_depth", param_range=param_range,
    cv=5, scoring="accuracy", n_jobs=-1
)

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(10,6))
plt.plot(param_range, train_mean, label="Training Score", color="blue", marker="o")
plt.plot(param_range, test_mean, label="Cross-Validation Score", color="green", marker="s")
plt.title("Validation Curve: Bias-Variance Tradeoff")
plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.legend(loc="best")
plt.grid()
plt.show()


# In[26]:


best_model = RandomForestClassifier(random_state=42)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

score_kf = cross_val_score(best_model, X, y, cv=kf, scoring='accuracy')
score_skf = cross_val_score(best_model, X, y, cv=skf, scoring='accuracy')

print(f"Standard K-Fold Variance: {score_kf.std():.5f}")
print(f"Stratified K-Fold Variance: {score_skf.std():.5f}")


# In[27]:


param_grid = {
    'n_estimators':[50,100,200],
    'max_depth':[5,10,15,20,None],
    'min_samples_split':[2,5,10]
}

print("Running RandomizedSearchCV...")
random_search = RandomizedSearchCV(best_model, param_distributions=param_grid,
                                   n_iter=10, cv=3, random_state=42, n_jobs=-1)
random_search.fit(X, y)
print(f"Best Random Params: {random_search.best_params_}")
print(f"Best Random Score: {random_search.best_score_:.4f}")

print("\nRunning GridSearchCV...")
grid_search = GridSearchCV(best_model, param_grid=param_grid, cv=3, n_jobs=-1)
grid_search.fit(X, y)
print(f"Best Grid Params: {grid_search.best_params_}")
print(f"Best Grid Score: {grid_search.best_score_:.4f}")

final_model = grid_search.best_estimator_


# In[28]:


importances = final_model.feature_importances_
df_importance = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
df_importance = df_importance.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=df_importance, palette='viridis')
plt.title("Global Feature Importance (Heart Disease)")
plt.show()


# In[16]:


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

print("Logistic Regression Accuracy (PCA data):", accuracy)


# In[29]:


explainer = shap.TreeExplainer(final_model)
shap_values = explainer(X)

plt.figure(figsize=(12,8))
plt.title("SHAP Summary Plot - Heart Disease", fontsize=16)
shap.summary_plot(shap_values, X, show=False)
plt.tight_layout()
plt.show()


# In[18]:


from sklearn.metrics import confusion_matrix, classification_report

y_pred = model2.predict(X_test2)

print("Confusion Matrix:")
print(confusion_matrix(y_test2, y_pred))

print("\nClassification Report:")
print(classification_report(y_test2, y_pred))


# In[ ]:


y_prob = model.predict_proba(X_test)[:, 1]


# In[ ]:


from sklearn.metrics import roc_curve, auc

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

print("AUC Score:", roc_auc)


# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], [0,1], linestyle='--')  # Random classifier line

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Heart Disease Model")
plt.legend()
plt.show()


# In[20]:


from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

log_acc = log_model.score(X_test, y_test)
print("Logistic Regression Accuracy:", log_acc)


# In[21]:


from sklearn.svm import SVC

svm_model = SVC(kernel='rbf', probability=True)
svm_model.fit(X_train, y_train)

svm_acc = svm_model.score(X_test, y_test)
print("SVM Accuracy:", svm_acc)


# In[22]:


from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_acc = rf_model.score(X_test, y_test)
print("Random Forest Accuracy:", rf_acc)


# In[23]:


print("\nModel Comparison:")
print("Logistic Regression:", log_acc)
print("SVM:", svm_acc)
print("Random Forest:", rf_acc)


# In[ ]:





# In[ ]:





# In[ ]:




