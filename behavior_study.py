# Step 0: Import required libraries and read the dataset.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Take a look at the dataset.

df = pd.read_csv("personality_datasert.csv")

print(df.head())
print(df.info())
print(df.describe())

# Step 2: Visualize distributions of the features.
cat_cols = df.select_dtypes(include="object").columns.tolist()
print(cat_cols)
num_cols = df.select_dtypes(include=["int64","float64"]).columns.tolist()
df[num_cols]=df[num_cols].astype("int64")
print(num_cols)

n_cols = 3
n_rows = 1

fig,axes = plt.subplots(n_rows,n_cols,figsize=(n_cols*5,n_rows*5))
for i,col in enumerate(cat_cols):
    df[col].value_counts().plot.pie(
        ax=axes[i],
        autopct='%1.1f%%',
        startangle=90,
        colors=['#008000', '#ff0000'],
        wedgeprops={'edgecolor': 'black'}
    )
    axes[i].set_title(col)
    axes[i].set_ylabel('')

plt.tight_layout()
plt.show() 


fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    axes[i].hist(df[col], bins=20, edgecolor='black')
    axes[i].set_title(f'{col} Histogram')

# Close the empty subplot if exists.
for j in range(len(num_cols), len(axes)):
    axes[j].axis('off')

plt.tight_layout()
plt.show()

# Step 3: Comparative analysis of features.
# Step 3.1: Numerical analysis on categorical features.

for cat in cat_cols:
    melted = df.melt(id_vars=cat, value_vars=num_cols, var_name='Feature', value_name='Value')

    plt.figure(figsize=(12, 6))
    sns.boxplot(data=melted, x='Feature', y='Value', hue=cat, palette='Set2')
    plt.title(f'Distribution of Numerical Features by {cat}')
    plt.xticks(rotation=20)
    plt.legend(title=cat)
    plt.tight_layout()
    plt.show()


# Step 3.2: Correlation matrix amongst numerical features.
plt.figure(figsize=(10, 7))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Numerical Features Correlation Heatmap')
plt.show()

# Step 3.3: Pair plots amongst numerical features with personality types.
sns.pairplot(df[num_cols+["Personality"]],hue="Personality", corner=True)
plt.show()

# Step 4: Last check before machine learning.
# Step 4.1: Outlier check

from scipy.stats import zscore
df_z = df[num_cols].apply(zscore)
outliers = (df_z.abs() > 3).sum()
print("Outlier counts: (z-score > 3):\n", outliers)

#Step 4.2: Skewness check
print(round(df[num_cols].skew(),2))


# Step 5: Machine Learning
# Step 5.1: Preprocessing the data
X = df.drop(columns=['Personality'])
y = df['Personality']

# Step 5.2: Random Forest Classifier
from sklearn.preprocessing import LabelEncoder

le_stage = LabelEncoder()
le_drained = LabelEncoder()
le_personality = LabelEncoder() # extrovert:1 introvert:0

X['Stage_fear'] = le_stage.fit_transform(X['Stage_fear'])
X['Drained_after_socializing'] = le_drained.fit_transform(X['Drained_after_socializing'])
y_encoded = le_personality.fit_transform(y)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train,y_train)
y_pred = rf_model.predict(X_test)


from sklearn.metrics import classification_report, confusion_matrix,accuracy_score

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Extrovert', 'Introvert']))

print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# Step 5.3: Logistic Regression
from sklearn.preprocessing import StandardScaler

X_train_lr = X_train.copy() # Copy X for scaling.
X_test_lr = X_test.copy()

scaler = StandardScaler() # Scale numerical columns. 
X_train_lr[num_cols] = scaler.fit_transform(X_train_lr[num_cols])
X_test_lr[num_cols] = scaler.transform(X_test_lr[num_cols])

from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_lr, y_train)

y_pred_lr = lr_model.predict(X_test_lr)

print("🔹 Logistic Regression Results:")
print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr, target_names=['Extrovert', 'Introvert']))
print("Accuracy:", accuracy_score(y_test, y_pred_lr))

# Step 5.4: Continue with logistic regression, feature importance

coefficients = lr_model.coef_[0]  
features = X.columns
 
importance_df = pd.DataFrame({
    'Feature': features,
    'Coefficient': coefficients,
    'Abs_Coefficient': np.abs(coefficients)
}).sort_values(by='Abs_Coefficient', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df, y='Feature', x='Coefficient', palette='coolwarm')
plt.title("Feature Importance (Logistic Regression Coefficients)")
plt.axvline(0, color='gray', linestyle='--')
plt.tight_layout()
plt.show()

# Step 6: Enhancing the model with cross-validation.

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold,cross_val_score

lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Scaling for numerical features.
    ('logreg', LogisticRegression(max_iter=1000, random_state=42))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(lr_pipeline, X, y_encoded, cv=cv, scoring='accuracy')
print(f"Cross-Validated Accuracy Scores: {cv_scores}")
print(f"Mean Accuracy: {cv_scores.mean():.3f} | Std Dev: {cv_scores.std():.3f}")

# Step 7: Save the trained model

import joblib
joblib.dump(lr_model, 'logistic_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

