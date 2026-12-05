# ==========================================
# PART (a) - FEATURE ENGINEERING
# ==========================================

import numpy as np
import pandas as pd
from pathlib import Path
import sqlite3

from features import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_feature_table
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

#Step-2: Build the modelling table, split, and find the leakage

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# PART B - SHARED FEATURE ENGINEERING
# ==========================================

DB_PATH = BASE_DIR / "data" / "tataplay.db"

if not DB_PATH.exists():
    raise FileNotFoundError(
        f"SQLite database not found: {DB_PATH}"
    )

# Build modelling table using shared features.py
with sqlite3.connect(DB_PATH) as connection:

    subscribers_data = build_feature_table(
        connection,
        include_target=True
    )


# Import exact feature definitions
numeric_features = NUMERIC_FEATURES.copy()

categorical_features = CATEGORICAL_FEATURES.copy()

feature_columns = FEATURE_COLUMNS.copy()


# Verify modelling table
print("Modelling table shape:", subscribers_data.shape)

print(
    "Missing recency_days:",
    subscribers_data["recency_days"].isna().sum()
)

print("\nRecharge features:")

print(
    subscribers_data[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days"
        ]
    ].head()
)

print("Churn distribution:")
print(subscribers_data["churned"].value_counts())

print("\nNumeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total features:", len(feature_columns))

print("X shape:", subscribers_data[feature_columns].shape)

print("y shape:", subscribers_data["churned"].shape)


# Leakage columns
leakage_columns = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

# Remove leakage columns if they exist
subscribers_data.drop(
    columns=leakage_columns,
    inplace=True,
    errors="ignore"
)

print("Leakage columns excluded successfully.")

print("Columns identified as leakage:", leakage_columns)
print(subscribers_data)

# Keep only the required columns
subscribers_data = subscribers_data[["subscriber_id"] + feature_columns + ["churned"]]


X = subscribers_data[feature_columns]
y = subscribers_data["churned"]

# Keep IDs separately for later joining predictions
subscriber_ids = subscribers_data["subscriber_id"]

print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total features:", len(feature_columns))

print("X shape:", X.shape)
print("y shape:", y.shape)


#First split - 20% as the test set 
X_rem, X_test, y_rem, y_test, ids_remaining, ids_test = train_test_split(X, y,subscriber_ids,test_size= 0.2,random_state=42, stratify=y)

print("Remaining data:", X_rem.shape)
print("Test data:", X_test.shape)

print("Test churners:", y_test.sum())

#Second split -  train and validation
# Second split: 75% train, 25% validation

X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
    X_rem,
    y_rem,
    ids_remaining,
    test_size=0.25,
    stratify=y_rem,
    random_state=42
)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Test data:", X_test.shape)

print("\nChurners in each dataset:")
print("Train:", y_train.sum())
print("Validation:", y_val.sum())
print("Test:", y_test.sum())

# Create output folder
OUTPUT_DIR = BASE_DIR / "data" / "model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save complete modelling table
subscribers_data.to_csv(
    OUTPUT_DIR / "subscribers_data.csv",
    index=False
)

# Helper function to save each split with subscriber ID
def save_split(X_part, y_part, ids_part, filename):

    result = X_part.copy()

    result.insert(
        0,
        "subscriber_id",
        ids_part.to_numpy()
    )

    result["churned"] = y_part.to_numpy()

    result.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )


# Save three datasets
save_split(X_train, y_train, ids_train, "train.csv")
save_split(X_val, y_val, ids_val, "validation.csv")
save_split(X_test, y_test, ids_test, "test.csv")

print("All modelling datasets saved successfully!")


#Step-3: Preprocess without leakage
# Read the original clean subscriber data
subscribers_source = pd.read_csv(
    BASE_DIR / "data" / "clean" / "subscribers.csv",
    dtype={"subscriber_id": "string"}
)

# Extract the two leakage columns
leakage_source = subscribers_source[
    [
        "subscriber_id",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]
].copy()

# Remove any existing copies first
exp_table = subscribers_data.drop(
    columns=[
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ],
    errors="ignore"
).copy()

# Merge the leakage columns back
exp_table = exp_table.merge(
    leakage_source,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)


exp_table["next_cycle_recharge_inr"] = pd.to_numeric(
    exp_table["next_cycle_recharge_inr"],
    errors="coerce"
)

features_without_leakage = (
    numeric_features + categorical_features
)

features_with_leakage = (
    numeric_features
    + ["next_cycle_recharge_inr"]
    + categorical_features
    + ["closure_request_logged"]
)


# Features WITHOUT leakage
X_without = exp_table[features_without_leakage]

# Features WITH leakage
X_with = exp_table[features_with_leakage]

# Target
y = exp_table["churned"]

print("X without leakage:", X_without.shape)
print("X with leakage:", X_with.shape)
print("Target:", y.shape)


# First split: 20% test data

train_val_idx, test_idx = train_test_split(
    exp_table.index,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Second split: 25% validation data from remaining 80%

train_idx, val_idx = train_test_split(
    train_val_idx,
    test_size=0.25,
    stratify=y.loc[train_val_idx],
    random_state=42
)

# Split target
y_train = y.loc[train_idx]
y_val = y.loc[val_idx]

print("Train:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))


def pipeline(num_cols, cat_cols):

    # Numeric preprocessing
    numeric_transformer = SimpleImputer(
        strategy="median"
    )

    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols)
        ]
    )

    # Complete model pipeline
    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    return model_pipeline


#Train Model 1 – With leakage
# Numeric and categorical features with leakage

numeric_with_leakage = (
    numeric_features + ["next_cycle_recharge_inr"]
)

categorical_with_leakage = (
    categorical_features + ["closure_request_logged"]
)

# Build pipeline
model_with_leakage = pipeline(
    numeric_with_leakage,
    categorical_with_leakage
)

# Prepare training and validation data
X_train_with = X_with.loc[train_idx]
X_val_with = X_with.loc[val_idx]

# Train model
model_with_leakage.fit(
    X_train_with,
    y_train
)

# Predict validation data
pred_with_leakage = model_with_leakage.predict(
    X_val_with
)

# Calculate metrics
accuracy_with = accuracy_score(
    y_val,
    pred_with_leakage
)

f1_with = f1_score(
    y_val,
    pred_with_leakage,
    pos_label=1
)

print("WITH LEAKAGE")
print("Accuracy:", round(accuracy_with, 3))
print("Churn F1:", round(f1_with, 3))


#Train Model 2 – Without leakage
# Build pipeline without leakage
model_without_leakage = pipeline(
    numeric_features,
    categorical_features
)

# Prepare training and validation data
X_train_without = X_without.loc[train_idx]
X_val_without = X_without.loc[val_idx]
X_test_without = X_without.loc[test_idx].copy()

# Train model
model_without_leakage.fit(
    X_train_without,
    y_train
)

# Predict validation data
pred_without_leakage = model_without_leakage.predict(
    X_val_without
)

# Calculate metrics
accuracy_without = accuracy_score(
    y_val,
    pred_without_leakage
)

f1_without = f1_score(
    y_val,
    pred_without_leakage,
    pos_label=1
)

print("\nWITHOUT LEAKAGE")
print("Accuracy:", round(accuracy_without, 3))
print("Churn F1:", round(f1_without, 3))


comparison = pd.DataFrame({
    "Model": ["With Leakage", "Without Leakage"],
    "Accuracy": [accuracy_with, accuracy_without],
    "Churn F1": [f1_with, f1_without]
})

print("MODEL LEAKAGE COMPARISON")
print(comparison.round(3).to_string(index=False))


numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


preprocessor = ColumnTransformer(transformers=[("numerical",numeric_transformer, numeric_features),
                                                ("categorical", categorical_transformer, categorical_features)], remainder = "passthrough")
#ohe = preprocessor.fit_transform(subscribers_df)
#print(ohe)
print("**************************************************************")
#print(ohe.shape)



# Prepare training data
X_train_clean = X_train_without[feature_columns].copy()

# Prepare validation data
X_val_clean = X_val_without[feature_columns].copy()

# Prepare test data
X_test_clean = X_test_without[feature_columns].copy()



#Fit and transform train data
X_train_transformed = preprocessor.fit_transform(X_train_clean)

#Transform val and test data
X_val_transformed = preprocessor.transform(X_val_clean)
X_test_transformed = preprocessor.transform(X_test_clean)

output_columns = preprocessor.get_feature_names_out()

print("Number of output columns:", len(output_columns))

print("\nOutput column names:")

print(output_columns)


# Get numeric imputer

numeric_imputer = (
    preprocessor
    .named_transformers_["numerical"]
    .named_steps["imputer"]
)

# Extract learned median for age

age_index = numeric_features.index("age")

learned_age_median = numeric_imputer.statistics_[age_index]

print("Learned median age:", learned_age_median)


# Get StandardScaler

numeric_scaler = (
    preprocessor
    .named_transformers_["numerical"]
    .named_steps["scaler"]
)

# Get tenure_months position

tenure_index = numeric_features.index("tenure_months")

# Training-data mean learned by scaler

training_tenure_mean = numeric_scaler.mean_[tenure_index]

# Full-data mean
# X_without contains all 2400 subscribers

full_data_tenure_mean = X_without["tenure_months"].mean()

print("Training scaler mean:", round(training_tenure_mean, 2))

print("Full-data mean:", round(full_data_tenure_mean, 2))

#Step-4: Baseline, simple models, and overfitting

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone

# Generate predictions: always Stay (0)

baseline_pred = [0] * len(y_val)

# Calculate accuracy

baseline_accuracy = accuracy_score(y_val,baseline_pred)

# Calculate churn-class F1

baseline_f1 = f1_score(y_val,baseline_pred,pos_label=1,zero_division=0)

print("MAJORITY CLASS BASELINE")

print("Accuracy:", round(baseline_accuracy, 3))
print("Churn F1:", round(baseline_f1, 3))


def model_pipeline(classifier):

    model_pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),

        ("classifier", classifier)
    ])

    return model_pipeline



# Create Logistic Regression pipeline

logistic_model = model_pipeline(LogisticRegression(max_iter=1000))

# Train model

logistic_model.fit(X_train_clean,y_train)

# Predict validation data

logistic_predictions = logistic_model.predict(X_val_clean)

# Calculate accuracy

logistic_accuracy = accuracy_score(y_val,logistic_predictions)

# Calculate precision

logistic_precision = precision_score(
    y_val,
    logistic_predictions,
    pos_label=1,
    zero_division=0
)

# Calculate recall

logistic_recall = recall_score(
    y_val,
    logistic_predictions,
    pos_label=1,
    zero_division=0
)

# Calculate F1 score

logistic_f1 = f1_score(
    y_val,
    logistic_predictions,
    pos_label=1,
    zero_division=0
)

print("LOGISTIC REGRESSION")

print("Accuracy:", round(logistic_accuracy, 3))
print("Precision:", round(logistic_precision, 3))
print("Recall:", round(logistic_recall, 3))
print("F1 Score:", round(logistic_f1, 3))


# Create unrestricted Decision Tree pipeline

tree_model = model_pipeline(DecisionTreeClassifier(random_state=42))

# Train model

tree_model.fit(
    X_train_clean,
    y_train
)

# Predict training data

tree_train_predictions = tree_model.predict(
    X_train_clean
)

# Predict validation data

tree_val_predictions = tree_model.predict(
    X_val_clean
)

# Training accuracy

tree_train_accuracy = accuracy_score(
    y_train,
    tree_train_predictions
)

# Validation F1

tree_val_f1 = f1_score(
    y_val,
    tree_val_predictions,
    pos_label=1,
    zero_division=0
)

print("UNRESTRICTED DECISION TREE")

print("Training Accuracy:", round(tree_train_accuracy, 3))
print("Validation F1:", round(tree_val_f1, 3))


# Create Random Forest pipeline

rf_model = model_pipeline(RandomForestClassifier(n_estimators=100,random_state=42))

# Train model

rf_model.fit(
    X_train_clean,
    y_train
)

# Predict training data

rf_train_predictions = rf_model.predict(
    X_train_clean
)

# Predict validation data

rf_val_predictions = rf_model.predict(
    X_val_clean
)

# Training accuracy

rf_train_accuracy = accuracy_score(
    y_train,
    rf_train_predictions
)

# Validation F1

rf_val_f1 = f1_score(
    y_val,
    rf_val_predictions,
    pos_label=1,
    zero_division=0
)

print("RANDOM FOREST")

print("Training Accuracy:", round(rf_train_accuracy, 3))
print("Validation F1:", round(rf_val_f1, 3))

model_comparison = pd.DataFrame({

    "Model": [
        "Majority Baseline",
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "Training Accuracy": [
        None,
        None,
        tree_train_accuracy,
        rf_train_accuracy
    ],

    "Validation Accuracy": [
        baseline_accuracy,
        logistic_accuracy,
        accuracy_score(y_val, tree_val_predictions),
        accuracy_score(y_val, rf_val_predictions)
    ],

    "Validation Precision": [
        None,
        logistic_precision,
        None,
        None
    ],

    "Validation Recall": [
        None,
        logistic_recall,
        None,
        None
    ],

    "Validation Churn F1": [
        baseline_f1,
        logistic_f1,
        tree_val_f1,
        rf_val_f1
    ]

})

print("MODEL COMPARISON")
print(comparison.round(3).to_string(index=False))


# Store results

depth_results = []

# Sweep Decision Tree max_depth from 1 to 10

for depth in range(1, 11):

    # Create Decision Tree pipeline

    depth_model = model_pipeline(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    # Train model

    depth_model.fit(
        X_train_clean,
        y_train
    )

    # Training predictions

    train_predictions = depth_model.predict(
        X_train_clean
    )

    # Validation predictions

    val_predictions = depth_model.predict(
        X_val_clean
    )

    # Calculate training accuracy

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    # Calculate validation churn F1

    validation_f1 = f1_score(
        y_val,
        val_predictions,
        pos_label=1,
        zero_division=0
    )

    # Store results

    depth_results.append({

        "max_depth": depth,

        "training_accuracy": train_accuracy,

        "validation_f1": validation_f1

    })


# Create results DataFrame

depth_table = pd.DataFrame(depth_results)

# Display results

print("DECISION TREE DEPTH COMPARISON")

print(depth_table.round(3).to_string(index=False))

#Find the best tree depth
best_depth_row = depth_table.loc[
    depth_table["validation_f1"].idxmax()
]

print("\nBEST DECISION TREE DEPTH")

print("Best depth:", best_depth_row["max_depth"])

print(
    "Best validation F1:",
    round(best_depth_row["validation_f1"], 3)
)
#Step-5: Tune with cross-validation
from sklearn.model_selection import StratifiedKFold, GridSearchCV, ParameterGrid

print("Training features:", X_train_clean.shape)
print("Training target:", y_train.shape)

print("Churn distribution:")
print(y_train.value_counts())

# Create 5-fold stratified cross-validation

skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

# Create Logistic Regression pipeline

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", clone(preprocessor)),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Define Logistic Regression hyperparameters

logistic_param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

#GridSearchCV for Logistic Regression
logistic_search = GridSearchCV(estimator=logistic_pipeline,param_grid=logistic_param_grid,
    scoring="f1",
    cv=skf,
    n_jobs=-1, #parallel training
    refit=True
)

# Run hyperparameter tuning

logistic_search.fit(X_train_clean,y_train)


# Best hyperparameters

print("Best Logistic Regression Parameters:")
print(logistic_search.best_params_)

# Best mean cross-validation F1

print("Best Cross-validation F1:",round(logistic_search.best_score_, 3))

# Best candidate index

best_index = logistic_search.best_index_

# Standard deviation of the best candidate

logistic_std = logistic_search.cv_results_[
    "std_test_score"
][best_index]

print("Cross-validation F1 Standard Deviation:",round(logistic_std, 3))


# Create Random Forest pipeline

rf_pipeline = Pipeline(steps=[

    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        random_state=42
    ))

])

rf_param_grid = {

    "classifier__n_estimators": [50, 100, 150],

    "classifier__max_depth": [3, 4, 5, 6, 8],

    "classifier__max_features": [3, 4, 5]
}

# Count all Random Forest combinations

rf_combinations = len(
    list(ParameterGrid(rf_param_grid))
)

print("Random Forest combinations:", rf_combinations)


# Number of cross-validation folds

number_of_folds = skf.get_n_splits()

# Total cross-validation fits

total_rf_fits = rf_combinations * number_of_folds

print("Total Random Forest Cross-validation model fits:", total_rf_fits)


#GridSearchCV for Random Forest
rf_search = GridSearchCV(

    estimator=rf_pipeline,

    param_grid=rf_param_grid,

    scoring="f1",

    cv=skf,

    n_jobs=-1,

    refit=True

)

# Perform Random Forest hyperparameter tuning

rf_search.fit(X_train_clean,y_train)


# Best parameters

print("Best Random Forest Parameters:")
print(rf_search.best_params_)

# Best mean CV F1

print("Best Cross-validation F1:",round(rf_search.best_score_, 3))

# Standard deviation

rf_best_index = rf_search.best_index_

rf_std = rf_search.cv_results_[
    "std_test_score"
][rf_best_index]

print("Cross-validation F1 Standard Deviation:",round(rf_std, 3))


# Create Cross-validation comparison DataFrame

cv_comparison = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],

    "Best Parameters": [
        logistic_search.best_params_,
        rf_search.best_params_
    ],

    "Mean CV F1": [
        logistic_search.best_score_,
        rf_search.best_score_
    ],

    "CV F1 Std": [
        logistic_std,
        rf_std
    ]

})

print("CROSS-VALIDATION COMPARISON")

print(cv_comparison.to_string(index=False))


import joblib

# Save best Logistic Regression pipeline
joblib.dump(
    logistic_search.best_estimator_,
    "best_logistic_model.pkl"
)

# Save best Random Forest pipeline
joblib.dump(
    rf_search.best_estimator_,
    "best_random_forest_model.pkl"
)

print("Best models saved successfully")



#Step-6: Choose the alert threshold by cost, then evaluate once on the test set
# Extract the best tuned models

tuned_rf = rf_search.best_estimator_
tuned_lr = logistic_search.best_estimator_

# Store both models in a dictionary

models = {
    "Random Forest": tuned_rf,
    "Logistic Regression": tuned_lr
}

def get_churn_probabilities(model, X):

    classes = list(model.classes_)

    churn_index = classes.index(1)

    probabilities = model.predict_proba(X)[:, churn_index]

    return probabilities

def calculate_cost(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    total_cost = (1200 * fn) + (300 * fp)

    return tn, fp, fn, tp, total_cost

#try every threshold from 0.10 to 0.90 in steps of 0.05
# Step 7: Find the cheapest threshold using validation data

thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

validation_results = {}
validation_curve = []

# Convert validation target into a NumPy array
y_val_array = np.asarray(y_val).ravel()

# Loop through both tuned models
for model_name, model in models.items():

    # Get churn probabilities from validation data
    probabilities = get_churn_probabilities(model, X_val)

    threshold_costs = []

    # Try every threshold
    for threshold in thresholds:

        # Convert probabilities into predictions
        predictions = (probabilities >= threshold).astype(int)

        # Calculate confusion matrix and cost
        tn, fp, fn, tp, cost = calculate_cost(
            y_val_array,
            predictions
        )

        threshold_costs.append(cost)

        # Store every threshold result
        validation_curve.append({
            "Model": model_name,
            "Threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Validation Cost": cost
        })

    # Find minimum validation cost
    best_index = int(np.argmin(threshold_costs))

    best_threshold = thresholds[best_index]
    best_cost = threshold_costs[best_index]

    # Store the optimal result for this model
    validation_results[model_name] = {
        "Best Threshold": best_threshold,
        "Validation Cost": best_cost
    }


# Step 8: Display best threshold and validation cost

validation_summary = pd.DataFrame(validation_results).T

print("\nBEST VALIDATION RESULTS")
print(validation_summary)


# Display all threshold costs

validation_df = pd.DataFrame(validation_curve)

for model_name in models:

    print("\nThreshold costs for:", model_name)

    model_data = validation_df[
        validation_df["Model"] == model_name
    ]

    print(model_data.to_string(index=False))


# Step 9: Verify validation data

print("\nVALIDATION DATA INFORMATION")

print("X_val shape:", X_val.shape)
print("y_val shape:", y_val_array.shape)

print("\nValidation target distribution:")

print(
    pd.Series(y_val_array)
    .value_counts()
    .sort_index()
)


# Step 10: Select one model using validation cost

select_model_name = min(
    validation_results,
    key=lambda name: validation_results[name]["Validation Cost"]
)

print("\nSELECTED MODEL:", select_model_name)

print(
    "Selected Threshold:",
    validation_results[select_model_name]["Best Threshold"]
)

print(
    "Selected Validation Cost:",
    validation_results[select_model_name]["Validation Cost"]
)


# Step 11: Plot validation cost curve

import matplotlib.pyplot as plt

for model_name in models:

    model_data = validation_df[
        validation_df["Model"] == model_name
    ]

    plt.plot(
        model_data["Threshold"],
        model_data["Validation Cost"],
        marker="o",
        label=model_name
    )

plt.xlabel("Threshold")
plt.ylabel("Validation Cost (INR)")
plt.title("Validation Cost vs Threshold")
plt.legend()
plt.grid(True)
plt.show()

#Select one model using the validation cost, not the test result
select_model_name = min(
    validation_results,
    key=lambda name: validation_results[name]["Validation Cost"]
)

print("Selected Model:", select_model_name)

print(
    "Selected Threshold:",
    validation_results[select_model_name]["Best Threshold"]
)

print(
    "Selected Validation Cost:",
    validation_results[select_model_name]["Validation Cost"]
)

#Evaluate on both models -  test data
def evaluate_model(y_true, y_pred):

    tn, fp, fn, tp, cost = calculate_cost(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Total Cost (INR)": cost
    }


test_results = []

for model_name, model in models.items():

    # Retrieve the threshold selected using validation data
    best_threshold = validation_results[model_name]["Best Threshold"]

    # Get churn probabilities on test data
    test_probabilities = get_churn_probabilities(
        model,
        X_test
    )

    # Generate test predictions using the fixed threshold
    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    # Calculate evaluation metrics
    metrics = evaluate_model(
        y_test,
        test_predictions
    )

    metrics["Model"] = model_name
    metrics["Threshold"] = best_threshold

    test_results.append(metrics)
# Display test results
test_df = pd.DataFrame(test_results)

test_df = test_df.set_index("Model")
print(test_df.round(3))

# Display Random Forest test results separately

print("RANDOM FOREST TEST RESULTS")

print(
    "Recall:",
    test_df.loc["Random Forest", "Recall"]
)
print(
    "F1 Score:",
    test_df.loc["Random Forest", "F1"]
)

print(
    "Total Cost:",
    test_df.loc["Random Forest", "Total Cost (INR)"]
)

# Display Logistic Regression test results separately

print("LOGISTIC REGRESSION TEST RESULTS")

print(
    "Recall:",
    test_df.loc["Logistic Regression", "Recall"]
)

print(
    "F1 Score:",
    test_df.loc["Logistic Regression", "F1"]
)

print(
    "Total Cost:",
    test_df.loc["Logistic Regression", "Total Cost (INR)"]
)

no_action_predictions = np.zeros(
    len(y_test),
    dtype=int
)

no_action_metrics = evaluate_model(
    y_test,
    no_action_predictions
)

print("No Action Cost:", no_action_metrics["Total Cost (INR)"])
offer_all_predictions = np.ones(
    len(y_test),
    dtype=int
)
offer_all_metrics = evaluate_model(
    y_test,
    offer_all_predictions
)

print("Offer Everybody Cost:", offer_all_metrics["Total Cost (INR)"])
# Convert baseline results into a DataFrame

baseline_results = pd.DataFrame(
    [
        {
            "Model": "No Action",
            "Threshold": "-",
            **no_action_metrics
        },
        {
            "Model": "Offer Everybody",
            "Threshold": "-",
            **offer_all_metrics
        }
    ]
).set_index("Model")


# Combine model results with baseline results

final_results = pd.concat(
    [test_df, baseline_results]
)

print(final_results.round(3))


# Retrieve the selected model's test results

selected_test = test_df.loc[select_model_name]

# Calculate the maximum acceptable cost
no_action_cost = no_action_metrics["Total Cost (INR)"]

max_allowed_cost = 0.60 * no_action_cost

# Check all three conditions
cost_check = (
    selected_test["Total Cost (INR)"] <= max_allowed_cost
)

recall_check = (
    selected_test["Recall"] >= 0.55
)

f1_check = (
    selected_test["F1"] >= 0.50
)

print("Selected Model:", select_model_name)

print("Maximum Allowed Cost:", max_allowed_cost)

print("Actual Test Cost:", selected_test["Total Cost (INR)"])

print("Cost Requirement:", cost_check)
print("Recall Requirement:", recall_check)
print("F1 Requirement:", f1_check)

if cost_check and recall_check and f1_check:

    print("PASS: Selected model satisfies all requirements.")

else:

    print("FAIL: Selected model does not satisfy all requirements.")




# ==========================================
# Step-7: - EXPLAIN, PERSIST AND SCORE
# ==========================================

# Step 1: Extract the best Random Forest pipeline

rf_best_pipeline = rf_search.best_estimator_

# Extract the fitted preprocessing component
rf_preprocessor = rf_best_pipeline.named_steps["preprocessor"]

# Extract the trained Random Forest classifier
rf_classifier = rf_best_pipeline.named_steps["classifier"]


# Step 2: Get transformed feature names

rf_feature_names = rf_preprocessor.get_feature_names_out()

# Get feature importance values
rf_importances = rf_classifier.feature_importances_


# Step 3: Create a feature importance DataFrame

rf_importance_df = pd.DataFrame({
    "Feature": rf_feature_names,
    "Importance": rf_importances
})


# Step 4: Sort features by importance

rf_importance_df = rf_importance_df.sort_values(
    by="Importance",
    ascending=False
)


# Step 5: Select top five features

top5_features = rf_importance_df.head(5).copy()


# Step 6: Add business interpretations

def rf_business_reading(feature):

    raw_feature = feature.split("__", 1)[-1]

    readings = {
        "support_calls_90d":
            "Repeated support contacts can indicate customer dissatisfaction or unresolved service issues.",

        "recency_days":
            "A longer gap since the last successful recharge may indicate declining customer engagement.",

        "tenure_months":
            "Customer tenure represents the length of the customer relationship and may reflect loyalty.",

        "n_failed_6m":
            "Frequent failed recharges may indicate payment friction and a possible risk of churn.",

        "n_success_6m":
            "Successful recharge frequency provides an indication of recent customer activity.",

        "monthly_recharge_inr":
            "Monthly recharge spending represents the customer's financial engagement with the service."
    }

    if raw_feature in readings:
        return readings[raw_feature]

    if raw_feature.startswith("city_"):
        return "Location category may capture regional differences in customer behaviour."

    if raw_feature.startswith("plan_id_"):
        return "Subscription plan category may capture differences in customer preferences."

    return (
        "This feature helps the model distinguish customer patterns "
        "associated with churn risk."
    )


top5_features["Business Reading"] = (
    top5_features["Feature"].apply(rf_business_reading)
)


# Display results

print("\nTOP FIVE RANDOM FOREST FEATURES")

print(
    top5_features.round(4).to_string(index=False)
)

rf_best_pipeline = rf_search.best_estimator_
rf_preprocessor = rf_best_pipeline.named_steps["preprocessor"]
rf_feature_names = rf_preprocessor.get_feature_names_out()

rf_importances = rf_classifier.feature_importances_

top5_features = rf_importance_df.head(5)




# Step 3: Extract the best Logistic Regression pipeline

lr_best_pipeline = logistic_search.best_estimator_

# Extract the fitted preprocessor
lr_preprocessor = lr_best_pipeline.named_steps["preprocessor"]

# Extract the Logistic Regression classifier
lr_classifier = lr_best_pipeline.named_steps["classifier"]


# Get transformed feature names
lr_feature_names = lr_preprocessor.get_feature_names_out()

# Get coefficient values for churn class 1
lr_coefficients = lr_classifier.coef_[0]


# Create coefficient DataFrame

lr_coefficient_df = pd.DataFrame({
    "Feature": lr_feature_names,
    "Coefficient": lr_coefficients
})


# Select three required features

required_features = [
    "support_calls_90d",
    "tenure_months",
    "n_failed_6m"
]


# Extract the three coefficients

selected_coefficients = []

for feature in required_features:

    matching_row = lr_coefficient_df[
        lr_coefficient_df["Feature"].str.endswith(
            "__" + feature
        )
    ]

    if matching_row.empty:
        raise ValueError(
            f"Feature not found: {feature}"
        )

    selected_coefficients.append(
        matching_row.iloc[0]
    )


# Create final coefficient table

selected_lr_df = pd.DataFrame(selected_coefficients)

# Determine coefficient signs

selected_lr_df["Sign"] = np.where(
    selected_lr_df["Coefficient"] > 0,
    "Positive",
    np.where(
        selected_lr_df["Coefficient"] < 0,
        "Negative",
        "Zero"
    )
)


# Add business interpretations

business_readings = {
    "numerical__support_calls_90d":
        "More support calls are associated with higher churn odds, possibly reflecting dissatisfaction.",

    "numerical__tenure_months":
        "Longer tenure is associated with lower churn odds, suggesting a more established customer relationship.",

    "numerical__n_failed_6m":
        "More failed recharges are associated with higher churn odds, potentially indicating payment difficulties."
}

selected_lr_df["Business Reading"] = (
    selected_lr_df["Feature"].map(business_readings)
)


print("LOGISTIC REGRESSION COEFFICIENT ANALYSIS")

print(
    selected_lr_df.round(4).to_string(index=False)
)

lr_best_pipeline = logistic_search.best_estimator_
lr_coefficients = lr_classifier.coef_[0]


# ==========================================
# PART B - SAVE THE SELECTED MODEL
# ==========================================


# Step 1: Create outputs folder

OUTPUTS_DIR = BASE_DIR / "outputs"

OUTPUTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Step 2: Retrieve selected model

selected_pipeline = models[select_model_name]

# Retrieve selected threshold
selected_threshold = validation_results[
    select_model_name
]["Best Threshold"]


print("\nSELECTED MODEL:", select_model_name)
print("SELECTED THRESHOLD:", selected_threshold)


# Step 3: Define model save path

model_path = OUTPUTS_DIR / "churn_model.joblib"


# Step 4: Save the selected pipeline

joblib.dump(
    selected_pipeline,
    model_path
)

print("Selected pipeline saved successfully:", model_path)

OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
selected_pipeline = models[select_model_name]
joblib.dump(selected_pipeline, model_path)


# Step 4: Reload the saved pipeline

loaded_pipeline = joblib.load(model_path)

print("\nSelected pipeline loaded successfully")


# Step 5: Generate predictions using the original pipeline

original_test_probabilities = get_churn_probabilities(
    selected_pipeline,
    X_test_clean
)

original_test_predictions = (
    original_test_probabilities >= selected_threshold
).astype(int)


# Step 6: Generate predictions using the reloaded pipeline

reloaded_test_probabilities = get_churn_probabilities(
    loaded_pipeline,
    X_test_clean
)

reloaded_test_predictions = (
    reloaded_test_probabilities >= selected_threshold
).astype(int)


# Step 7: Compare original and reloaded predictions

predictions_match = np.array_equal(
    original_test_predictions,
    reloaded_test_predictions
)

probabilities_match = np.allclose(
    original_test_probabilities,
    reloaded_test_probabilities,
    rtol=0,
    atol=1e-12
)


print("\nMODEL REPRODUCIBILITY CHECK")

print("Original predictions:", len(original_test_predictions))

print("Reloaded predictions:", len(reloaded_test_predictions))

print("Predictions identical:", predictions_match)

print("Probabilities identical:", probabilities_match)


assert predictions_match, "Reloaded model predictions do not match!"

assert probabilities_match, "Reloaded model probabilities do not match!"


print("PASS: Saved and reloaded model produces identical predictions.")

# ==========================================
# PART C - GENERATE TEST SCORES CSV
# ==========================================

# Step 1: Get test subscriber IDs
test_subscriber_ids = subscribers_data.loc[
    X_test_clean.index,
    "subscriber_id"
].to_numpy()


# Step 2: Create test scores DataFrame
test_scores = pd.DataFrame({

    "subscriber_id": test_subscriber_ids,

    "churn_probability": reloaded_test_probabilities,

    "churned": reloaded_test_predictions
})


# Step 3: Verify output
print("\nTEST SCORES INFORMATION")

print("Shape:", test_scores.shape)

print(test_scores.head())


# Step 4: Validate 480 test subscribers
assert len(test_scores) == 480

assert test_scores["subscriber_id"].nunique() == 480

assert list(test_scores.columns) == [
    "subscriber_id",
    "churn_probability",
    "churned"
]


# Step 5: Save CSV
scores_path = OUTPUTS_DIR / "test_scores.csv"

test_scores.to_csv(
    scores_path,
    index=False
)

print("\nTest scores saved successfully!")
print("File location:", scores_path)
print("Final shape:", test_scores.shape)


check_df = pd.read_csv(
    OUTPUTS_DIR / "test_scores.csv"
)

print("FINAL TEST SCORES VERIFICATION")

print("Shape:", check_df.shape)

print("Columns:", check_df.columns.tolist())

print("Unique subscribers:",
      check_df["subscriber_id"].nunique())

assert check_df.shape == (480, 3)

assert check_df["subscriber_id"].nunique() == 480

assert check_df.columns.tolist() == [
    "subscriber_id",
    "churn_probability",
    "churned"
]

print("PASS: Test scores verified")
