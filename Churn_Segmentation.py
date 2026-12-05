import os
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error)

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==========================================
# Step-1: Cluster with K-Means
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

# Load clean datasets
subscribers_df = pd.read_csv(
    BASE_DIR / "data" / "clean" / "subscribers.csv",
    dtype={"subscriber_id": "string"}
)
print(subscribers_df)


#select the required features
features = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

X = subscribers_df[features].copy()

print("Shape of selected data:", X.shape)
print("\nMissing values:")
print(X.isnull().sum())

#Perform standardisation
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Standardised data shape:", X_scaled.shape)

#K-means for K = 2 to 8
results = []

for k in range(2, 9):

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)

    cluster_labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_

    silhouette = silhouette_score(X_scaled, cluster_labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

results_df = pd.DataFrame(results)

print(results_df.round({
    "Inertia": 1,
    "Silhouette": 3
}))

#plot elbow graph
plt.figure(figsize=(8, 5))

plt.plot(
    results_df["K"],
    results_df["Inertia"],
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for K-means Clustering")

plt.xticks(range(2, 9))
plt.grid(True)

plt.show()

#Choose the final K and fit the final model
k = 3

final_kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)

subscribers_df["cluster"] = final_kmeans.fit_predict(X_scaled)

print(subscribers_df[["subscriber_id", "cluster"]].head())

print("\nCluster counts:")
print(subscribers_df["cluster"].value_counts().sort_index())


cluster_profile = subscribers_df.groupby("cluster")[features].mean().round(1)

cluster_profile.insert(
    0,
    "subscriber_count",
    subscribers_df.groupby("cluster").size()
)

print(cluster_profile)


# ==========================================
# Step-2: Profile, name and assign
# ==========================================
# Premium: Segment with the highest average monthly recharge.
# At-Risk: Segment with the highest churn rate.

segment = subscribers_df.groupby("cluster").agg(

    subscriber_count=("subscriber_id", "count"),

    mean_tenure_months=("tenure_months", "mean"),

    mean_hours_watched_per_week=("hours_watched_per_week", "mean"),

    mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),

    churn_rate=("churned", "mean")

)

segment["churn_rate"] = segment["churn_rate"] * 100

segment = segment.round(2)

print(segment)


premium_cluster = segment["mean_monthly_recharge_inr"].idxmax()

at_risk_cluster = segment["churn_rate"].idxmax()

print("Premium Cluster:", premium_cluster)
print("At-Risk Cluster:", at_risk_cluster)

#Assign business names and recommended actions
segment_names = {}
recommended_actions = {}

for cluster_id in segment.index:

    if cluster_id == premium_cluster and cluster_id == at_risk_cluster:

        segment_names[cluster_id] = "Premium At-Risk"

        recommended_actions[cluster_id] = (
            "Protect high-value subscribers through immediate "
            "personalised retention offers."
        )

    elif cluster_id == premium_cluster:

        segment_names[cluster_id] = "Premium"

        recommended_actions[cluster_id] = (
            "Reward loyal subscribers with premium benefits "
            "and suitable recharge upgrades."
        )

    elif cluster_id == at_risk_cluster:

        segment_names[cluster_id] = "At-Risk"

        recommended_actions[cluster_id] = (
            "Initiate proactive retention campaigns and "
            "offer personalised recharge incentives."
        )

    else:

        segment_names[cluster_id] = "Core Subscribers"

        recommended_actions[cluster_id] = (
            "Improve engagement through personalised content "
            "recommendations and auto-renewal incentives."
        )

segment["segment_name"] = segment.index.map(segment_names)

segment["recommended_action"] = segment.index.map(recommended_actions)

print(segment)

#Assign a new subscriber manually
n_subscriber = pd.DataFrame({

    "tenure_months": [4],

    "hours_watched_per_week": [15],

    "monthly_recharge_inr": [520]

})

print(n_subscriber)

#Standardize the new subscriber
new_scaled = scaler.transform(n_subscriber)

print("Standardised new subscriber:")
print(new_scaled)

#Calculate Euclidean distance to every centroid
centroids = final_kmeans.cluster_centers_

distances = np.linalg.norm(
    centroids - new_scaled[0],
    axis=1
)

print("Distances from new subscriber to each centroid:")

for cluster_id, distance in enumerate(distances):

    print(
        "Cluster:", cluster_id,
        "Distance:", round(distance, 4)
    )

#Identify the nearest cluster

nearest_cluster = np.argmin(distances)

print("Nearest Cluster:", nearest_cluster)

print("Business Segment:", segment_names[nearest_cluster])

print("Minimum Distance:", round(distances[nearest_cluster], 4))


#Verify using KMeans.predict()
predicted_cluster = final_kmeans.predict(new_scaled)[0]

print("Manual Assignment:", nearest_cluster)

print("KMeans Prediction:", predicted_cluster)

if nearest_cluster == predicted_cluster:

    print("Verified: Both assignments match.")

else:

    print("Error: Assignments do not match.")


distance_table = pd.DataFrame({

    "cluster_id": range(k),

    "segment_name": [
        segment_names[i] for i in range(k)
    ],

    "euclidean_distance": distances

}).sort_values("euclidean_distance")

print(distance_table.round(4))


#Export to segments.csv
segments_df = subscribers_df[
    ["subscriber_id", "cluster"]
].copy()

segments_df = segments_df.rename(

    columns={"cluster": "segment_id"}

)

segments_df["segment_name"] = segments_df["segment_id"].map(
    segment_names
)

segments_df = segments_df[
    ["subscriber_id", "segment_id", "segment_name"]
]

os.makedirs("outputs", exist_ok=True)

segments_df.to_csv(
    "outputs/segments.csv",
    index=False
)

print("File saved successfully!")

print("Shape:", segments_df.shape)

print(segments_df.head())


#Print the results
print("Total subscribers:", len(segments_df))

print("Unique subscribers:", segments_df["subscriber_id"].nunique())

print("Missing values:")
print(segments_df.isnull().sum())

print("\nSegment distribution:")
print(segments_df["segment_name"].value_counts())

print("\nOutput columns:")
print(segments_df.columns.tolist())


# ===========================================================
#Step-3: Collinearity, and a spend model with Ridge and Lasso
# ===========================================================

#Select the five columns for collinearity analysis

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

corr_df = subscribers_df[
    [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched"
    ]
]

print("Correlation matrix:")
print(corr_df.corr().round(3))

#Find every pair with absolute correlation above 0.9

corr_matrix = corr_df.corr()

high_corr_pairs = []

columns = corr_matrix.columns

for i in range(len(columns)):

    for j in range(i + 1, len(columns)):

        correlation = corr_matrix.iloc[i, j]

        if abs(correlation) > 0.9:

            high_corr_pairs.append({

                "Feature 1": columns[i],

                "Feature 2": columns[j],

                "Correlation": correlation

            })

high_corr_df = pd.DataFrame(high_corr_pairs)

print("\nHighly correlated feature pairs:")
print(high_corr_df.round(3))


#Predict next-cycle recharge using Linear, Ridge and Lasso
#Select active subscribers and model features
model_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

active_df = subscribers_df[
    subscribers_df["churned"] == 0
][model_features + [target]].copy()

print("Active subscriber shape:", active_df.shape)

print("\nMissing values:")
print(active_df.isnull().sum())

active_df = active_df.dropna(
    subset=model_features + [target]
)

print("Shape after removing missing values:", active_df.shape)

active_df = active_df.dropna(
    subset=model_features + [target]
)

print("Shape after removing missing values:", active_df.shape)

#Assign X and y
X = active_df[model_features]

y = active_df[target]

print("X shape:", X.shape)

print("y shape:", y.shape)

#Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("Training X:", X_train.shape)

print("Testing X:", X_test.shape)

print("Training y:", y_train.shape)

print("Testing y:", y_test.shape)

#Linear Regression pipeline
lin_reg_pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("model", LinearRegression())

])

lin_crossval_scores = cross_val_score(
    lin_reg_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

lin_reg_pipeline.fit(X_train, y_train)

linear_predictions = lin_reg_pipeline.predict(X_test)

print("Linear Regression CV R2:", lin_crossval_scores.mean())


#Train Ridge Regression using GridSearchCV
#alpha values
alpha = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

#Ridge pipeline
ridge_pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("model", Ridge())

])

#Perform GridSearch for Ridge
ridge_gridsearch = GridSearchCV(

    estimator=ridge_pipeline,

    param_grid={
        "model__alpha": alpha
    },

    cv=5,

    scoring="r2",

    n_jobs=-1

)

ridge_gridsearch.fit(X_train, y_train)



best_ridge = ridge_gridsearch.best_estimator_

ridge_predictions = best_ridge.predict(X_test)

print("Best Ridge alpha:", ridge_gridsearch.best_params_)

print("Best Ridge CV R2:", ridge_gridsearch.best_score_)


#Lasso Regression using GridSearchCV
#Lasso pipeline
lasso_pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("model", Lasso(max_iter=10000))

])
#Perform GridSearch for Lasso
lasso_gridsearch = GridSearchCV(

    estimator=lasso_pipeline,

    param_grid={
        "model__alpha": alpha
    },

    cv=5,

    scoring="r2",

    n_jobs=-1

)

lasso_gridsearch.fit(X_train, y_train)


best_lasso = lasso_gridsearch.best_estimator_

lasso_predictions = best_lasso.predict(X_test)

print("Best Lasso alpha:", lasso_gridsearch.best_params_)

print("Best Lasso CV R2:", lasso_gridsearch.best_score_)

#Classification metrics for Linear Regression, Ridge and Lasso
linear_r2 = r2_score(y_test, linear_predictions)

linear_mae = mean_absolute_error(y_test, linear_predictions)

linear_rmse = np.sqrt(mean_squared_error(y_test, linear_predictions))


ridge_r2 = r2_score(y_test, ridge_predictions)

ridge_mae = mean_absolute_error(y_test, ridge_predictions)

ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_predictions))


lasso_r2 = r2_score(y_test, lasso_predictions)

lasso_mae = mean_absolute_error(y_test, lasso_predictions)

lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_predictions))


model_results = pd.DataFrame([

    {
        "Model": "Linear Regression",
        "Best Alpha": "N/A",
        "CV R2": lin_crossval_scores.mean(),
        "Test R2": linear_r2,
        "MAE": linear_mae,
        "RMSE": linear_rmse
    },

    {
        "Model": "Ridge Regression",
        "Best Alpha": ridge_gridsearch.best_params_["model__alpha"],
        "CV R2": ridge_gridsearch.best_score_,
        "Test R2": ridge_r2,
        "MAE": ridge_mae,
        "RMSE": ridge_rmse
    },

    {
        "Model": "Lasso Regression",
        "Best Alpha": lasso_gridsearch.best_params_["model__alpha"],
        "CV R2": lasso_gridsearch.best_score_,
        "Test R2": lasso_r2,
        "MAE": lasso_mae,
        "RMSE": lasso_rmse
    }

])

print("\nRegression Model Comparison:")

print(model_results.round(4))



#Identify features removed by Lasso - features have exactly zero coefficients.
#Extract the Lasso coefficients

lasso_model = best_lasso.named_steps["model"]

lasso_coefficients = pd.DataFrame({

    "Feature": model_features,

    "Coefficient": lasso_model.coef_

})

print("Lasso Coefficients:")

print(lasso_coefficients)
#zero coefficients
zero_features = lasso_coefficients.loc[

    lasso_coefficients["Coefficient"] == 0,

    "Feature"

].tolist()

print("\nFeatures removed by Lasso:")

print(zero_features)


#Stability
linear_coefficients = []

ridge_coefficients = []

feature_index = model_features.index(
    "hours_watched_per_week"
)

print("Feature index:", feature_index)

for k in range(5):

    # Take a random 80% sample from training data

    X_sub = X_train.sample(
        frac=0.8,
        random_state=k
    )

    # Select corresponding target values

    y_sub = y_train.loc[X_sub.index]

    # Linear Regression pipeline

    linear_stability_pipeline = Pipeline([

        ("scaler", StandardScaler()),

        ("model", LinearRegression())

    ])

    # Ridge Regression pipeline

    ridge_stability_pipeline = Pipeline([

        ("scaler", StandardScaler()),

        ("model", Ridge(alpha=30))

    ])

    # Fit Linear Regression

    linear_stability_pipeline.fit(X_sub, y_sub)

    # Fit Ridge Regression

    ridge_stability_pipeline.fit(X_sub, y_sub)

    # Extract hours_watched_per_week coefficient

    linear_coef = linear_stability_pipeline.named_steps[
        "model"
    ].coef_[feature_index]

    ridge_coef = ridge_stability_pipeline.named_steps[
        "model"
    ].coef_[feature_index]

    # Store coefficients

    linear_coefficients.append(linear_coef)

    ridge_coefficients.append(ridge_coef)

    print(
        f"Experiment {k}: "
        f"Linear = {linear_coef:.4f}, "
        f"Ridge = {ridge_coef:.4f}"
    )


linear_std = np.std(
    linear_coefficients,
    ddof=0
)

ridge_std = np.std(
    ridge_coefficients,
    ddof=0
)

print("Coefficient Stability Results:")

print("Linear Regression STD:", round(linear_std, 4))

print("Ridge Regression STD:", round(ridge_std, 4))


stability_df = pd.DataFrame({

    "Experiment": range(5),

    "Linear Regression Coefficient": linear_coefficients,

    "Ridge Regression Coefficient": ridge_coefficients

})

print("Five sample Results:")

print(stability_df.round(4))

print("Standard Deviation Comparison:")

print(pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Ridge Regression"
    ],

    "Population STD": [
        linear_std,
        ridge_std
    ]

}).round(4))

#Compute Revenue at risk
test_scores_df = pd.read_csv("outputs/test_scores.csv")

segments_df = pd.read_csv("outputs/segments.csv")

print("Test scores shape:", test_scores_df.shape)

print("Test scores:")
print(test_scores_df.head())

print("Segment information:")
print(segments_df.head())

print("Unique test subscribers:",test_scores_df["subscriber_id"].nunique())

#Ridge training data without test-set leakage
test_ids = test_scores_df["subscriber_id"]

ridge_train_df = subscribers_df[

    (~subscribers_df["subscriber_id"].isin(test_ids)) &

    (subscribers_df["churned"] == 0)

][model_features + [target]].dropna().copy()

print("Ridge training data shape:", ridge_train_df.shape)


#Find best ridge alpha

# Reuse the best Ridge alpha selected in Part B
best_alpha = ridge_gridsearch.best_params_["model__alpha"]

print("Ridge alpha selected in Part B:", best_alpha)

# Create Ridge pipeline using the selected alpha
revenue_ridge_pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("model", Ridge(alpha=best_alpha))

])

# Fit using eligible training subscribers only
best_ridge_revenue = revenue_ridge_pipeline.fit(
    X_train,
    y_train
)

print("Revenue Ridge model trained successfully.")


#Prepare all 480 test subscribers

test_features_df = subscribers_df[
    ["subscriber_id"] + model_features
].copy()

retention_test_df = test_scores_df.merge(

    test_features_df,

    on="subscriber_id",

    how="left",

    validate="one_to_one"

)
#merge k means segment names
retention_test_df = retention_test_df.merge(

    segments_df[["subscriber_id", "segment_name"]],

    on="subscriber_id",

    how="left",

    validate="one_to_one"

)

print("Retention test shape:", retention_test_df.shape)

print(retention_test_df.head())

print("\nMissing values:")
print(retention_test_df.isnull().sum())


#Predict next-cycle recharge for all 480 subscribers
retention_test_df["predicted_next_recharge_inr"] = (

    best_ridge_revenue.predict(
        retention_test_df[model_features]
    )

)

print(
    retention_test_df[
        ["subscriber_id", "predicted_next_recharge_inr"]
    ].head()
)

#Calculate revenue at risk
retention_test_df["revenue_at_risk_inr"] = (

    retention_test_df["churn_probability"] *

    retention_test_df["predicted_next_recharge_inr"]

)

#print the results
print(
    retention_test_df[
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr"
        ]
    ].head()
)

#Select the 15 subscribers with the highest revenue at risk

retention_prior_df = retention_test_df.sort_values(

    by="revenue_at_risk_inr",

    ascending=False

).head(15).copy()

retention_prior_df = retention_prior_df[

    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

print("Top 15 Retention Priority Subscribers:")

print(retention_prior_df.round(2).to_string(index=False))


#Calculate the total revenue at risk and actual churn count

total_revenue_at_risk = retention_prior_df[
    "revenue_at_risk_inr"
].sum()

actual_churned_count = retention_prior_df[
    "churned"
].sum()

print("\nRevenue at Risk Summary:")

print(
    "Total Revenue at Risk: INR",
    round(total_revenue_at_risk, 2)
)

print(
    "Number of subscribers who actually churned:",
    int(actual_churned_count),
    "out of 15"
)

#Save retention_priority.csv
output_folder = Path("outputs")

output_folder.mkdir(
    parents=True,
    exist_ok=True
)

retention_prior_df.to_csv(

    output_folder / "retention_priority.csv",

    index=False

)

print("\nFile saved successfully!")

print("File shape:", retention_prior_df.shape)
