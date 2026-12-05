import os
import numpy as np
import pandas as pd

df1 = pd.read_csv(r"D:\AIML PROJECT\Subscriber-Retention-and-Support-Copilot\data\raw\subscribers.csv")
print(df1)
print(df1.head())
print(df1.shape)
print(df1.dtypes)
print("--------")
print(df1.duplicated())
print("--------")
print(df1.drop_duplicates())
subscribers_df = df1.drop_duplicates()
print("-------------------")
print(subscribers_df)
sub_df = pd.DataFrame(subscribers_df)
print(sub_df)
print(sub_df.shape)
print(sub_df.isnull())
print(sub_df.isnull().sum())
print(sub_df.isna().sum())
print(sub_df.isna().sum().sum())
print(sub_df.isnull().mean()*100) #percentage of missing values per column 

print(sub_df["city"])
print(sub_df["auto_renew"])


#Standardize city and map auto-renew
sub_df["city"] = sub_df["city"].str.strip().str.title().replace({
    "Bangalore": "Bengaluru", "Bombay" : "Mumbai", "Madras" : "Chennai", "Calcutta" : "Kolkata", "New Delhi": "Delhi", "Hyd" : "Hyderabad"})
sub_df["auto_renew"] = sub_df["auto_renew"].str.strip().replace({"yes": "Yes", "Y": "Yes", "no": "No", "N": "No"})
print(sub_df["city"])
print("City counts")
print(sub_df["city"].value_counts())
print("...................................")
print(sub_df["auto_renew"])
print("Auto renew counts")
print(sub_df["auto_renew"].value_counts())

subscribers_df["city"] = sub_df["city"]
subscribers_df["auto_renew"] = sub_df["auto_renew"]

sub_df.loc[(sub_df["age"]<10)|(sub_df["age"]>100), "age"] = np.nan
print(sub_df["age"])
subscribers_df["age"] = sub_df["age"]

print(subscribers_df)

print("Age counts")
print(sub_df["age"].value_counts())
print("______________________________")
print(sub_df["age"].isna().sum())

print(sub_df["payment_mode"].isna().sum())
print("*************************************")
print(subscribers_df["churned"].sum())

print(subscribers_df.nunique())
print(subscribers_df)





df2 = pd.read_csv(r"D:\AIML PROJECT\Subscriber-Retention-and-Support-Copilot\data\raw\recharges.csv")
print(df2)
print(df2.head())
print(df2.shape)
print(df2.dtypes)
print("--------")
print(df2.duplicated())
print("--------")
#print(df2.drop_duplicates())
print(df2.isnull())
print(df2.isnull().sum())
print(df2.isna().sum())     #missing count values per column 
print(df2.isna().sum().sum())
print(df2.isnull().mean()*100) #percentage of missing values per column 

recharges_df = df2.drop_duplicates()
recharges_df = recharges_df[recharges_df["subscriber_id"].isin(subscribers_df["subscriber_id"])]
#unknown_recharges = recharges_df[~recharges_df["subscriber_id"].isin(subscribers_df["subscriber_id"])]
#print(unknown_recharges)
print("**************")
print(recharges_df)
print("--------")
print(df2.columns.tolist())
recharges_df["status"] = recharges_df["status"].str.strip().str.lower()
print("***************//////////////////////////")

#convert amount_inr to numeric
recharges_df["amount_inr"] = pd.to_numeric(recharges_df["amount_inr"], errors ="coerce")

#convert invalid amounts before rebuilding
amounts_rebuilt = recharges_df["amount_inr"].isna().sum()

#merge monthly recharge amount from subscribers
recharges_df = recharges_df.merge(subscribers_df[["subscriber_id", "monthly_recharge_inr"]], 
                                  on= "subscriber_id", how="left")

#rebuild missing amounts
recharges_df["amount_inr"] = recharges_df["amount_inr"].fillna(recharges_df["monthly_recharge_inr"])

#remove temporary column
recharges_df.drop(columns=["monthly_recharge_inr"], inplace = True)
print(len(recharges_df))
print("Total amounts rebuilt:", amounts_rebuilt)
print("Status counts")
print(recharges_df["status"].value_counts())

success_status = recharges_df.loc[recharges_df["status"] == "success", "amount_inr"].sum()
print("Total successful recharge amount INR:", success_status)

print(recharges_df[["subscriber_id", "amount_inr"]])
print("***************************************************************")
print(recharges_df["amount_inr"].isna().sum())

recharges_df["recharge_date"] = pd.to_datetime(recharges_df["recharge_date"], errors ="coerce")
      
print(recharges_df)
print(recharges_df.nunique())

# Create clean folder
os.makedirs("data/clean", exist_ok=True)

# Save clean tables
subscribers_df.to_csv("data/clean/subscribers.csv", index=False)
recharges_df.to_csv("data/clean/recharges.csv", index=False)
plans_df = pd.read_csv(r"D:\AIML PROJECT\Subscriber-Retention-and-Support-Copilot\data\raw\plans.csv")
plans_df.to_csv("data/clean/plans.csv", index=False)

# Validation and reference values
status_counts = recharges_df["status"].value_counts()
successful_amount = recharges_df.loc[
    recharges_df["status"] == "success", "amount_inr"
].sum()

# README documentation
readme = f"""
# Data Cleaning Documentation

## Subscribers
- Removed duplicate rows.
- Standardized city names and whitespace.
- Standardized auto_renew values to Yes/No.
- Replaced ages outside 10-100 with missing values.
- Removed recharge records belonging to unknown subscribers.

## Recharges
- Removed duplicate rows.
- Standardized status values to lowercase.
- Converted amount_inr to numeric.
- Rebuilt invalid recharge amounts using subscriber monthly_recharge_inr.
- Total amounts rebuilt: 364
- Parsed recharge_date into datetime format.

## Status Counts
- Success: {status_counts.get('success', 0)}
- Failed: {status_counts.get('failed', 0)}
- Pending: {status_counts.get('pending', 0)}

## Financial Validation
- Total successful recharge amount: INR {successful_amount:,.0f}

## Plans
- Copied unchanged.

## Output Files
- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv
"""

with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme)

print("Clean CSV files and README saved successfully.")






import sqlite3

# Connect to SQLite database
conn = sqlite3.connect("data/tataplay.db")

subscribers_df.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges_df.to_sql("recharges", conn, if_exists="replace", index=False)
plans_df.to_sql("plans", conn, if_exists="replace", index=False)


# Read SQL queries from file
with open("SQL/queries.sql", "r", encoding="utf-8") as file:
    sql_text = file.read()

# Split SQL statements using semicolon
queries = [q.strip() for q in sql_text.split(";") if q.strip()]

# Q1
q1_df = pd.read_sql_query(queries[0], conn)

print("\nQ1 - Revenue by plan")
print(q1_df)

# Q2
q2_df = pd.read_sql_query(queries[1], conn)

print("\nQ2 - Subscribers who never successfully recharged")
print(q2_df)

print("Total subscribers:", len(q2_df))
print("Tenure = 0:", (q2_df["tenure_months"] == 0).sum())


# Keep successful recharges
success_df = recharges_df[
    recharges_df["status"].str.strip().str.lower() == "success"
].copy()

# Join subscribers and plans
merged_df = success_df.merge(
    subscribers_df[["subscriber_id", "plan_id"]],
    on="subscriber_id",
    how="inner"
)

merged_df = merged_df.merge(
    plans_df[["plan_id", "plan_name"]],
    on="plan_id",
    how="inner"
)

# Group by plan
grouped_df = merged_df.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    avg_recharge_amount=("amount_inr", "mean"),
    unique_subscribers=("subscriber_id", "nunique")
).reset_index()

# Verify Premium plan
print(grouped_df[grouped_df["plan_name"] == "Premium"])

q3_df = pd.read_sql_query(queries[2], conn)

print("\nQ3 - Ranking within a city")
print(q3_df)

# Count subscribers with rank = 1 per city
rank1_counts = (
    q3_df[q3_df["rnk"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
)

print("\nSubscribers with rank = 1 per city")
print(rank1_counts)

# Kolkata's first four rows
print("\nKolkata - First four rows")
print(
    q3_df[q3_df["city"] == "Kolkata"]
    .head(4)
)

q4_df = pd.read_sql_query(queries[3], conn)

print("\nQ4 - Running total for TP00010")
print(q4_df)


conn.close()