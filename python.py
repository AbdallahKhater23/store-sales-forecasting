import pandas as pd
import xgboost as xgb
import numpy as np

oil = pd.read_csv("oil.csv", parse_dates=["date"])
holidays_events = pd.read_csv("holidays_events.csv", parse_dates=["date"])
test = pd.read_csv("test.csv", parse_dates=["date"])
train = pd.read_csv("train.csv", parse_dates=["date"])
transactions = pd.read_csv("transactions.csv", parse_dates=["date"])
clean_holidays = holidays_events.drop_duplicates(subset=["date"], keep="first")
stores = pd.read_csv("stores.csv")


df = train.merge(clean_holidays, how="left")
df = df.merge(oil, how="left")
df = df.merge(transactions, how="left")
df = df.merge(stores, on="store_nbr", how="left")

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["dof"] = df["date"].dt.dayofweek
df["weekend"] = df["dof"].isin([5, 6]).astype(int)

df["dcoilwtico"] = df["dcoilwtico"].ffill().bfill()
df["transactions"] = df["transactions"].fillna(0)

holidays_col = ["type_x", "locale", "locale_name", "description", "transferred"]
df[holidays_col] = df[holidays_col].fillna("none")
df["transferred"] = df["transferred"].replace("none", False).fillna(False).astype(int)

cat_col = [
    "family",
    "city",
    "state",
    "type_x",
    "locale",
    "locale_name",
    "description",
    "type_y",
]
for col in cat_col:
    df[col] = df[col].astype("category")


XX = [col for col in df.columns if col not in ["id", "date", "sales"]]
target = "sales"

X = df[XX]
y = df[target]

split_date = "2017-07-15"
train_idx = df["date"] < split_date
val_idx = df["date"] >= split_date

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]

# --- 4. TRAIN THE MODEL ---
model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    enable_categorical=True,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)


df_test = test.merge(clean_holidays, how="left")
df_test = df_test.merge(oil, how="left")
df_test = df_test.merge(transactions, how="left")
df_test = df_test.merge(stores, on="store_nbr", how="left")

df_test["year"] = df_test["date"].dt.year
df_test["month"] = df_test["date"].dt.month
df_test["day"] = df_test["date"].dt.day
df_test["dof"] = df_test["date"].dt.dayofweek
df_test["weekend"] = df_test["dof"].isin([5, 6]).astype(int)

df_test["dcoilwtico"] = df_test["dcoilwtico"].ffill().bfill()
df_test["transactions"] = df_test["transactions"].fillna(0)
df_test[holidays_col] = df_test[holidays_col].fillna("none")
df_test["transferred"] = (
    df_test["transferred"].replace("none", False).fillna(False).astype(int)
)

for col in cat_col:
    df_test[col] = df_test[col].astype("category")


X_test = df_test[XX]
test_preds = model.predict(X_test)
test_preds = np.clip(test_preds, 0, None)

submission = pd.DataFrame({"id": df_test["id"], "sales": test_preds})
submission.to_csv("submission.csv", index=False)
