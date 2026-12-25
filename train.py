import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("clean_zomato.csv")

text = ["online_order", "book_table", "location",
        "rest_type", "cuisines"]
X = df[text + ["votes", "cost"]]   # inputs
y = df["rate"]                     # answer

# 80% to learn, 20% to test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# turn words into numbers
convert = ColumnTransformer(
    [("text", OneHotEncoder(handle_unknown="ignore",
                            min_frequency=20), text)],
    remainder="passthrough")

model = Pipeline([
    ("convert", convert),
    ("forest", RandomForestRegressor(
        n_estimators=100, min_samples_leaf=2,
        random_state=42))])

model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Average error:", mean_absolute_error(y_test, pred))
print("R2 score:", r2_score(y_test, pred))

joblib.dump(model, "model.pkl", compress=3)