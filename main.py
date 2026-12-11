import os
import matplotlib.pyplot as plt  
import numpy as np  
import pandas as pd  
from sklearn.linear_model import LinearRegression  
from sklearn.metrics import mean_absolute_error, mean_squared_error  
from sklearn.model_selection import train_test_split  

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # so the script finds its files
os.makedirs("plots", exist_ok=True)
os.makedirs("results", exist_ok=True)


def evaluate(title, actual, predicted):
    """Print how far the predictions are from the real values."""
    mse = mean_squared_error(actual, predicted)
    print(f"\n{title}")
    print(f"  MSE : {mse:.2f}")
    print(f"  RMSE: {np.sqrt(mse):.2f}")
    print(f"  MAE : {mean_absolute_error(actual, predicted):.2f}")


# ---------- 1. Load the data ----------
data = pd.read_excel("cars_data.xlsx")
print("Rows and columns:", data.shape)
print(data.head())

# ---------- 2. Clean the data ----------
print("\nMissing values per column:")
print(data.isnull().sum())

# Car names are text that doesn't help the prediction, so remove them
data = data.drop(columns=["name"])
# "origin" is text (usa / europe / japan), so turn it into 0/1 columns
data = pd.get_dummies(data, columns=["origin"], drop_first=True, dtype=int)

numbers = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]

# Feature distributions
data[numbers + ["mpg"]].hist(figsize=(12, 8), bins=20)
plt.tight_layout()
plt.savefig("plots/1_distributions.png")
plt.close()

# Rows with a known mpg are used to learn. Rows with a blank mpg are predicted at the end.
known = data[data["mpg"].notnull()]
unknown = data[data["mpg"].isnull()]

# ---------- 3. Exploratory Data Analysis ----------
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, column in zip(axes.flat, numbers):
    ax.scatter(known[column], known["mpg"], s=10)
    ax.set_xlabel(column)
    ax.set_ylabel("mpg")
plt.tight_layout()
plt.savefig("plots/2_scatter_plots.png")
plt.close()

print("\nCorrelation of each feature with mpg:")
print(known[numbers + ["mpg"]].corr()["mpg"].drop("mpg").round(2))

# ---------- 4. Train the model ----------
X = known.drop(columns=["id", "mpg"])   # inputs (features)
y = known["mpg"]                        # output (target)

# 80% of the rows to train, 20% to test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fill missing horsepower with the median of the TRAINING data,
# so the model learns nothing from the test data
medians = X_train.median()
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# ---------- 5. Evaluate ----------
evaluate("Multiple linear regression (all features), test data:", y_test, predictions)
print(f"  R2  : {model.score(X_test, y_test):.2f}")

plt.scatter(y_test, predictions, label="test cars")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red", label="perfect prediction")
plt.xlabel("Actual mpg")
plt.ylabel("Predicted mpg")
plt.title("Actual vs predicted (all features)")
plt.legend()
plt.savefig("plots/3_actual_vs_predicted.png")
plt.close()

# Simple linear regression (y = mx + b) with one feature, so we can draw the line
simple = LinearRegression()
simple.fit(X_train[["weight"]], y_train)
m = simple.coef_[0]
b = simple.intercept_
print(f"\nSimple model: mpg = {m:.5f} * weight + {b:.2f}")
evaluate("Simple linear regression (weight only), test data:", y_test, simple.predict(X_test[["weight"]]))

plt.scatter(X_test["weight"], y_test, label="actual data")
line_x = np.array([X_test["weight"].min(), X_test["weight"].max()])
plt.plot(line_x, m * line_x + b, color="red", label="regression line")
plt.xlabel("Weight")
plt.ylabel("mpg")
plt.title("Regression line: weight vs mpg")
plt.legend()
plt.savefig("plots/4_regression_line.png")
plt.close()

# ---------- 6. Predict the blank mpg values ----------
X_unknown = unknown.drop(columns=["id", "mpg"]).fillna(medians)
guesses = model.predict(X_unknown).round(1)

# Save a copy of the Excel sheet with the blanks filled in
filled = pd.read_excel("cars_data.xlsx")
blank = filled["mpg"].isnull()
filled["mpg_was_predicted"] = np.where(blank, "yes", "no")
filled.loc[blank, "mpg"] = guesses
filled["horsepower"] = filled["horsepower"].fillna(medians["horsepower"])
filled.to_excel("results/filled_data.xlsx", index=False)

# ---------- 7. Check the guesses against the real values ----------
answers = pd.read_excel("answer_key.xlsx").rename(columns={"mpg": "actual_mpg"})
check = pd.DataFrame({"id": unknown["id"], "predicted_mpg": guesses}).merge(answers, on="id")
check["error"] = (check["predicted_mpg"] - check["actual_mpg"]).round(1)
check.to_excel("results/check_predictions.xlsx", index=False)

evaluate(f"The {len(check)} blank cells compared with the answer key:",
         check["actual_mpg"], check["predicted_mpg"])
print(check.head(10).to_string(index=False))
