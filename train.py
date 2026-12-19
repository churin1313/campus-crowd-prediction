"""Train a few models, compare them, and save the best one."""
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from data import FEATURES, TARGET, load_data

df = load_data()
print(f"{len(df)} rows, {df['date'].min().date()} to {df['date'].max().date()}")

X = df[FEATURES]
y = df[TARGET]

# Train on the first 80% of the year, test on the last 20%.
# (We never shuffle: the model must predict the future, not the past.)
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=0),
    "Gradient Boosting": GradientBoostingRegressor(random_state=0),
}

best_name, best_model, best_mae, best_pred = None, None, float("inf"), None
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test).clip(min=0)
    mae = mean_absolute_error(y_test, pred)
    print(f"{name:20s} MAE = {mae:.2f} people   R2 = {r2_score(y_test, pred):.2f}")
    if mae < best_mae:
        best_name, best_model, best_mae, best_pred = name, model, mae, pred

print("Best model:", best_name)

# Crowd levels: Low / Medium / High = bottom, middle, top third of past counts.
low, high = y_train.quantile([1 / 3, 2 / 3])
joblib.dump({"model": best_model, "low": low, "high": high}, "outputs/model.joblib")

# Plot the last 7 days of the test set (6 readings/hour * 24 * 7 = 1008).
plt.figure(figsize=(11, 4))
plt.plot(y_test.values[-1008:], label="actual")
plt.plot(best_pred[-1008:], label="predicted")
plt.title(f"{best_name}: last week of test data")
plt.ylabel("people")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/prediction.png")
print("Saved outputs/model.joblib and outputs/prediction.png")
