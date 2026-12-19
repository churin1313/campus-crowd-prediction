import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from data import FEATURES, TARGET, load_data

df = load_data()

X = df[FEATURES]
y = df[TARGET]

# train 80%, test 20%
split = int(len(df) * 0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# initialize Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=0,
    n_jobs=-1
)

# train model
model.fit(X_train, y_train)

# predict crowd numbers
pred = model.predict(X_test).clip(min=0)

# evaluate model
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("\nRandom Forest Results")
print(f"MAE = {mae:.2f} people")
print(f"R2 = {r2:.2f}")

# calculate crowd-level thresholds
low, high = y_train.quantile([1 / 3, 2 / 3])

# save into joblib
joblib.dump(
    {
        "model": model,
        "low": low,
        "high": high
    },
    "outputs/model.joblib"
)

# plot actual vs predicted crowd for last 7 days
plt.figure(figsize=(11, 4))

plt.plot(y_test.values[-1008:], label="actual")
plt.plot(pred[-1008:], label="predicted")

plt.title("Random Forest: Last Week of Test Data")
plt.ylabel("people")
plt.legend()
plt.tight_layout()

plt.savefig("outputs/prediction.png")

print("\nSaved outputs/model.joblib and outputs/prediction.png")
```
