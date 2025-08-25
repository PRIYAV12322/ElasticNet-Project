import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ---- Data ----
np.random.seed(42)
X = 2 * np.random.rand(120, 1)
y = 4 + 3 * X[:, 0] + np.random.randn(120)

# ---- Split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- Model ----
model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---- Metrics ----
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Coefficient: {model.coef_}")
print(f"Intercept: {model.intercept_}")
print(f"Mean Squared Error: {mse}")
print(f"R2 Score: {r2}")

# ---- Plot (save to file) ----
plt.figure(figsize=(6, 4))
plt.scatter(X_test, y_test, label="Actual")
order = np.argsort(X_test[:, 0])
plt.plot(X_test[order], y_pred[order], linewidth=2, label="ElasticNet")
plt.xlabel("X")
plt.ylabel("y")
plt.title("ElasticNet Regression")
plt.legend()
plt.tight_layout()
plt.savefig("elasticnet_plot.png", dpi=150, bbox_inches="tight")
