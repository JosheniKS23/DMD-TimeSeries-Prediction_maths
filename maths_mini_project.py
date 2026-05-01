# ==============================
# 1. IMPORTS
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.layers import Input

from sklearn.metrics import (
        mean_squared_error,
        mean_absolute_error,
        r2_score,
        explained_variance_score,
        median_absolute_error
    )
# ==============================
# 2. LOAD DATA
# ==============================
file_path = r"C:\Users\joshe\Downloads\6.+Turbofan+Engine+Degradation+Simulation+Data+Set\6. Turbofan Engine Degradation Simulation Data Set\CMAPSSData\train_FD001.txt"

cols = ['unit', 'cycle'] + [f'op{i}' for i in range(1, 4)] + [f's{i}' for i in range(1, 22)]
df = pd.read_csv(file_path, sep=r'\s+', header=None)
df.columns = cols

# ==============================
# 3. REMOVE LOW VARIANCE
# ==============================
df_var = df.var()
low_var_cols = df_var[df_var < 1e-3].index
df = df.drop(columns=low_var_cols)

# ==============================
# 4. NORMALIZATION
# ==============================
features = df.columns.difference(['unit', 'cycle'])
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

# ==============================
# 5. PCA
# ==============================
pca = PCA(n_components=8)
X_pca_all = pca.fit_transform(df[features])

plt.figure()
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
plt.title("PCA Variance Explained")
plt.xlabel("Components")
plt.ylabel("Cumulative Variance")
plt.grid()
plt.show()

df_pca = pd.DataFrame(X_pca_all, columns=[f'PC{i}' for i in range(8)])
df_pca['unit'] = df['unit'].values
df_pca['cycle'] = df['cycle'].values


# ==============================
# 6. DMD FUNCTION
# ==============================
def compute_dmd_features(X):
    X1 = X[:-1].T
    X2 = X[1:].T

    U, S, Vt = np.linalg.svd(X1, full_matrices=False)
    A_tilde = U.T @ X2 @ Vt.T @ np.linalg.inv(np.diag(S))

    eigvals, _ = np.linalg.eig(A_tilde)

    feats = []
    for val in eigvals[:5]:
        feats.extend([np.real(val), np.imag(val), np.abs(val)])

    feats.append(np.mean(np.abs(eigvals)))
    feats.append(np.std(np.abs(eigvals)))

    return np.array(feats)


# ==============================
# 7. EDMD FUNCTION (SIMPLIFIED STABLE)
# ==============================
def nonlinear_transform(X):
    return np.hstack([X, X ** 2])  # stable version


def compute_edmd_features(X):
    X_nl = nonlinear_transform(X)
    return compute_dmd_features(X_nl)


# ==============================
# 8. WINDOWING
# ==============================
window_size = 30
X_dmd, X_edmd, y_labels = [], [], []

for unit in df_pca['unit'].unique():

    eng = df_pca[df_pca['unit'] == unit].sort_values('cycle')
    X_eng = eng[[f'PC{i}' for i in range(8)]].values
    cycles = eng['cycle'].values
    max_cycle = cycles.max()

    for i in range(len(X_eng) - window_size):
        window = X_eng[i:i + window_size]

        dmd_feat = compute_dmd_features(window)
        edmd_feat = compute_edmd_features(window)

        rul = max_cycle - cycles[i + window_size - 1]
        rul = min(rul, 130)

        X_dmd.append(dmd_feat)
        X_edmd.append(edmd_feat)
        y_labels.append(rul)

X_dmd = np.array(X_dmd)
X_edmd = np.array(X_edmd)
y_labels = np.array(y_labels)

# ==============================
# 9. SCALE OUTPUT
# ==============================
y_scaler = StandardScaler()
y_scaled = y_scaler.fit_transform(y_labels.reshape(-1, 1)).flatten()


# ==============================
# 10. SPLIT
# ==============================

X_train_dmd, X_test_dmd, y_train, y_test = train_test_split(
    X_dmd, y_scaled, test_size=0.2, random_state=42
)

X_train_edmd, X_test_edmd, _, _ = train_test_split(
    X_edmd, y_scaled, test_size=0.2, random_state=42
)

# 🔥 ADD HERE
print(" \n Dynamic Mode Decomposition (DMD)")
print("DMD feature matrix — Train :", X_train_dmd.shape)
print("DMD feature matrix — Test  :", X_test_dmd.shape)
print("Features: [real, imag, |λ|] × 5 eigenvalues + mean(|λ|) + std(|λ|) = 17")

# ==============================
# 11. MODEL
# ==============================
def build_model(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),   # 🔥 ADD THIS

        Dense(128, activation='relu'),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    return model


# ==============================
# 12. TRAIN FUNCTION
# ==============================
def train_model(X_train, X_test, y_train, y_test, optimizer, name):
    model = build_model(X_train.shape[1])
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

    early_stop = EarlyStopping(patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=60,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=0
    )

    # 🔥 Prediction
    y_pred_scaled = model.predict(X_test)
    y_pred_scaled = y_pred_scaled.reshape(-1)

    # 🔥 Convert back to original scale
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1,1)).flatten()
    y_test_actual = y_scaler.inverse_transform(y_test.reshape(-1,1)).flatten()

    # 🔥 Metrics
    from sklearn.metrics import (
        mean_squared_error,
        mean_absolute_error,
        r2_score,
        explained_variance_score,
        median_absolute_error
    )

    mse = mean_squared_error(y_test_actual, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_actual, y_pred)
    r2 = r2_score(y_test_actual, y_pred)
    evs = explained_variance_score(y_test_actual, y_pred)
    medae = median_absolute_error(y_test_actual, y_pred)

    print(f"\n{name} Results:")
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("MAE :", mae)
    print("R2  :", r2)
    print("Explained Variance:", evs)
    print("Median AE:", medae)

    return history, y_test_actual, y_pred

# ==============================
# 13. TRAIN MODELS
# ==============================

# Adam
history_adam, y_test_a, y_pred_a = train_model(
    X_train_dmd, X_test_dmd, y_train, y_test,
    optimizer='adam',
    name="DMD + Adam"
)

# SGD (PG)
history_sgd, y_test_s, y_pred_s = train_model(
    X_train_dmd, X_test_dmd, y_train, y_test,
    optimizer=SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
    name="DMD + SGD (PG)"
)

# EDMD + SGD (new optimizer instance!)
history_edmd, y_test_e, y_pred_e = train_model(
    X_train_edmd, X_test_edmd, y_train, y_test,
    optimizer=SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
    name="EDMD + SGD"
)

# ==============================
# 14. PLOTS
# ==============================

plt.figure()
plt.plot(history_adam.history['loss'], label='Adam')
plt.plot(history_sgd.history['loss'], label='SGD')
plt.plot(history_edmd.history['loss'], label='EDMD')
plt.legend()
plt.title("Training Loss Comparison")
plt.show()

plt.figure()
plt.scatter(y_test_a, y_pred_a, label='Adam', alpha=0.3)
plt.scatter(y_test_s, y_pred_s, label='SGD', alpha=0.3)
plt.scatter(y_test_e, y_pred_e, label='EDMD', alpha=0.3)
plt.plot([0, 150], [0, 150], 'r--')
plt.legend()
plt.title("Prediction Comparison")
plt.show()

plt.figure()
plt.plot(y_test_a[:100], label='Actual')
plt.plot(y_pred_a[:100], label='Adam')
plt.plot(y_pred_s[:100], label='SGD')
plt.plot(y_pred_e[:100], label='EDMD')
plt.legend()
plt.title("Sample Predictions")
plt.show()

import matplotlib.pyplot as plt
import numpy as np

# Model names
models = ['DMD + Adam', 'DMD + SGD', 'EDMD + SGD']

# Your values (from your output)
rmse = [29.8074, 38.4420, 33.4802]
mae = [24.3070, 33.3013, 27.6823]
r2 = [0.5223, 0.2056, 0.3974]
evs = [0.5241, 0.2057, 0.3974]

# =========================
# 1. RMSE BAR CHART
# =========================
plt.figure()
plt.bar(models, rmse)
plt.title("RMSE Comparison")
plt.ylabel("RMSE")
plt.xticks(rotation=20)
plt.show()

# =========================
# 2. MAE BAR CHART
# =========================
plt.figure()
plt.bar(models, mae)
plt.title("MAE Comparison")
plt.ylabel("MAE")
plt.xticks(rotation=20)
plt.show()

# =========================
# 3. R2 SCORE
# =========================
plt.figure()
plt.bar(models, r2)
plt.title("R² Score Comparison")
plt.ylabel("R²")
plt.xticks(rotation=20)
plt.show()

# =========================
# 4. EXPLAINED VARIANCE
# =========================
plt.figure()
plt.bar(models, evs)
plt.title("Explained Variance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=20)
plt.show()


x = np.arange(len(models))
width = 0.2

plt.figure()
plt.bar(x - width, rmse, width, label='RMSE')
plt.bar(x, mae, width, label='MAE')
plt.bar(x + width, r2, width, label='R²')

plt.xticks(x, models, rotation=20)
plt.legend()
plt.title("Model Comparison")
plt.show()