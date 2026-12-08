from itertools import combinations
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def generate_nonlinear_tabular_data(n_samples: int = 8000, seed: int = 42) -> pd.DataFrame:
  """Simula un dataset tabular con interacciones no lineales complejas (riesgo energético / industrial)."""
  rng = np.random.default_rng(seed)

  thermal_gradient = rng.normal(65.0, 14.0, size=n_samples).clip(20, 115)
  vibration_rms = rng.gamma(shape=3.2, scale=1.1, size=n_samples).clip(0.2, 16.0)
  harmonic_distortion = rng.beta(2.0, 5.0, size=n_samples) * 18.0
  load_factor = rng.uniform(0.35, 1.05, size=n_samples)
  lubrication_index = rng.normal(72.0, 15.0, size=n_samples).clip(15, 100)
  ambient_humidity = rng.uniform(25.0, 95.0, size=n_samples)

  # Interacciones no lineales (cuadráticas, sinusoidales y multiplicativas)
  logit = (
      -3.8
      + 0.045 * np.maximum(thermal_gradient - 62.0, 0) ** 1.35
      + 0.38 * vibration_rms * load_factor
      + 0.22 * harmonic_distortion
      - 0.042 * lubrication_index
      + 0.35 * np.sin((ambient_humidity / 100.0) * np.pi)
      + rng.normal(0, 0.25, size=n_samples)
  )
  prob_fault = 1.0 / (1.0 + np.exp(-logit))
  fault = rng.binomial(1, prob_fault)

  return pd.DataFrame({
      "thermal_gradient": np.round(thermal_gradient, 2),
      "vibration_rms": np.round(vibration_rms, 3),
      "harmonic_distortion": np.round(harmonic_distortion, 2),
      "load_factor": np.round(load_factor, 3),
      "lubrication_index": np.round(lubrication_index, 1),
      "ambient_humidity": np.round(ambient_humidity, 1),
      "fault": fault,
  })


def compute_exact_shapley_values(
    model_predict_fn,
    X_explain: np.ndarray,
    X_background: np.ndarray,
) -> np.ndarray:
  """Calcula valores exactos de Shapley (SHAP) enumerando las 2^M coaliciones de características."""
  n_samples, n_features = X_explain.shape
  n_bg = len(X_background)
  shap_values = np.zeros((n_samples, n_features), dtype=float)

  # Precalcular pesos combinatorios de Shapley |S|!(M - |S| - 1)! / M!
  fact_m = math.factorial(n_features)
  weights = {
      s_len: (math.factorial(s_len) * math.factorial(n_features - s_len - 1)) / fact_m
      for s_len in range(n_features)
  }

  # Evaluar expectativa marginal E[f(x_S, X_bg_{-S})] para cada subconjunto S
  coalition_preds = {}
  all_indices = list(range(n_features))

  for s_len in range(n_features + 1):
    for subset in combinations(all_indices, s_len):
      subset_set = set(subset)
      # Construir tensor (n_samples * n_bg, n_features) reemplazando features fuera de S por background
      tiled_bg = np.tile(X_background, (n_samples, 1))
      if subset:
        repeated_x = np.repeat(X_explain[:, list(subset)], n_bg, axis=0)
        tiled_bg[:, list(subset)] = repeated_x

      preds = model_predict_fn(tiled_bg).reshape(n_samples, n_bg).mean(axis=1)
      coalition_preds[subset_set.__class__(subset)] = preds

  # Combinar contribuciones marginales exactas para cada feature i
  for i in range(n_features):
    others = [idx for idx in all_indices if idx != i]
    for s_len in range(n_features):
      w = weights[s_len]
      for subset in combinations(others, s_len):
        s_without = frozenset(subset)
        s_with = frozenset(subset + (i,))
        shap_values[:, i] += w * (coalition_preds[s_with] - coalition_preds[s_without])

  return shap_values


def run_mlp_shap_pipeline():
  df = generate_nonlinear_tabular_data()
  features = [
      "thermal_gradient",
      "vibration_rms",
      "harmonic_distortion",
      "load_factor",
      "lubrication_index",
      "ambient_humidity",
  ]

  X = df[features].values
  y = df["fault"].values

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.25, stratify=y, random_state=42
  )

  # Arquitectura Deep Tabular MLP (64 -> 32 -> 16) con activación ReLU, L2 regularization y Early Stopping
  mlp_pipeline = Pipeline([
      ("scaler", StandardScaler()),
      (
          "mlp",
          MLPClassifier(
              hidden_layer_sizes=(64, 32, 16),
              activation="relu",
              solver="adam",
              alpha=0.015,
              batch_size=128,
              learning_rate_init=0.002,
              max_iter=150,
              early_stopping=True,
              validation_fraction=0.15,
              n_iter_no_change=12,
              random_state=42,
          ),
      ),
  ])

  mlp_pipeline.fit(X_train, y_train)
  test_probs = mlp_pipeline.predict_proba(X_test)[:, 1]

  auc = roc_auc_score(y_test, test_probs)
  brier = brier_score_loss(y_test, test_probs)
  logloss = log_loss(y_test, test_probs)
  loss_curve = mlp_pipeline.named_steps["mlp"].loss_curve_

  # Calcular valores exactos de Shapley sobre una muestra representativa de test
  rng = np.random.default_rng(42)
  bg_idx = rng.choice(len(X_train), size=80, replace=False)
  explain_idx = rng.choice(len(X_test), size=160, replace=False)

  X_bg = X_train[bg_idx]
  X_exp = X_test[explain_idx]
  predict_fn = lambda arr: mlp_pipeline.predict_proba(arr)[:, 1]

  shap_vals = compute_exact_shapley_values(predict_fn, X_exp, X_bg)
  mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)

  importance_df = pd.DataFrame({
      "feature": features,
      "mean_abs_shap": mean_abs_shap,
  }).sort_values(by="mean_abs_shap", ascending=True)

  # Seleccionar la instancia de mayor riesgo predicho para explicación local (Waterfall)
  top_risk_pos = int(np.argmax(predict_fn(X_exp)))
  base_value = float(np.mean(predict_fn(X_bg)))
  local_shap = shap_vals[top_risk_pos]
  local_pred = float(predict_fn(X_exp[top_risk_pos : top_risk_pos + 1])[0])

  print("=== Deep Tabular MLP & Exact Shapley (SHAP) Report ===")
  print(f"Architecture: Input(6) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Sigmoid")
  print(f"Epochs Trained (Early Stopping): {len(loss_curve)}")
  print(f"Test ROC-AUC: {auc:.4f} | Brier Score: {brier:.4f} | Log-Loss: {logloss:.4f}")
  print("\nGlobal Feature Importance (Mean |SHAP|):\n")
  print(importance_df.iloc[::-1].to_string(index=False))

  # Generar panel triple: Curva de Entrenamiento + Global SHAP + Local Instance Attribution
  fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

  # Panel 1: Curva de convergencia de pérdida (Training Loss)
  axes[0].plot(range(1, len(loss_curve) + 1), loss_curve, color="#2563eb", linewidth=2.2)
  axes[0].set_xlabel("Training Epoch")
  axes[0].set_ylabel("Binary Cross-Entropy Loss")
  axes[0].set_title(f"1. MLP Convergence (AUC = {auc:.3f})", fontsize=10.5, fontweight="bold")
  axes[0].grid(True, linestyle="--", alpha=0.35)

  # Panel 2: Importancia Global Mean |SHAP|
  axes[1].barh(importance_df["feature"], importance_df["mean_abs_shap"], color="#1d4ed8")
  axes[1].set_xlabel("Mean |SHAP Value| (Impact on Fault Probability)")
  axes[1].set_title("2. Global Shapley Feature Importance", fontsize=10.5, fontweight="bold")
  axes[1].grid(axis="x", linestyle="--", alpha=0.35)

  # Panel 3: Explicación Local para el caso de mayor riesgo predicho
  order = np.argsort(np.abs(local_shap))
  sorted_feats = [f"{features[idx]} ({X_exp[top_risk_pos, idx]:.1f})" for idx in order]
  sorted_contribs = local_shap[order]
  colors = ["#dc2626" if val > 0 else "#16a34a" for val in sorted_contribs]

  axes[2].barh(sorted_feats, sorted_contribs, color=colors)
  axes[2].axvline(0, color="#0f172a", linewidth=1)
  axes[2].set_xlabel("SHAP Contribution vs. Base Rate")
  axes[2].set_title(
      f"3. Local Attribution (Base {base_value*100:.1f}% → Pred {local_pred*100:.1f}%)",
      fontsize=10.2,
      fontweight="bold",
  )
  axes[2].grid(axis="x", linestyle="--", alpha=0.35)

  plt.tight_layout()
  plt.savefig("deep_tabular_shap_report.png")
  print("\nExplainability report saved as: deep_tabular_shap_report.png")


if __name__ == "__main__":
  run_mlp_shap_pipeline()
