# Deep Tabular Neural Network & Exact Shapley (SHAP) Explainability

An Explainable AI (**XAI**) tabular deep learning pipeline built with **Python**, **Scikit-Learn**, and **Matplotlib** that trains a regularized **Multi-Layer Perceptron (`64 → 32 → 16`, ReLU, L2 weight decay, Early Stopping)** on non-linear industrial sensor interactions and computes **exact cooperative game-theoretic Shapley values (SHAP)** across all feature coalitions.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Non-Linear Tabular Telemetry<br/>Thermal • Vibration • Harmonic • Load] --> B[StandardScaler + Deep MLP<br/>Dense 64→32→16 • L2 • Early Stopping]
    B --> C[Calibration & Discrimination<br/>ROC-AUC • Brier Score • Log-Loss]
    C --> D[Exact Shapley Coalition Engine<br/>2^M Marginal Feature Attributions]
    D --> E[XAI Diagnostic Report<br/>Loss Curve • Global & Local SHAP]
```

## Neural Convergence & Explainability Report
![Deep Tabular MLP & SHAP Report](deep_tabular_shap_report.png)

## Project Structure
* `src/tabular_mlp_shap.py` — Generates synthetic industrial equipment telemetry with multiplicative and sinusoidal fault interactions, trains an L2-regularized 3-hidden-layer MLP with early stopping, enumerates exact $2^M$ Shapley coalition expectations for global and instance-level attribution, and outputs `deep_tabular_shap_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Regularized Deep Tabular Architecture:** Combines z-score standardization inside a leakage-free `Pipeline` with Adam optimization, L2 regularization ($\alpha = 0.015$), and validation-monitored early stopping.
* **Exact Cooperative Shapley Attribution:** Computes exact marginal feature contributions across all $2^M$ subsets without approximation noise, satisfying local accuracy and consistency axioms.
* **Dual-Scale Interpretability:** Pairs global feature importance ($\text{Mean } |\phi_i|$) with single-instance local decomposition showing how individual sensor readings push risk above or below the baseline fault rate.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/deep-learning-tabular-mlp-shap.git](https://github.com/oscarmm532-hub/deep-learning-tabular-mlp-shap.git)
cd deep-learning-tabular-mlp-shap
pip install -r requirements.txt
python src/tabular_mlp_shap.py
```

<img width="531" height="151" alt="image" src="https://github.com/user-attachments/assets/a6fb87f1-2688-4edb-a4d4-9efd81d9695d" />
