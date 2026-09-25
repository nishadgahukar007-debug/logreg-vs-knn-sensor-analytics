# LogReg vs. KNN: Comparative ML for Real-Time Sensor Analytics

> **A comparative machine learning study benchmarking Logistic Regression and K-Nearest Neighbors for real-time industrial telemetry classification and machine failure prediction.**

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Algorithmic Comparison](#-algorithmic-comparison)
- [Key Engineering Highlights](#-key-engineering-highlights)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [License](#-license)

---

## 🎯 Project Overview
In industrial IoT and smart manufacturing environments, processing high-throughput sensor telemetry in real time is critical to avoiding unscheduled equipment downtime. 

This project provides a comparative performance benchmark between two foundational machine learning paradigms applied to real-time sensor analytics:
1. **Logistic Regression** (Parametric, Linear Decision Boundary)
2. **K-Nearest Neighbors / KNN** (Non-Parametric, Distance-Based Boundary)

The objective is to evaluate how each model balances detection sensitivity, precision-recall trade-offs, and computational scalability on imbalanced sensor failure data (`Machine failure = 1`).

---

## 📊 Dataset
This project utilizes the **AI4I 2020 Predictive Maintenance Dataset** available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset).

- **Total Telemetry Samples**: 10,000 engine operational snapshots
- **Class Imbalance**: ~3.39% failure instances (`1`), ~96.61% normal operation (`0`)
- **Telemetry Features**:
  - Operational parameters: `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
  - Categorical Variant: `Type` ($L, M, H$)
  - Failure Mode Flags (evaluated during ablation): `TWF`, `HDF`, `PWF`, `OSF`, `RNF`

---

## ⚔️ Algorithmic Comparison

The pipeline systematically evaluates **Logistic Regression** vs. **K-Nearest Neighbors** across identical cross-validation folds:

| Metric / Dimension | Logistic Regression | K-Nearest Neighbors (KNN) |
| :--- | :--- | :--- |
| **Model Type** | Parametric | Non-Parametric |
| **Pre-processing** | Requires Feature Scaling (`StandardScaler`) | High Sensitivity to Scaling (`StandardScaler`) |
| **Hyperparameter Search Space** | `C`, `penalty`, `solver` | `n_neighbors`, `weights`, `metric` |
| **Optimization Target** | **F1-Score** (via Stratified 5-Fold CV) | **F1-Score** (via Stratified 5-Fold CV) |
| **Real-Time Inference Suitability** | Low memory footprint, fast vector product | Memory-intensive, search latency scales with $N$ |

---

## 🛠️ Key Engineering Highlights
1. **Strict Leakage Prevention**: Split dataset into training/testing sets prior to applying scalar transformations or pipeline fitting.
2. **Scikit-Learn Pipelines**: Encapsulated `StandardScaler` and estimators into reusable pipelines to prevent train-test data contamination during cross-validation folds.
3. **Imbalanced Class Optimization**: Optimized hyperparameter search grids (`GridSearchCV`) explicitly for **F1-Score** to combat severe target imbalance (~3.4% failure rate).
4. **Sensor Feature Ablation**: Evaluated model behavior with and without post-failure indicator features (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) to evaluate true predictive capability.

---

## 📁 Project Structure

```bash
.
├── logreg_vs_knn_sensor_analytics.ipynb   # Main Jupyter Notebook with data processing & modeling
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation
└── data/                                   # Local storage for dataset
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- `pip` package manager

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/nishadgahukar007-debug/logreg-vs-knn-sensor-analytics.git
   cd logreg-vs-knn-sensor-analytics
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage

Launch the Jupyter environment to execute the benchmark pipeline:

```bash
jupyter notebook logreg_vs_knn_sensor_analytics.ipynb
```

### Notebook Workflow:
1. **Telemetry EDA**: Sensor distribution analysis and target imbalance assessment.
2. **Preprocessing & Pipelines**: Stratified train/test splitting and scaler encapsulation.
3. **Cross-Validation & Grid Search**: 5-Fold CV optimization of `LogisticRegression` and `KNeighborsClassifier`.
4. **Comparative Analysis**: Evaluating Confusion Matrices, ROC-AUC curves, and Precision-Recall tradeoffs.