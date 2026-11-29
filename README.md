# Attack Detection in IoMT Network Traffic

Multi-class intrusion detection on the **CICIoMT2024** WiFi/MQTT dataset. Four classification algorithms (Logistic Regression, Decision Tree, Random Forest and XGBoost) are compared at two levels of granularity, using the dataset's **official train/test split**:

- **19 classes:** benign traffic and 18 attack types
- **6 classes:** Benign, Spoofing, Recon, MQTT, DoS, DDoS

The whole pipeline lives in a single, fully executed notebook: [`iomt_attack_classification.ipynb`](iomt_attack_classification.ipynb). It covers data loading, cleaning, outlier analysis, automated precondition checks, exploratory data analysis, hyperparameter tuning, training, evaluation and a discussion of the results. Every markdown cell is written in Turkish and English.

---

## Key findings

| Experiment | Best model (test macro-F1) | Best accuracy |
|---|---|---|
| 19 classes | Logistic Regression — **0.462** | 0.606 (XGBoost) |
| 6 classes | Random Forest — **0.473** | 0.795 (Random Forest, balanced) |

- **Large gap between cross-validation and the official test set.** Tree-based models reach a macro-F1 of 0.79–0.81 in 3-fold cross-validation on the training data, but only 0.36–0.44 on the test set. Per-class Kolmogorov–Smirnov tests show that, for 25% of (class, feature) pairs, the same attack has a clearly different distribution in train and test (KS > 0.2). The train and test files come from separate capture sessions, and models trained on one session do not transfer cleanly to the other.
- **Flood attacks are detected reliably; benign traffic is not.** TCP/IP DoS and DDoS classes reach F1 scores up to 0.93. However, 87% of the benign test traffic is classified as ARP spoofing, which in practice would mean a high false-alarm rate.
- **The simplest model generalises best at 19 classes.** Logistic Regression beats all tree ensembles on the test set. Tree models appear to rely on session-specific thresholds (for example on `IAT`, the inter-arrival time), and these thresholds do not hold in the test session.
- **Class weighting does not help.** `class_weight="balanced"` (or the equivalent sample weights for XGBoost) lowers macro-F1 by 0.03–0.04 for all four models at 19 classes. It makes the models predict rare classes more often, and their precision collapses on the test set.
- **DoS ↔ DDoS confusion exists but is not the main error source:** 18% of DDoS windows are predicted as DoS and 15% of DoS windows as DDoS (6 classes). The larger errors are Benign → Spoofing, Recon-OS_Scan → Recon-Port_Scan, and the MQTT connect-flood classes.

![Macro-F1 comparison](outputs/figures/06_macro_f1_comparison.png)

---

## Dataset

| | |
|---|---|
| Name | CICIoMT2024 — Attack Vectors in Healthcare Devices |
| Publisher | Canadian Institute for Cybersecurity (CIC), University of New Brunswick |
| Official page | https://www.unb.ca/cic/datasets/iomt-dataset-2024.html |
| Mirror used | https://www.kaggle.com/datasets/outstandard09/ciciomt2024 |
| Testbed | 40 IoMT devices (25 real, 15 simulated); Wi-Fi, MQTT and Bluetooth |
| Part used | `WiFI_and_MQTT` (51 train CSV files, 21 test CSV files) |
| Features | 39 numeric features computed over fixed-size packet windows (flag ratios and counts, protocol indicators, packet-length statistics, `Rate`, `IAT`, ...) |

The CSV files have **no label column**: the class is taken from the file name, and the trailing part number is removed (`TCP_IP-DDoS-ICMP3_train.pcap.csv` → `TCP_IP-DDoS-ICMP`). The Bluetooth part is excluded because it is only distributed as raw `.pcap` files, without extracted features.

### Classes

| Category (6) | Classes (19) |
|---|---|
| Benign | Benign |
| Spoofing | ARP_Spoofing |
| Recon | Recon-OS_Scan, Recon-Ping_Sweep, Recon-Port_Scan, Recon-VulScan |
| MQTT | MQTT-DDoS-Connect_Flood, MQTT-DDoS-Publish_Flood, MQTT-DoS-Connect_Flood, MQTT-DoS-Publish_Flood, MQTT-Malformed_Data |
| DoS | TCP_IP-DoS-ICMP, TCP_IP-DoS-SYN, TCP_IP-DoS-TCP, TCP_IP-DoS-UDP |
| DDoS | TCP_IP-DDoS-ICMP, TCP_IP-DDoS-SYN, TCP_IP-DDoS-TCP, TCP_IP-DDoS-UDP |

### Size after cleaning

| Split | Raw rows | Rows with `inf` | Rows with `NaN` | Duplicate rows | Rows used |
|---|---|---|---|---|---|
| Train | 6,987,390 | 30,387 | 55 | 3,947,626 (removed) | 310,006 (≤ 20,000 per class) |
| Test | 2,175,604 | 55,068 | 26 | 906,987 (kept) | 2,120,536 (full split) |

Class sizes differ by about three orders of magnitude: `Recon-Ping_Sweep` has 740 valid training rows, while `TCP_IP-DDoS-UDP` has more than 1.6 million.

![Class distribution](outputs/figures/02_class_distribution.png)

---

## Methodology

### Preprocessing
1. Files are read class by class to keep memory usage low.
2. `inf` values (division by zero in ratio features such as `Rate`) are converted to `NaN`, and rows with missing values are dropped.
3. **Train:** duplicate rows are removed, then at most 20,000 rows per class are sampled (`random_state=42`).
4. **Test:** the full official test split is used. Duplicates are counted but kept, so that the evaluation reflects the real traffic distribution.
5. Zero-variance columns are detected on the training sample only (none were found).
6. Outliers are measured with the IQR rule but **not removed**: extreme values are characteristic of flood attacks and carry signal.

### Precondition checks
Before any model is trained, the notebook runs automated checks and records each result as *Passed*, *Warning* or *Failed*. A failed critical check stops the notebook with an `assert`.

| # | Check | Result |
|---|---|---|
| 1 | Train and test contain the same classes | Passed (19 / 19) |
| 2 | Smallest class is large enough for stratified 3-fold CV | Passed (739 rows) |
| 3 | No `inf` / `NaN` values left | Passed |
| 4 | All features are numeric | Passed |
| 5 | Zero-variance columns | Passed (none) |
| 6 | Feature pairs with \|r\| > 0.95 | Warning (6 pairs, e.g. `AVG`–`Tot size`, `IPv`–`LLC`) |
| 7 | Feature scale ratio (max / min standard deviation) | Warning (≈1.3 × 10⁸) → scaling for Logistic Regression |
| 8 | Class imbalance ratio (train / test) | Warning (27 / 2,025) → macro-F1 as main metric |
| 9 | Test rows that appear exactly in the training sample | Warning (5.55%) |
| 10 | (Class, feature) pairs with train–test KS > 0.2 | Warning (25%) |
| 11 | Logistic Regression converges before `max_iter` | Passed (all 4 fits) |

### Models

| Algorithm | Family | Setup |
|---|---|---|
| Logistic Regression | Linear | `StandardScaler` + `LogisticRegression(max_iter=1000)` inside one `Pipeline`, so the scaler is fitted on training data only |
| Decision Tree | Single tree | Tuned: `max_depth=20`, `min_samples_leaf=5` |
| Random Forest | Bagging | Tuned: `n_estimators=200`, `max_depth=20` |
| XGBoost | Boosting | `n_estimators=200`, `tree_method="hist"`; tuned: `max_depth=10`, `learning_rate=0.1` |

- Hyperparameters are tuned with `GridSearchCV` (3-fold stratified CV, `scoring="f1_macro"`) on the 19-class training sample. The selected values are reused for the 6-class experiment.
- Every model is trained in two variants: **standard** (no weighting) and **balanced** (inverse-frequency class weights).
- This gives 4 models × 2 variants × 2 experiments = 16 trained models, each evaluated on the full official test set.

### Metrics
Accuracy, macro precision, macro recall, **macro-F1 (primary metric)** and weighted F1, together with training and prediction time. The notebook also produces row-normalised confusion matrices, per-class F1 scores, the most confused class pairs, and feature importances.

---

## Results

### Test set (standard variant)

| Experiment | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Train time (s) |
|---|---|---|---|---|---|---|---|
| 19 classes | Logistic Regression | 0.606 | 0.526 | 0.535 | **0.462** | 0.616 | 183 |
| 19 classes | Decision Tree | 0.536 | 0.357 | 0.499 | 0.360 | 0.538 | 6.5 |
| 19 classes | Random Forest | 0.600 | 0.529 | 0.559 | 0.437 | 0.607 | 15 |
| 19 classes | XGBoost | 0.606 | 0.504 | 0.558 | 0.428 | 0.622 | 50 |
| 6 classes | Logistic Regression | 0.775 | 0.462 | 0.665 | 0.459 | 0.804 | 42 |
| 6 classes | Decision Tree | 0.737 | 0.437 | 0.630 | 0.441 | 0.764 | 6.3 |
| 6 classes | Random Forest | 0.794 | 0.464 | 0.676 | **0.473** | 0.817 | 13 |
| 6 classes | XGBoost | 0.781 | 0.459 | 0.670 | 0.460 | 0.808 | 16 |

Training times were measured on a 16-thread CPU with 15 GB RAM. They will differ on other hardware.

### Effect of class weighting (macro-F1)

| Model | 19 cl. standard | 19 cl. balanced | 6 cl. standard | 6 cl. balanced |
|---|---|---|---|---|
| Logistic Regression | 0.462 | 0.429 | 0.459 | 0.417 |
| Decision Tree | 0.360 | 0.333 | 0.441 | 0.347 |
| Random Forest | 0.437 | 0.392 | 0.473 | 0.473 |
| XGBoost | 0.428 | 0.391 | 0.460 | 0.461 |

### Cross-validation vs. test (19 classes, macro-F1)

| Model | 3-fold CV (train) | Official test |
|---|---|---|
| Decision Tree | 0.788 | 0.360 |
| Random Forest | 0.805 | 0.437 |
| XGBoost | 0.808 | 0.428 |

### Per-class behaviour
- **Well detected:** TCP_IP-DDoS-TCP (F1 0.93), TCP_IP-DDoS-UDP (0.89), TCP_IP-DDoS-ICMP (0.84), TCP_IP-DoS-TCP (0.86), and Recon-Port_Scan with Logistic Regression (0.78).
- **Small but distinctive:** Recon-Ping_Sweep, with only 739 training rows, reaches F1 0.63 (Random Forest).
- **Poorly detected:** Benign, MQTT-Malformed_Data, MQTT-DoS-Connect_Flood and Recon-OS_Scan (F1 < 0.04). These are among the classes with the strongest train–test distribution shift.

![Per-class F1](outputs/figures/10_per_class_f1_19class.png)

### Train–test distribution shift

![Per-class KS statistics](outputs/figures/05_train_test_ks_heatmap.png)

### Feature importance and decision rules
- **Random Forest:** the top features are `IAT`, `Rate`, `Header_Length`, `ack_count` and `syn_count`.
- **XGBoost:** gain concentrates on `fin_count`, `syn_count`, `Protocol Type` and `ICMP`.
- **Decision Tree (6 classes):** the root split is `Header_Length ≤ 24`. Short-header windows are mostly DoS/DDoS and Recon traffic, long-header windows mostly MQTT and Benign. Among long-header windows with `IAT ≤ 0.002`, 91% are MQTT.

![Feature importances](outputs/figures/11_feature_importances.png)

---

## Repository structure

```
.
├── iomt_attack_classification.ipynb   # full pipeline, executed, with outputs
├── requirements.txt                   # pinned dependencies
├── README.md
├── LICENSE                            # MIT
├── .gitignore                         # excludes Dataset/ and local environment files
├── outputs/
│   ├── figures/                       # 18 figures (PNG, 300 dpi)
│   └── tables/                        # 18 result tables (CSV)
└── Dataset/                           # not tracked, see "Reproducing the results"
```

| Figures | Content |
|---|---|
| `01`–`05` | Outlier ratios, class distribution, correlation heatmap, key feature distributions, train–test KS heatmap |
| `06`–`07` | Macro-F1 and accuracy comparison |
| `08`–`09` | Confusion matrices (19 and 6 classes, one per model) |
| `10`–`12` | Per-class F1, feature importances, decision tree (first three levels) |

| Tables | Content |
|---|---|
| `01`–`05` | File inventory, cleaning summaries, descriptive statistics, outlier ratios |
| `06`–`09` | Precondition checks, correlated pairs, per-class KS statistics |
| `10`–`12` | Category mapping, grid-search results, convergence checks |
| `13`–`17` | Model metrics, per-class F1, top confusions, small-class F1, feature importances |

---

## Reproducing the results

1. **Get the data.** Download CICIoMT2024 from the [official page](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html) or the [Kaggle mirror](https://www.kaggle.com/datasets/outstandard09/ciciomt2024). Place the CSV files so that the structure looks like this:
   ```
   Dataset/WiFI_and_MQTT/train/*.csv   (51 files)
   Dataset/WiFI_and_MQTT/test/*.csv    (21 files)
   ```
2. **Install the dependencies** (developed with Python 3.13):
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the notebook** from the repository root, either in VS Code / Jupyter with *Run All*, or headless:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 iomt_attack_classification.ipynb
   ```
   A full run takes about 30 minutes on a 16-thread CPU with 15 GB RAM. All random operations use `SEED = 42`, and two independent runs produced identical metrics.

All paths are relative to the notebook. Figures and tables are written to `outputs/`.

---

## Limitations

- At most 20,000 rows per class are used for training because of memory limits. Training on the full data may change the results.
- Only the WiFi/MQTT part of the dataset is used; the Bluetooth captures are not distributed as feature CSV files.
- Train and test come from different capture sessions and differ clearly in distribution. In addition, 5.55% of the test rows appear exactly in the training sample.
- Duplicate rows in the test set are kept, to stay faithful to the official split.
- Logistic Regression is not tuned, and the search grids of the other models are small.

---

## Reference

S. Dadkhah, E. C. P. Neto, R. Ferreira, R. C. Molokwu, S. Sadeghi and A. A. Ghorbani, "CICIoMT2024: A benchmark dataset for multi-protocol security assessment in IoMT," *Internet of Things*, vol. 28, 101351, Dec. 2024. https://doi.org/10.1016/j.iot.2024.101351

The dataset is the property of its authors and is not redistributed in this repository. Please refer to the official page for its terms of use.

---

## License

The code, figures and tables in this repository are released under the [MIT License](LICENSE). The CICIoMT2024 dataset is not covered by this license.
