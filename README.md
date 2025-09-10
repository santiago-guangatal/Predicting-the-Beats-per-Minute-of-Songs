# Predicting Beats-per-Minute (BPM) of Songs

## Overview  
This project builds a **machine learning pipeline** to predict the **tempo (BPM)** of songs using a dataset from Kaggle competition **[Predicting the Beats-per-Minute of Songs](https://www.kaggle.com/competitions/playground-series-s5e9/data)**. 
Each track is represented by nine engineered audio features such as rhythm consistency, loudness, mood, energy, and acoustic properties.  
The goal is to explore the relationship between **audio characteristics** and **song tempo**, and to benchmark different modeling approaches.

---

## Dataset  
Each row represents a track with the following features:

| Feature                  | Description                                                           |
|--------------------------|-----------------------------------------------------------------------|
| `RhythmScore`            | Normalized measure of rhythmic consistency capturing beat regularity.  |
| `AudioLoudness`          | Overall loudness in decibels (negative values = quieter).              |
| `VocalContent`           | Ratio of vocals relative to instrumentals.                             |
| `AcousticQuality`        | Strength of acoustic elements vs. synthetic ones.                      |
| `InstrumentalScore`      | Dominance of instrumental components.                                 |
| `LivePerformanceLikelihood` | Probability the track resembles a live performance.                 |
| `MoodScore`              | Encodes emotional quality from calm to energetic.                      |
| `TrackDurationMs`        | Track duration in milliseconds.                                       |
| `Energy`                 | Normalized measure of intensity and drive.                            |
| **`BeatsPerMinute`**     | **Target** – Tempo in BPM.                                            |

---

## Workflow  
1. **Exploratory Data Analysis (EDA)**  
   - Checked data types, missing values, outliers, and duplicates.  
   - Confirmed balanced target distribution (~47–206 BPM).  

2. **Feature Engineering**  
   - F-test ranking to assess feature importance.  
   - Custom pipelines for different model families:  
     - **Histogram Gradient Boosting (HGB)**: domain flags (short/long tracks), ratios (vocal vs. instrumental), energy density.  
     - **MLP**: log transforms, quadratic terms, and pairwise feature interactions.  

3. **Modeling & Hyperparameter Tuning**  
   - **Base models:** Ridge Regression, Histogram Gradient Boosting, and Multi-Layer Perceptron.  
   - **Stacking Regressor:** Combined base models with Ridge meta-learner.  
   - Hyperparameter search: **Optuna** and **HalvingRandomSearchCV**.  

4. **Evaluation**  
   - Metrics: RMSE and R² compared to a median-BPM baseline.  
   - Best model: **Stacking Regressor** with RMSE ≈ **26.45** and R² ≈ **0.001** (minimal improvement over baseline).  
   - Findings suggest that additional feature engineering or alternative models are needed for meaningful gains.

---

## Results  
| Model              | RMSE   | R²       |
|--------------------|--------|----------|
| Baseline (Median)  | 26.46  | 0.000    |
| Ridge Regression    | 26.46  | -0.001   |
| HistGradientBoosting| 26.45  | 0.000    |
| MLP Regressor       | 26.58  | -0.005   |
| **Stacked Ensemble**| **26.45** | **0.001** |

Predictions clustered tightly around the mean BPM, forming a narrow band in the predicted vs. actual scatter plot.

---

## Technologies  
- **Python:** NumPy, Pandas, Matplotlib, SciPy, scikit-learn, Optuna  
- Stacking and hyperparameter search with **HalvingRandomSearchCV** and **Optuna**  

---
