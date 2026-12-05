# DSA-capstone-project-Climate-Health-Analysis
A machine learning capstone project focused on predicting climate-sensitive health outcomes using environmental and climate data. The project explores relationships between temperature, precipitation, geographical location, and health-related outcomes through data analysis, visualization, and predictive modelling.

# Detecting Climate-Linked Patterns in Mortality Data

A supervised machine learning project that predicts whether a recorded death falls into a **climate-sensitive** category, using health, demographic, geographic and climate-related data.

---

## Problem statement

Health outcomes are shaped by more than biology. Age, living conditions, geography and environmental factors all influence vulnerability to illness and death. This project builds a **binary classification model** that outputs:

- a predicted class: climate-sensitive (1) or not (0), and
- the probability that a death is climate-sensitive.

## Dataset

| Item | Detail |
|---|---|
| Records | 3,146 rows |
| Columns | 13 |
| Target | `is_climate_sensitive` (1 = climate-sensitive, 0 = not) |
| Features | `zone`, `gender`, `deathdate`, `age`, `avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`, `latitude`, `longitude`, `location` |
| Identifier | `ID` |


---

## Project workflow

### 1. Data cleaning

| Check | Outcome |
|---|---|
| Missing values | None found |
| Duplicates (rows and `ID`) | None found |
| `deathdate` | Converted from text to datetime |
| `age` | Valid range, no impossible values. Records with age 0 are infants under one year and were **kept**.  |
| Climate values | Minimum ≤ average ≤ maximum temperature in every row. Precipitation is right-skewed; extreme rainfall days are real values and were **kept**. |
| `zone` | Label `Peri_urban` tidied to `Peri-urban` |


### 2. Exploratory data analysis

| Question | Visual | Key finding |
|---|---|---|
| **Q1.** Class distribution | Bar chart | 65.1% climate-sensitive (2,047) vs 34.9% not (1,099). Moderately imbalanced. A model that predicts "climate-sensitive" for everyone already scores an F1 of about 0.79. |
| **Q2.** Age and gender |  bar charts | **Age is a strong signal.** The climate-sensitive share is 92.3% at ages 1-4 and 78.8% under 1, then falls steadily to 29.6% at 65+. Gender is weak: 67.2% (female) vs 63.2% (male). |
| **Q3.** Temperature and rainfall | Three-panel boxplot, median and mean tables | Temperature and rainfall at the time of record are almost identical across the two classes (medians differ by about 0.05 °C and 0.02 mm). Rainfall is right-skewed. |
| **Q4.** Zone | Bar charts | The climate-sensitive share does not vary meaningfully zone (64.1% Peri-urban vs 65.7% Rural). |

**EDA conclusion:** age is the dominant driver. Gender, zone, and same-day weather carry little signal on their own.

### 3. Feature engineering

16 features were built for modelling:

- **Date:** `death_year`, plus `month_sin` and `month_cos` (circular month encoding so December and January are neighbours).
- **Age:** `age`, `is_infant` (age 0) and `is_under5` flags, to capture the non-linear age pattern.
- **Climate:** raw temperatures and precipitation, `temp_range` (maximum minus minimum) and `log_precip` (log transform to reduce skew).
- **Geography and demographics:** `latitude`, `longitude`, `gender_male` and `zone_rural` (0/1 encoding).

Excluded: `ID`, raw `deathdate`, `location` text, and the label column `Climate_status` (the target in words, which would cause data leakage).

Correlation with the target: `age` -0.44, `is_under5` +0.43, `death_year` -0.17, `is_infant` +0.21. Climate, latitude and longitude features were all within ±0.04.

### 4. Data preparation

- **Split:** 80/20 stratified train/test split (2,516 / 630 records), preserving the 65/35 class ratio in both.
- **Standardisation:** numeric features were standardised (mean 0, standard deviation 1) using statistics learned from the training set only, to prevent data leakage. Scaled data is used for Logistic Regression; tree-based models use unscaled data.
- **Class imbalance:** handled with class weights (`balanced`, about 1.43 for class 0 and 0.77 for class 1) instead of resampling. Every model was trained **with and without** weights so the effect could be measured.
- **Baseline:** a majority-class model scores accuracy 0.651, F1 0.788, ROC-AUC 0.500 and a final score of 0.673.

### 5. Models

| Model | Why it was chosen |
|---|---|
| **Logistic Regression** | Simple, fast and interpretable baseline that outputs probabilities |
| **Random Forest** | Many trees voting together; captures non-linear patterns and interactions and is robust to outliers |
| **Gradient Boosting** | Trees built sequentially, each correcting the last; typically strong on tabular data |

### 6. Results

Evaluated on the held-out test set. Final score = 0.6 × F1 + 0.4 × ROC-AUC. F1 is for the climate-sensitive class.

| Model | Accuracy | Precision | Recall | F1 | Train AUC | Test AUC | Final score |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.762 | 0.785 | 0.873 | 0.827 | 0.807 | 0.834 | **0.830** |
| Gradient Boosting | 0.763 | 0.787 | 0.873 | 0.828 | 0.908 | 0.831 | 0.829 |
| Random Forest | 0.735 | 0.768 | 0.849 | 0.806 | 0.919 | 0.831 | 0.816 |
| Logistic Regression (weighted) | 0.752 | 0.849 | 0.754 | 0.798 | 0.807 | 0.834 | 0.813 |
| Gradient Boosting (weighted) | 0.749 | 0.884 | 0.707 | 0.786 | 0.910 | 0.835 | 0.805 |
| Random Forest (weighted) | 0.733 | 0.888 | 0.676 | 0.767 | 0.919 | 0.833 | 0.794 |
| Baseline (majority class) | 0.651 | 0.651 | 1.000 | 0.788 | 0.500 | 0.500 | 0.673 |

**Key takeaways**

1. **Every model beats the baseline** (final scores 0.794 to 0.830 against 0.673). About 85% of the improvement comes from ROC-AUC, since the baseline already scores a high F1 by predicting the majority class.
2. **The models rank records equally well.** Test AUC is 0.831 to 0.835 for all six, so extra model complexity added nothing. The information in the data, mainly age, sets the ceiling.
3. **Class weights traded recall for precision.** Precision rose and recall fell in all three model families, and F1 dropped. For this F1 definition, the unweighted models scored best.
4. **Mild overfitting in the tree models.** Random Forest and Gradient Boosting score about 0.08 to 0.09 higher on training AUC than on test AUC. Logistic Regression shows no gap.
5. **Final model: Logistic Regression (unweighted).** It has the top final score (0.830), shows no overfitting gap and is the easiest to explain. Gradient Boosting is effectively tied (0.829).
6. **The model is stronger on climate-sensitive records than on the rest.** It catches 87% of climate-sensitive records (recall 0.87) but only 55% of non-climate-sensitive ones, so it produces false alarms.


---

## Tools and libraries

Python, pandas, NumPy, Matplotlib, seaborn, SciPy and scikit-learn, run in a Jupyter notebook.

