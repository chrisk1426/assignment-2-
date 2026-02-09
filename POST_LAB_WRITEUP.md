# Lab Assignment 2: Regression and Classification
## Post-Lab Write-Up

---

## Part A: Linear Regression

### Design and Approach
We implemented linear regression from scratch to predict wine citric acid levels using physicochemical features. The approach used least-squares estimation via `np.linalg.lstsq()` with a bias (intercept) column. We performed forward feature selection: starting with alcohol and density (as specified), we iteratively added the feature that reduced RMSE the most. Error was measured using Root Mean Squared Error (RMSE).

### Models and Parameter Selections
- **Linear model:** \( y = w_0 + w_1 x_1 + w_2 x_2 + \ldots \)
- **Training:** All 100 samples used for both fitting and evaluation (in-sample error)
- **Feature selection:** Greedy forward selection—each step added the feature yielding the lowest RMSE
- **Evaluation metric:** RMSE

### Evaluation Results

| Model | Features | RMSE |
|-------|----------|------|
| 2 features | alcohol, density | 0.1686 |
| 3 features | alcohol, density, volatile_acidity | 0.1320 |
| 4 features | alcohol, density, volatile_acidity, fixed_acidity | 0.1242 |
| Full model | all 10 features | 0.1055 |

**Key findings:** The best 3rd feature was `volatile_acidity`, and the best 4th was `fixed_acidity`. Using all features gave the lowest RMSE (0.1055), though this may risk overfitting with limited data. Plots (line plot of predictions vs actual, scatter plots, RMSE bar chart) are in `2A/assignment2A.ipynb`.

---

## Part B: k-Nearest Neighbor Classification

### Design and Approach
We implemented k-NN from scratch with L2 (Euclidean) distance. For the Lenses dataset (all numerical features), we used standard Euclidean distance. For the Credit Approval dataset (mixed numerical and categorical features), we used a combined distance: squared difference for numerical features and 0/1 (same/different) for categorical features. Preprocessing for Credit included missing-value imputation (mode for categorical, label-conditioned mean for numerical), categorical encoding, and z-score normalization of numerical features.

### Models and Parameter Selections
- **Distance:** L2 for numerical; 0 if same, 1 if different for categorical
- **k values tested:** 1, 3, 5, 7
- **Lenses:** 18 train, 6 test; all features numerical
- **Credit Approval:** 552 train, 138 test; 6 numerical + 9 categorical features

### Evaluation Results

| Dataset | k=1 | k=3 | k=5 | k=7 |
|---------|-----|-----|-----|-----|
| Lenses | 1.0000 | 1.0000 | 0.5000 | 0.8333 |
| Credit Approval | 0.8116 | 0.8478 | 0.8333 | 0.8478 |

**Key findings:** For Lenses, k=1 or k=3 achieved perfect accuracy; k=5 performed worst. For Credit Approval, k=3 and k=7 performed best (84.78% accuracy). Preprocessing (imputation, encoding, z-normalization) was essential for Credit to obtain meaningful distance comparisons.

---

## Part C: Naive Bayes for Spam Detection

### Design and Approach
We implemented Gaussian Naive Bayes from scratch for binary spam classification. Class priors and per-class means/variances were estimated from training data. Prediction used log-probabilities to avoid numerical underflow. We identified the top 5 discriminative features using \( \text{score} = |\mu_{\text{spam}} - \mu_{\text{non-spam}}| / \sigma_{\text{pooled}} \).

### Models and Parameter Selections
- **Split:** 80% train, 20% test (random seed 42)
- **Likelihood:** Gaussian per feature per class
- **Variance smoothing:** \(\epsilon = 10^{-9}\) added to variances to avoid division by zero
- **Label mapping:** 1 = spam, 0 = not spam

### Evaluation Results

| Metric | Value |
|--------|-------|
| Accuracy | 0.8217 |
| Precision | 0.7233 |
| Recall | 0.9385 |
| F1-Score | 0.8170 |

**Confusion Matrix:** (Layout: [[TN, FP], [FN, TP]])

|  | Predicted Not Spam | Predicted Spam |
|---|-------------------|----------------|
| **Actual Not Spam** | 390 | 140 |
| **Actual Spam** | 24 | 366 |

**Top 5 Most Discriminative Features:**

1. word_freq_your (score = 0.8329)
2. word_freq_000 (score = 0.6484)
3. word_freq_remove (score = 0.6458)
4. char_freq_$ (score = 0.6274)
5. word_freq_hp (score = 0.5978)

Distribution plots for these features (spam vs non-spam) are in `2C/assignment2C.ipynb`.

---

## Plots and Visualizations

All plots are embedded in the respective Jupyter notebooks:

- **Part A (`2A/assignment2A.ipynb`):** Line plot (predictions vs actual), scatter plots (predicted vs actual per model), RMSE bar chart
- **Part B (`2B/assignment2B.ipynb`):** Results tables in the Summary section
- **Part C (`2C/assignment2C.ipynb`):** Histograms of top 5 discriminative features (spam vs non-spam)

---

## Reflection

This lab reinforced implementation of fundamental ML algorithms from first principles. Part A showed how feature selection affects linear regression and the risk of overfitting with many features. Part B highlighted the importance of preprocessing (especially for mixed data) and the bias–variance trade-off in k. Part C demonstrated that Naive Bayes, despite strong assumptions, can perform well on real-world tasks like spam detection when features carry sufficient class information.
