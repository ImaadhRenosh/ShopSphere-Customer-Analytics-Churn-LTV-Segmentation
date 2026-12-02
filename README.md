# University of Staffordshire (APIIT Sri Lanka) Bachelor of Artificial Intelligence Project:
# COMP50059 Artificial Intelligence – Individual Assignment
# ShopSphere Customer Analytics: Churn Prediction, Lifetime Value Regression & Customer Segmentation

## Table of Contents
- [Overview](#overview)
- [Project Aim](#project-aim)
- [Results at a Glance](#results-at-a-glance)
- [Technologies Used](#technologies-used)
- [Prerequisites](#prerequisites)
- [Installation & How to Run](#installation--how-to-run)
- [Demo](#demo)
- [Known Limitations and Next Steps](#known-limitations-and-next-steps)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

# Overview
I built a full machine learning pipeline for ShopSphere, a fictional international online retailer. Its customer registrations are growing, but so is churn. The project follows CRISP-DM across four notebooks, using a 50,000-customer, 25-column e-commerce dataset:

1. **Data preprocessing:** an audit of missing, duplicate and impossible values, a check that missingness is unrelated to churn, median imputation, an outlier review, and engineered features.
2. **Classification:** churn prediction with Logistic Regression, Random Forest, KNN and Linear SVM.
3. **Regression:** customer Lifetime Value forecasting with Linear, Ridge, Lasso and Random Forest regressors.
4. **Clustering:** customer segmentation with K-Means, Agglomerative, DBSCAN and Gaussian Mixture Models.

Every model is tuned with grid search and 3-fold cross-validation. Each is evaluated on a held-out test set with several metrics, and I compared cross-validation and test scores to check for overfitting.

# Project Aim
My goal was to answer three linked business questions with evidence rather than assumptions:

- **Who is about to leave?** I compared four classifiers using metrics that suit a 71/29 class imbalance, because accuracy alone is misleading.
- **How much is each customer worth?** I predicted Lifetime Value in real dollar terms and tested whether log-transforming the target helps.
- **What kinds of customers are there?** I chose the number of clusters systematically and turned the clusters into named business segments.

To keep the code consistent and easy to review, I wrote reusable helper functions (`run_grid_search`, `evaluate_classifier`, `evaluate_regressor`, `evaluate_clustering`). Each code cell also starts with a short comment explaining what it does and why.

## Results at a Glance

| Task | Best model | Test result |
|---|---|---|
| Churn classification | Random Forest | F1 0.759, ROC-AUC 0.908, Precision 0.863, Recall 0.678 |
| Lifetime Value
