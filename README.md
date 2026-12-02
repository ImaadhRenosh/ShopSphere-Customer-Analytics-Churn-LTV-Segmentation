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
| Lifetime Value regression | Random Forest | R² 0.931, RMSE $240.90, MAE $162.12 |
| Customer segmentation | K-Means (k = 3) | Silhouette 0.170, Davies-Bouldin 1.79 |

For every supervised model, cross-validation and test scores differ by less than 0.01, so none of them shows signs of overfitting.

## Technologies Used
- **Programming Language:** Python
- **Libraries:** pandas, NumPy, scikit-learn, Matplotlib, Seaborn, SciPy
- **Tools:** Jupyter Notebook, Google Colab, Git

## Prerequisites
- Python 3.x
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- SciPy

## Installation & How to Run
To set up and run the project locally:

1. **Clone the Repository**:
    ```sh
    git clone https://github.com/ImaadhRenosh/ShopSphere-Customer-Analytics-Churn-LTV-Segmentation.git
    cd ShopSphere-Customer-Analytics-Churn-LTV-Segmentation
    ```

2. **Install Dependencies**:
    ```sh
    pip install pandas numpy scikit-learn matplotlib seaborn scipy jupyter
    ```

3. **Get the dataset**: Download the [E-commerce Customer Behavior dataset from Kaggle](https://www.kaggle.com/datasets/dhairyajeetsingh/ecommerce-customer-behavior-dataset). Save it as `ecommerce_customer_churn_dataset.csv` in the [`notebooks`](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/notebooks) folder.

4. **Run the notebooks in order**: Run [`Task1_Data_Preprocessing.ipynb`](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/notebooks/Task1_Data_Preprocessing.ipynb) first. It writes `shopsphere_cleaned.csv`, which Tasks 2, 3 and 4 read.

## Demo

### Task 1: Data preprocessing
Missingness ranges from 0.3% to 12% across 14 columns. The churn rate among rows with missing values is about the same as the overall rate (~0.29), which supports Missing At Random and justifies median imputation. Logically impossible values (for example, Age > 100, negative purchases, or rates above 100%) are converted to missing before imputation, so they can't distort the medians.

![Missing values](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task1_missing_values.png)

Extreme but plausible values, such as genuinely high spenders, are kept and reviewed rather than deleted.

![Outlier boxplots](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task1_outlier_boxplots.png)

Besides the three features the brief requires, I added an `Engagement_Risk_Ratio` feature. It captures a different signal from either of its parent scores.

![Engagement-to-risk ratio](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task1_engagement_risk_ratio.png)

### Task 2: Churn classification
Random Forest leads on all five metrics.

![Classification metric comparison](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task2_metric_comparison.png)

The confusion matrices separate the two kinds of error. A missed churner (false negative) costs ShopSphere more than an unnecessary retention offer (false positive).

![Confusion matrices](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task2_confusion_matrices.png)

![ROC curves](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task2_roc_curves.png)

![Churn feature importance](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task2_feature_importance.png)

### Task 3: Lifetime Value regression
The three linear models finish level at R² 0.761. Random Forest reaches 0.931 and roughly halves the dollar error.

![Regression error comparison](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task3_error_comparison.png)

![Actual vs predicted](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task3_actual_vs_predicted.png)

![Residual plots](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task3_residuals.png)

I tested log-transforming the target and rejected it, based on the result rather than by default. Converting predictions back to dollars with `expm1` amplified the errors: one prediction reached $195,057 when the real maximum is $8,987, and R² fell to −9.19. Only the extremely skewed `Average_Order_Value` feature (skew 42.4) was log-transformed.

![LTV feature importance](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task3_feature_importance.png)

### Task 4: Customer segmentation
The elbow plot has no clear bend; the WCSS falls almost linearly. I therefore chose k = 3 from the Silhouette score instead of reading an elbow that isn't there.

![Elbow and silhouette](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task4_elbow_silhouette.png)

I chose DBSCAN's `eps` from a k-distance plot and checked several `min_samples` values against noise rate and Davies-Bouldin, rather than guessing either one.

![DBSCAN k-distance plot](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task4_dbscan_k_distance.png)

![Clustering metric comparison](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task4_metric_comparison.png)

![PCA cluster plots](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/images/task4_pca_clusters.png)

The K-Means profiles produce three behavioural segments. Age (37.7) and tenure (3.0 years) are identical across all three, so the segments come from behaviour, not demographics:

| Segment | Share | Login freq | Purchases | Avg LTV | Cart abandon | Service calls |
|---|---|---|---|---|---|---|
| Low-Engagement / At-Risk | 61.5% | 7.6 | 9.6 | $1,044 | 65.4% | 6.5 |
| High-Value Loyal | 36.6% | 18.5 | 19.0 | $2,107 | 43.1% | 4.2 |
| Small Mixed-Signal | 1.9% | 11.6 | 13.4 | $1,446 | 57.0% | 5.7 |

## Known Limitations and Next Steps
These are the weaknesses I found in my own results.

- **The best churn model still misses about a third of churners.** Random Forest's recall is 0.678. Because a missed churner costs more than a false alarm, the next step is to tune the decision threshold for recall instead of using the default 0.5.
- **The Lifetime Value score looks better than it is.** `Total_Purchases` and `Average_Order_Value` together account for about 98% of the Random Forest's feature importance. LTV is roughly the product of those two inputs, so R² 0.93 mostly measures how well a tree can rebuild that product. Linear models can't multiply features, which explains their 0.76 ceiling. A real forecasting setup would predict future LTV from early-tenure behaviour only.
- **The clusters are weak.** The best Silhouette score is 0.17. In the PCA plots, the horizontal bands follow the one-hot encoded categorical columns, so encoding choices shape the clusters. Next step: cluster on behavioural features only, and compare the results with and without the categorical columns.
- **GMM gave no soft assignments.** GMM's advantage is soft, probabilistic membership, but I tested it with `predict_proba` and every one of the 50,000 customers got a probability of exactly 1.0 for a single cluster. In practice it behaves like K-Means here and scored worst on both clustering metrics.
- **The search was limited by runtime.** To keep training time manageable, I used 3-fold cross-validation, a Linear SVM instead of an RBF kernel (which scales badly to 40,000 rows), and a 5,000-row sample for Agglomerative clustering.

## Usage
After launching the notebooks, you can:
- Reproduce the full cleaning and feature-engineering pipeline.
- Compare four churn classifiers and four LTV regressors on held-out data.
- Segment customers and profile each segment in plain business terms.

## Contributing
Contributions are welcome! If you'd like to improve this project, please follow these steps:
1. Fork the repository.
2. Create a new branch for your feature or bug fix.
3. Commit your changes and push the branch.
4. Open a pull request detailing your changes.

## License
This project is licensed under the MIT License (see [LICENSE](ShopSphere-Customer-Analytics-Churn-LTV-Segmentation/LICENSE)). The dataset belongs to its Kaggle author and isn't redistributed here.

## Acknowledgements
- The dataset's author on Kaggle ([E-commerce Customer Behavior dataset](https://www.kaggle.com/datasets/dhairyajeetsingh/ecommerce-customer-behavior-dataset)).
- The COMP50059 Artificial Intelligence module at APIIT Sri Lanka / University of Staffordshire, for the ShopSphere scenario.
- Thanks to the contributors of scikit-learn, pandas, Matplotlib and Seaborn.

## Contact
For any questions or suggestions, feel free to reach out:
- **Email:** imaadhrenosh@gmail.com
- **LinkedIn profile**: [LinkedIn profile](https://www.linkedin.com/in/imaadh-renosh-007aba348)
