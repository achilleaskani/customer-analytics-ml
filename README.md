# Customer Analytics with Machine Learning

Three machine learning analyses on customer data, each answering a business question: what drives customer spend, which customers will subscribe to a term deposit, and which customer segments exist. Built in Python with scikit-learn as the final assignment for the *Programming and Computing Domains* course of the MSc in Business Administration, Analytics and Information Systems, National and Kapodistrian University of Athens.

## Business questions

| Notebook | Question | Method |
|---|---|---|
| `01_spend_regression.ipynb` | What drives how much an e-commerce customer spends? | Multiple linear regression |
| `02_subscription_classification.ipynb` | Which bank customers will subscribe to a term deposit? | KNN, Logistic Regression, Gaussian Naive Bayes, SVM |
| `03_customer_segmentation_clustering.ipynb` | Which customer segments exist in the bank's customer base? | K-means clustering |

## Key findings

- **Spend:** membership tier and items purchased are the dominant drivers of customer spend. The final model reaches R² = 0.998 on test data (MAE ≈ 11.5); see Limitations.
- **Subscription:** SVM with an RBF kernel performs best (accuracy 73.1%, F1 0.675, ROC-AUC 0.774), showing the decision boundary is non-linear. Call `duration` was dropped to prevent leakage, since it is only known after the call ends.
- **Segments:** four interpretable segments (financially stressed, previously engaged, older affluent, young middle-class) with term-deposit subscription rates from 28.7% to 66.2%, a basis for targeting future campaigns.

## Data

Both datasets are licensed CC0: Public Domain.

- [E-commerce Customer Behavior Dataset](https://www.kaggle.com/datasets/uom190346a/e-commerce-customer-behavior-dataset): 350 rows × 11 columns
- [Bank Marketing Dataset](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset): 11,162 rows × 17 columns (originally Moro et al., 2014, UCI Machine Learning Repository)

## Tools

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, Jupyter.

## Method

Each notebook follows the same structure: Imports → Load & Describe → EDA → Descriptive Statistics → Preprocessing → Apply Algorithm → Evaluation. Key techniques include one-hot and ordinal encoding, standard scaling, multicollinearity analysis, sentinel-value handling (`pdays = -1`), signed-log skew correction, stratified train/test splits, multi-metric evaluation (accuracy, precision, recall, F1, ROC-AUC), the elbow method and silhouette score, and validating clusters against the held-out label.

## Project structure

```
customer-analytics-ml/
├── 01_spend_regression.ipynb
├── 02_subscription_classification.ipynb
├── 03_customer_segmentation_clustering.ipynb
├── requirements.txt
└── data/
    ├── bank.csv
    └── ecommerce_customer_behavior.csv
```

## How to run

Requirements: Python 3.10+.

```bash
git clone https://github.com/achilleaskani/customer-analytics-ml.git
cd customer-analytics-ml
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Open any notebook and run all cells. Each notebook is self-contained.

## Limitations

- The near-perfect regression fit reflects how the e-commerce dataset is constructed: spend is almost fully determined by membership tier and items purchased. It should not be read as real-world predictive power.
- For clustering, the elbow method and silhouette score disagree on the number of clusters; k = 4 was chosen for business interpretability, with k = 2 also explored.

## Author

Achilleas Kaniamos