# Amazon Product Sales Prediction: Random Forest vs. XGBoost

This project compares **Random Forest Regression** and **XGBoost** for predicting Amazon product sales (`bought_in_last_month`) from product attributes such as price, discount, rating and reviews, rather than from historical time series.

## Results

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Random Forest | 978.42 | 182.15 | 0.9046 |
| **XGBoost** | **968.27** | 192.84 | **0.9065** |

XGBoost generalizes better, with a smaller gap between training and test performance (train R² 0.94 vs. 0.96 for Random Forest, which overfits slightly). Review count and product quality are the strongest drivers of sales.

## Dataset

[Amazon Products Sales Dataset (42K items, 2025)](https://www.kaggle.com/datasets/ikramshah512/amazon-products-sales-dataset-42k-items-2025) by ikramshah512 on Kaggle. This project uses the `amazon_products_sales_data_uncleaned.csv` file, which leaves 32,233 products after dropping rows without sales data.

The dataset is not included in this repository. Download the CSV from Kaggle and upload it when running the notebook.

## Pipeline

1. **Cleaning**: parse prices, ratings, review counts and "bought in last month" text (e.g. `2K+` → 2000), and encode best-seller, sponsored, coupon and buy-box flags.
2. **Feature engineering**: price gap, discount %, review-weighted rating, log reviews, month and weekday.
3. **Missing values and outliers**: imputation, 1% winsorizing of price and review features, log transform of the target, and trimming target values above the 99th percentile.
4. **Modeling**: 80/20 split stratified on target deciles, with hyperparameters tuned by `GridSearchCV` (5-fold CV).
5. **Evaluation**: RMSE, MAE and R² on both log and original scales.

## How to Run

Open `AmazonFinalVersion.ipynb` in Google Colab, upload the dataset CSV when prompted, and run all cells.

**Tech:** Python, pandas, NumPy, scikit-learn, XGBoost, SciPy, Matplotlib

## Author

Kellen Valerie, Informatics, Universitas Multimedia Nusantara
