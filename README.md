# Task 1: Linear Regression - Predicting Car Fuel Economy

IEEE PUA Student Branch, AI & Machine Learning Track

The goal is to predict a car's fuel economy (`mpg`, miles per gallon) from its engine size, horsepower, weight and other features.

## Dataset

Auto MPG: 398 cars from 1970 to 1982. Downloaded as CSV from [seaborn-data](https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv) (originally from the UCI Machine Learning Repository), then converted to Excel. An `id` column was added.

Missing data in `cars_data.xlsx`:

- **6 `horsepower` values** were already missing in the original data. They are filled with the training median.
- **40 `mpg` values** were removed at random on purpose. The model predicts them, and `answer_key.xlsx` holds the real values for checking.

## Files

| File | What it is |
|---|---|
| `main.py` | The whole pipeline |
| `cars_data.xlsx` | Dataset with missing values |
| `answer_key.xlsx` | Real values of the 40 removed cells |
| `results/filled_data.xlsx` | Dataset with the blanks filled in |
| `results/check_predictions.xlsx` | Predicted vs real value for each removed cell |
| `plots/` | Charts made by the script |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Steps

1. Load the Excel file with pandas.
2. Clean: check missing values, drop the car name, encode `origin` as 0/1 columns, plot distributions.
3. EDA: scatter plots and correlation of each feature with `mpg`.
4. Split 80% train / 20% test and fit `LinearRegression`.
5. Evaluate with MSE, RMSE and MAE, and plot the regression line.
6. Predict the 40 blank cells and compare them with the answer key.

## Results

| Test | MSE | RMSE | MAE |
|---|---|---|---|
| All features (test set) | 8.93 | 2.99 | 2.39 |
| Weight only (test set) | 16.49 | 4.06 | 3.45 |
| All features (40 removed cells) | 11.14 | 3.34 | 2.54 |

Using all features works much better than weight alone. The relationship between the features and `mpg` is curved, so a straight-line model tends to miss very economical cars and some unusual ones.

![Feature distributions](plots/1_distributions.png)
![Scatter plots](plots/2_scatter_plots.png)
![Actual vs predicted](plots/3_actual_vs_predicted.png)
![Regression line](plots/4_regression_line.png)
