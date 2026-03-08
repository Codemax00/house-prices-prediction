# House Prices Prediction - Model Report

## Objective

The goal of this project is to build an accurate predictive model for housing prices using the House Prices Advanced Regression Techniques dataset.

## Final Model Info

The final selected model is a **Gradient Boosting Regressor**, chosen for its ability to handle complex nonlinear relationships and interactions between features while preventing overfitting.

### Accuracy Metrics

- **R-squared (R2 Score)**: `~0.894` (89.4%)
- **Target Variable**: `SalePrice` (Log-transformed to handle right-skewness)

The evaluation was performed using a standard 80/20 train-test split. The 89.4% R2 score indicates an excellent fit, meaning that the model explains approximately 89.4% of the variance in housing prices.

### Data Preprocessing

To achieve this accuracy, we pass the dataset through a robust pipeline:

1. **Target Variable Transformation**: Predicting `np.log1p(SalePrice)` helps normalize the distribution, minimizing the impact of extreme outliers.
2. **Numeric Features**:
   - Imputed missing values using the **Median** strategy.
   - Scaled the features to have zero mean and unit variance using **StandardScaler**.
3. **Categorical Features**:
   - Imputed missing values with a constant label (`"missing"`).
   - Encoded the features using **One-Hot Encoding** (ignoring unknown categories automatically).

### Hyperparameters

The Gradient Boosting Regressor has been highly tuned with the following hyperparameters to prevent overfitting while learning complex patterns:

- `n_estimators`: 3000
- `learning_rate`: 0.05
- `max_depth`: 4
- `max_features`: 'sqrt'
- `min_samples_leaf`: 15
- `min_samples_split`: 10
- `loss`: 'squared_error'

## Repository Files

- `regression.ipynb`: The main notebook used to construct, train, and evaluate the final model, complete with all pipeline preprocessing steps.
- `eda.ipynb`: A separate notebook containing Exploratory Data Analysis, summary statistics, and feature correlation heatmaps.
