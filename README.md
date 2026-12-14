# ✈️ Flight Price Prediction Using Machine Learning

## 1. Project Overview

This project focuses on predicting flight ticket prices using machine learning regression techniques. It analyzes historical flight information and identifies patterns between flight characteristics and ticket prices.

The objective is to build a reliable predictive model that estimates flight fares based on factors such as airline, journey date, departure time, arrival time, route, number of stops and flight duration.

**Project Type:** Machine Learning – Regression  
**Domain:** Travel & Aviation  
**Language:** Python  
**Environment:** Jupyter Notebook / Google Colab  
**Dataset Size:** 10,459 records after preprocessing  
**Selected Algorithm:** Extra Trees Regressor

## 2. Business Problem

Flight ticket prices vary depending on several factors, including airline, route, journey date, departure time, arrival time and number of stops.

Understanding these relationships can help estimate flight fares and support better price-related decision-making.

This project develops a machine learning model that learns from historical flight data and estimates ticket prices based on available flight characteristics.

## 3. Project Objectives

- Perform exploratory data analysis to understand flight pricing patterns.
- Clean and preprocess the dataset.
- Extract meaningful features from date, time and duration columns.
- Identify relationships between flight characteristics and ticket prices.
- Train and compare multiple regression algorithms.
- Evaluate model performance using appropriate regression metrics.
- Save and verify the final trained model for reuse.

## 4. Dataset Description

The dataset contains historical flight information with the following features:

| Feature | Description |
|---|---|
| Airline | Airline operating the flight |
| Date_of_Journey | Date of travel |
| Source | Departure city |
| Destination | Arrival city |
| Route | Flight route |
| Dep_Time | Departure time |
| Arrival_Time | Arrival time |
| Duration | Total flight duration |
| Total_Stops | Number of stops |
| Additional_Info | Additional flight information |
| Price | Target variable (ticket price) |

**Target Variable:** Price

The project uses historical flight observations from 2019.

## 5. Technologies and Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 6. Project Workflow

### Phase 1: Data Loading and Inspection
- Imported the required Python libraries.
- Loaded the flight dataset.
- Examined dataset dimensions, data types and statistical information.
- Identified missing values and duplicate records.

### Phase 2: Data Cleaning
- Handled missing records.
- Removed duplicate observations.
- Standardized inconsistent categorical values.
- Investigated unusual duration observations.
- Validated the cleaned dataset.

### Phase 3: Exploratory Data Analysis (EDA)
Analyzed:
- Flight price distribution.
- Airline-wise pricing patterns.
- Source and destination distributions.
- Relationship between number of stops and ticket prices.
- Journey weekday patterns.
- Departure and arrival time distributions.
- Flight duration and price relationships.
- Correlation between numerical variables.

### Phase 4: Feature Engineering and Preprocessing
- Extracted journey day, month and weekday.
- Extracted departure and arrival hours and minutes.
- Converted flight duration into minutes.
- Converted total stops into numerical values.
- Standardized categorical labels.
- Selected relevant input features.
- Applied OneHotEncoder to categorical variables.
- Applied StandardScaler to numerical variables.

### Phase 5: Model Preparation
- Separated independent features and target variable.
- Identified repeated feature combinations.
- Applied GroupShuffleSplit for an 80:20 training-testing split.
- Used group-aware cross-validation to reduce identical-feature leakage.

### Phase 6: Model Training and Comparison

Four regression algorithms were evaluated:

1. Linear Regression
2. Ridge Regression
3. Random Forest Regressor
4. Extra Trees Regressor

Five-fold GroupKFold cross-validation was used for model comparison.

### Phase 7: Model Evaluation and Tuning
- Evaluated models using MAE, RMSE and R².
- Investigated potential overfitting.
- Performed manual hyperparameter experiments on Extra Trees.
- Compared different tree-depth and minimum-leaf configurations.
- Selected the original Extra Trees configuration based on its lowest cross-validation MAE.

### Phase 8: Model Saving and Verification
- Created a complete preprocessing and modelling pipeline.
- Saved the trained pipeline using Joblib.
- Loaded the saved model.
- Verified prediction consistency.
- Generated an individual flight price prediction.

## 7. Model Comparison Results

The following results were obtained using five-fold GroupKFold cross-validation.

| Model | MAE | RMSE | R² |
| Extra Trees | 949.40 | 1740.92 | 0.86 |
| Random Forest | 1020.54 | 1749.99 | 0.86 |
| Ridge Regression | 1794.66 | 2641.59 | 0.68 |
| Linear Regression | 1795.31 | 2643.23 | 0.68 |

**Selected Model: Extra Trees Regressor**

Extra Trees achieved the lowest cross-validation MAE and demonstrated stronger overall predictive performance than the other evaluated algorithms.

## 8. Final Model Performance

The selected model was evaluated on the untouched testing dataset.

| Evaluation Metric | Test Result |
| MAE | ₹920.64 |
| RMSE | ₹1,824.23 |
| R² Score | 0.8331 |

### Interpretation

- **MAE – ₹920.64:** The average absolute difference between actual and predicted prices was approximately ₹921.
- **RMSE – ₹1,824.23:** Indicates the magnitude of prediction errors while penalizing larger errors more heavily.
- **R² – 0.8331:** The model explains approximately 83.31% of the variation in the testing data.

The results indicate that the model captures meaningful pricing patterns, although individual prediction errors remain.

## 9. Hyperparameter Tuning

Manual hyperparameter experiments were performed using three Extra Trees configurations.

The following parameters were investigated:

- `max_depth`
- `min_samples_leaf`

The experiments demonstrated trade-offs between MAE, RMSE and R². No tuned configuration consistently outperformed the original model across all metrics.

Therefore, the original Extra Trees configuration was retained.

## 10. Model Saving and Prediction

The complete preprocessing and modelling pipeline was saved using Joblib.

**Saved Model:** `flight_price_model.pkl`

The saved model was successfully loaded, and its predictions matched those generated by the original pipeline.

An individual flight record was also used to demonstrate price prediction.

**Example Predicted Flight Price: ₹6,682.21**

## 11. Challenges and Solutions

| Challenge | Solution |
| Missing values | Removed the affected incomplete observation |
| Duplicate records | Removed exact duplicate observations |
| Inconsistent categories | Standardized category names |
| Date and time stored as text | Extracted numerical date and time components |
| Duration stored as text | Converted duration into minutes |
| Unusual duration observation | Investigated and removed an invalid observation |
| Repeated feature combinations | Used group-based splitting and validation |
| Model overfitting | Investigated tree-complexity hyperparameters |

## 12. Key Learnings

- Data cleaning and feature engineering are essential for reliable machine learning.
- Exploratory data analysis helps identify important pricing patterns.
- Different regression algorithms can produce substantially different results.
- Group-based validation helps reduce leakage from repeated input combinations.
- Cross-validation provides a more reliable basis for model comparison.
- Training and testing performance should both be examined to identify overfitting.
- Integrating preprocessing and modelling into a single pipeline improves reproducibility.

## 13. Limitations and Future Improvements

### Limitations
- The dataset contains historical flight observations from 2019.
- Real-time demand, seat availability, booking timing and competitor pricing are not available.
- Some flight categories have relatively few observations.
- The model may not generalize to current airfare markets without updated data.

### Future Improvements
- Train and validate the model using more recent flight data.
- Include booking lead time, demand and seat availability where available.
- Explore additional gradient-boosting algorithms.
- Perform more systematic hyperparameter optimization.
- Develop a user interface or web application for interactive fare estimation.
- Monitor prediction errors and periodically retrain the model.

## 14. Conclusion

This project demonstrates an end-to-end machine learning workflow for flight fare estimation, covering data cleaning, exploratory analysis, feature engineering, model comparison, evaluation and model persistence.

Extra Trees Regressor was selected based on its cross-validation performance and achieved a test R² score of 0.8331.

The saved pipeline successfully generated consistent predictions after being reloaded.

The project provides a foundation for historical-pattern-based flight price estimation. Further validation using recent and real-world flight data would be necessary before considering production deployment.

---

**Project developed using Python, Pandas, NumPy and Scikit-learn.**
