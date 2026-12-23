Breast Cancer Diagnosis Classification

A machine learning classification pipeline to predict whether a breast mass is Malignant (M = 1) or Benign (B = 0) using cell nucleus features from digitized fine needle aspirate (FNA) images.

Project Overview

This project performs end-to-end exploratory data analysis (EDA), multicollinearity-based feature selection, feature scaling, hyperparameter tuning, and model benchmarking across seven supervised classification algorithms.

Dataset Summary

• Source File: breast_cancer.csv
• Samples: 569 rows (357 Benign, 212 Malignant)
• Original Features: 32 columns (id, diagnosis, and 30 numeric cell nucleus measurements across mean, standard error, and worst/largest values)
• Missing Values: None (0 nulls across all columns)

Exploratory Data Analysis (EDA)


1. Target Class Distribution (M = 1, B = 0)
![alt text](images/image-1.png)

2. Missing Values Check

![alt text](images/image.png)


3. Feature Density Distributions (30 Features)

![alt text](images/image3.png)


4. Correlation Heatmap & Multicollinearity Filtering

![alt text](images/image-2.png)

Computed the pairwise Pearson correlation matrix and removed highly correlated features (\(r > 0.92\)), reducing the dataset from 31 features down to 22 predictors (23 columns total including diagnosis).

# Pipeline & Methodology

1. Data Cleaning & Encoding:
	• Dropped the non-predictive id column.
	• Encoded the target column diagnosis (M \(\rightarrow \) 1, B \(\rightarrow \) 0).

2. Multicollinearity Reduction (Feature Selection):
	• Filtered out redundant predictors with correlation \(>0.92\), retaining 22 independent features.

3. Train / Test Split & Scaling:
	• Split data into 80% training (455 samples) and 20% testing (114 samples) (random_state=0).
	• Standardized features using StandardScaler fit strictly on the training set.

4. Model Training & Hyperparameter Tuning:
	• Tuned hyperparameters via GridSearchCV for SVM, Decision Tree, and Gradient Boosting, and evaluated 7 models using accuracy, confusion matrices, precision/recall/F1-score, and ROC-AUC curves.

5. Model Serialization:
	• Exported the top-performing tuned Support Vector Classifier (SVC(C=15, gamma=0.01, probability=True)) to brest_cancer.pkl.

Model Benchmark Results (Test Set)


Rank	Model	Test Accuracy
1
	Support Vector Machine (SVM)	98.25%
2
	Random Forest Classifier	98.25%
3
	Gradient Boosting Classifier	97.37%
4
	Logistic Regression	96.49%
5
	XGBoost Classifier	96.49%
6
	K-Nearest Neighbors (KNN)	95.61%
7
	Decision Tree Classifier	92.98%


ROC-AUC Curve Comparison

![alt text](images/image4.png)

Best Model Confusion Matrix (Tuned SVM)
![alt text](images/image5.png)

Repository Structure

Show Code
![alt text](images/diagram_(2).svg) 


----------------------------------------------------------------------------------------------------------------------------------------

# Setup & Installation

1. Clone the Repository

bash
git clone <REPOSITORY_URL>
cd <REPO_FOLDER>


2. Create & Activate a Virtual Environment

bash
### Windows (Git Bash)
py -3.11 -m venv .venv
source .venv/Scripts/activate

### macOS / Linux
python3 -m venv .venv
source .venv/bin/activate


3. Install Dependencies

bash
pip install numpy pandas seaborn matplotlib missingno scikit-learn xgboost ipykernel


4. Run the Notebook

Open the .ipynb file in VS Code or JupyterLab, select the .venv Python kernel, and run all cells from top to bottom. (Note: On GitHub, if notebook outputs do not render automatically, view the notebook via nbviewer.org.)