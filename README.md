# Credit Card Default: comparing classification models

**Research Question:** Do recent payment behaviours predict next-month default better than credit limit and demographics?
Does a neural network add predictive value over penalised logistic regression?

## Data source:
Predicting next-month default from the UCI *Default of Credit Card Clients* data (Yeh \& Lien, 2009; CC BY 4.0).
Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
(it's uploaded as a xl file)

Kaggle (same dataset but CSV): https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset?resource=download

## How to run:
1. Clone or download the repository and open the project in RStudio. Make sure you set the working directory to the same folder, in case RStudio doesn't set it automatically.
2. Install the packages: `install.packages(c("tidyverse", "MASS", "glmnet", "randomForest", "keras3"))`
Then run `keras.3::installkeras()`, this needs python.
3. Run the project

## Models covered:
Lasso logistic regression (GLM model), LDA, random forest, and an MLP neural network (deep learning) compared on a stratified 70/30 train/test split by test AUC.

## Main Results: Repayment status alone: test AUC 0.736, vs 0.629 for credit limit and demographics
All for models test around AUC 0.769-0.774. It is therefore concluded that neural network adds no meaningful value, so lasso logistic regression is recommended.

