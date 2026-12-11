###This code compares classification models for predicting next-month credit card default
# from the UCI data-set:
# (UCI_Credit_Card.csv)
# Research Q: Do recent repayment behaviours predict default better than credit limit and demographics?
# Does a neural network add predictive value over penalised logistic regression?
# Client Report Script:
# 0: Setup and Versions
# 1: Data quality checks
# 2: Clean the data and EDA to decide which types of analysis are appropriate
# 3: Train/test split
# 4: Logistic Regression
# 5: LDA
# 6: Random Forest
# 7: MLP Neural Network
# 8: Comparison and results

#######################################################################
# 0: SETUP AND VERSIONS
#######################################################################
# download the credit card ml_project and put in the same folder as the file. set working directory to that folder
#Put UCI_Credit_Card.csv in the data/ folder
# R Version: 4.3.0 or newer #########################################
#Packages: Versions used in testing
library(MASS) #LDA: Version 7.3-66
library(tidyverse) #version 2.0.0
library(randomForest) #Random Forest: Version 4.7-1.2
library(keras3) #Neural Networks: Version 1.5.1
library(glmnet) # penalised logistic regression: Version 5.2

#### USER DEFINED INPUTS ###########################################
data_raw <- read.csv("data/UCI_Credit_Card.csv", header=TRUE, stringsAsFactors = FALSE)
n.rows.exp <- 30000 #expected number of rows in the data-set
n.cols.exp <- 25 #expected number of columns in the data-set
age_range = c(18, 100) #plausible adult ages; anything outside stops the code
sd_limit <- 3 #SDs which are used to flag outliers
cutoff <- 0.5 #predicted probability above which a client is classified as default
seed <- 2000 #random seed, so the split and results can be reproduced
train_frac <- 0.7 #fraction of clients used in the training data to fit models. Rest is used to test

####################################################################
### 1. DATA VALIDATION
####################################################################
# Aim: Validate the data. Confirm that the data is 30000 rows x 25 columns, no missing values
# No missing/impossible values, and variables are the right type. Count duplicates
# Analysing the output: Missing values 0, 35 duplicates, and undocumented codes expected in education, marriage and pay_1

#Fix the names
names(data_raw) <- tolower(names(data_raw))
names(data_raw)[names(data_raw) == "default.payment.next.month"] <- "default"
names(data_raw)[names(data_raw) == "pay_0"] <- "pay_1"

cat("Dataset Dimensions:", nrow(data_raw), "rows x", ncol(data_raw), "cols\n") #Checking the size of the data
stopifnot(nrow(data_raw) == n.rows.exp, ncol(data_raw) == n.cols.exp) #stops the script if the size is not as expected

cat("\n---Missing values per column---\n") #Missing values - counting per columns
print(colSums(is.na(data_raw)))

cat("\n---Duplicate rows (ignores ID)---\n") #Counting duplicate rows
print(sum(duplicated(data_raw[, names(data_raw) != "id"])))
stopifnot(!anyDuplicated(data_raw$id))

# Print the categories present in each categorical variable
cat("\n---Codes present in each categorical variable---\n")
for (v in c("sex", "education", "marriage", "pay_1", "pay_6", "default")) {
  cat(v, ":\n"); print(table(data_raw[[v]], useNA = "ifany")) # displays any missing values as their own row
}
stopifnot(all(data_raw$default %in% 0:1), all(data_raw$sex %in% 1:2))

#Check variable types: everything should be numeric
cat("\n---Column types---\n")
print(sapply(data_raw, class))
stopifnot(all(sapply(data_raw, is.numeric)))

#check the ranges for numerical variables to make sure its realistic
cat("\n---Summary of numeric variables---\n")
print(summary(data_raw[, c("limit_bal", "age", "bill_amt1", "pay_amt1")]))
stopifnot(all(data_raw$age >= age_range[1] & data_raw$age <= age_range[2]),
          all(data_raw$limit_bal > 0),
          all(data_raw[, paste0("pay_amt", 1:6)] >= 0))

cat("\nRows with a negative bill in any month:",
  sum(rowSums(data_raw[, paste0("bill_amt", 1:6)] < 0) > 0), "\n") #check for negative bill

# Outliers: Flag values more than 3 sd from the mean
for (v in c("limit_bal", "age", "bill_amt1", "pay_amt1")) {
  z <- scale(data_raw[[v]])
  cat(v, "beyond", sd_limit, "SD: ", sum(abs(z) > sd_limit), "\n")
}

####################################################################################################################
# 2. Clean the data and Exploratory Data Analysis (EDA)
####################################################################################################################
#Aim: Clean the data, then see which predictors relate to default and how the variables
# are distributed, in order to decide which models and metrics are appropriate.
# Method: Using class balance and baseline, default rate by repayment status and demographics
# credit limit, skewness of money variables, correlation between bills
# Looking for predictors whose default rate differs between groups

#2a: Cleaning up the data, due to 35 duplicates and undocumented codes 
n_dup <- sum(duplicated(data_raw[, names(data_raw) != "id"]))
dat <- data_raw[!duplicated(data_raw[, names(data_raw) != "id"]), ] #remove duplicated customers
dat <- dat%>%
  mutate(
    education = ifelse(education %in% c(0,5,6), 4, education), #undocumented code, "other"
    marriage = ifelse(marriage == 0, 3, marriage) #undocumented code, "other"
  ) %>%
  dplyr::select(-id)

#2b: Converting variables to the correct statistical type
dat <- dat %>% 
  mutate(
    sex = factor(sex, levels = 1:2, labels = c("male", "female")),
    education = factor(education, levels = 1:4, labels = c("graduate", "university", "high_school", "other")),
    marriage = factor(marriage, levels = 1:3, labels = c("married","single", "other")),
    default = factor(default, levels = 0:1, labels = c("no", "yes")) #no is reference level
  )

#This categorises versions of repayment status. 3+ months late are pooled into 3
for (k in 1:6) {
  dat[[paste0("pay_", k, "_f")]] <- factor(pmin(dat[[paste0("pay_", k)]], 3))
}

#Ensure that our codes are what we expect to see:
cat("\n---After cleaning---\n")
cat("Rows", nrow(dat), "Columns", ncol(dat), "\n")
print(table(dat$education)); print(table(dat$marriage))
stopifnot(nrow(dat) == n.rows.exp - n_dup,
          sum(is.na(dat)) ==0, #NA here means a code was missed
          sum(duplicated(dat)) == 0)
stopifnot(is.factor(dat$default), is.factor(dat$sex), is.factor(dat$education), is.factor(dat$marriage))

# 2C: EDA now that we have cleaned up the data.
#Class balance, in order to decide evaluation metrics

dir.create("plots", showWarnings = FALSE)
dir.create("outputs", showWarnings = FALSE)

cat("\n---Class balance---\n")
print(round(prop.table(table(dat$default)), 3))
ggplot(dat, aes(default, fill = default)) + 
  geom_bar(show.legend = FALSE) +
         labs(x = "Default next month", y = "Customers")

#Default rate by most recent repayment status
cat("\n---Default rate by pay_1---\n") 
rate_pay1 <- dat %>%
  group_by(pay_1) %>%
  summarise(n = n(), default_rate = round(mean(default == "yes"), 3))
print(rate_pay1)
p_pay1 <- ggplot(rate_pay1, aes(factor(pay_1), default_rate)) +
  geom_col(fill = "blue") + 
  geom_hline(yintercept = mean(dat$default =="yes"), linetype = 2) +
  labs(x = "Repayment status, most recent month (pay_1)", y = "Default rate",
       caption = "Note: Dashed line = overall default rate")
print(p_pay1)
ggsave("plots/default_by_pay1.png", p_pay1, width = 7, height = 4.5, dpi = 200)

#Default rate by demographics (education and sex)
#Baseline model and bias discussion
for (v in c("sex", "education", "marriage")) {
  cat("\n---Default rate by", v, "---\n")
  print(dat %>%
          group_by(.data[[v]]) %>%
          summarise(n = n(), default_rate = round(mean(default =="yes"), 3))) 
}

group <- dat %>%
  group_by(education, sex) %>%
  summarise(default_rate = mean(default == "yes"), .groups = "drop")
ggplot(group, aes(education, default_rate, fill = sex)) + 
  geom_col(position = "dodge") + 
  labs(x = NULL, y = "Default rate")

#Credit limit by outcome
cat("\n---Median credit limit by outcome ---\n")
print(dat %>% group_by(default) %>% summarise(median_limit = median(limit_bal)))
p_limit <- ggplot(dat, aes(default, limit_bal, fill = default)) + 
  geom_boxplot(show.legend = FALSE) +
  scale_y_log10() + #We get a lot of outliers if we don't use log scale due to clients with high credit limits, so log scale to make more symmetric
  labs(x = "Default next month", y = "Credit limit (NT$, log scale)")
ggsave("plots/limit_boxplot.png", p_limit, width = 6, height = 4.5, dpi = 200)

#From the box plot, we can see that the data is heavily right-skewed
#Checking skewness of money variables so we can scale data accordingly for LDA and neural network
skew <- function(x) mean((x - mean(x))^3) / sd(x)^3 # 0 = symmetric, > 0 = long right tail
slog <- function(x) sign(x) * log1p(abs(x)) #signed log: log(1+|x|) keeping the sign, so negative bills are fine
money <- c("limit_bal", paste0("bill_amt", 1:6), paste0("pay_amt", 1:6))

cat("\n---Skewness of money variables---\n")
print(round(sapply(dat[money], skew), 2))
cat("\n---Skewness after signed log---\n")
print(round(sapply(dat[money], function(x) skew(slog(x))), 2))

ggplot(dat, aes(bill_amt1)) +
  geom_histogram(bins = 60, fill = "grey") +
  labs(x = "Most recent bill (NT$)", y = "Customers")

#Correlation between the six bill amounts
cat("\n---Correlation between bill amounts ---\n")
bill_cor <- cor(dat[paste0("bill_amt", 1:6)])
print(round(bill_cor, 2))
cdf <- as.data.frame(as.table(bill_cor))
p_corr <- ggplot(cdf, aes(Var1, Var2, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = round(Freq, 2)), size = 3) +
  scale_fill_gradient(low = "white", high = "red", limits = c(0.75,1)) + #everything is between 0.8-1 so for better colour disparities
  labs(x = "", y = "", fill = "r")

print(p_corr)
ggsave("plots/bill_correlation.png", p_corr, width = 5.5, height = 4.5, dpi = 200)

#Decisions from the EDA:
# - ~22% default: Meaning ~78% of customers don't default. Don't use accuracy to compare models, use ROC-AUC
# - Default rate is not linear in pay_1, so use categorical pay_k_f in logistic regression
# - Money variables are strongly right-skewed, signed-log and standardize for LDA and the neural network
# - Bill amounts are highly correlated, use a ridge/lasso penalty in the logistic regression

###########################################################
# 3: Train/test split
###########################################################p
#Aim: Split the data into training (70%) and test (30%) sets, using hold-out test set
# Estimating how well each model predicts clients it hasnt seen.
# 70% of the clients train the model (training set) and 30% is held back as a test set used once at the end.
# Split is stratified, (70% of defaulters and 70% of non-defaulters) so that both sets
# keep the 22% default rate

set.seed(seed)
idx_yes <- which(dat$default== "yes") 
idx_no <- which(dat$default== "no") 
train_idx <- c(sample(idx_yes, round(train_frac * length(idx_yes))), #take 70% of defaulters
               sample(idx_no, round(train_frac * length(idx_no)))) #take 70% of non-defaulters

train <- dat[train_idx, ] #training set
test <- dat[-train_idx, ] #test set

cat("\n---Split sizes---\n")
cat("Training rows:", nrow(train), "Test rows:", nrow(test), "\n")
cat("\n--- Default rate in each set---\n")
print(round(c(train = mean(train$default =="yes"),
            test = mean(test$default =="yes")), 3))
stopifnot(nrow(train) +nrow(test) == nrow(dat),
          !anyDuplicated (train_idx))

#baseline on the test set. model should beat this to be useful
baseline_acc <- mean(test$default == "no")
cat("\nBaseline accuracy (always predict 'no'):", round(baseline_acc, 3), "\n")

slog_vars <- c("limit_bal", paste0("pay_amt", 1:6))
prep <- function(d) { d[slog_vars] <- lapply(d[slog_vars], slog); d }

predictors <- c("limit_bal", "sex", "education", "marriage", "age",
                paste0("pay_", 1:6, "_f"), paste0("bill_amt", 1:6), paste0("pay_amt", 1:6))
form <- reformulate(predictors, response = "default") 

X_train <- model.matrix(form, prep(train))[, -1] 
X_test <- model.matrix(form, prep(test))[, -1]

mu <- colMeans(X_train)
sdv <- apply(X_train, 2, sd)
stopifnot(all(sdv > 0)) #every column varies in training
X_train <- scale(X_train, center = mu, scale = sdv)
X_test <- scale(X_test, center = mu, scale = sdv) #test uses TRAINING mean/SD

y_train <- as.integer(train$default == "yes")
y_test <- as.integer(test$default == "yes")

cat("\n---Model matrix---\n")
cat("X_train:", dim(X_train), "X_test:", dim(X_test), "\n")
stopifnot(ncol(X_train) == ncol(X_test))
    
#auc.fun(): area under roc curve
#prob = predicted probability of "yes" for each test client
#truth = actual outcomes
#AUC = probability a random defaulter is ranked above a random non-defaulter
auc_fun <- function(prob, truth) {
  r <- rank(prob) #rank of each prediction
  n1 <- sum(truth == "yes"); n0 <- sum(truth =="no") #numbers of defaulters / non-defaulters
  (sum(r[truth == "yes"]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

#Points on the ROC curve (true-positive rate vs false-positive)
roc_df <- function(prob, truth, model) { #model = label
  th <- sort(unique(c(0, prob, 1)), decreasing = TRUE)
  data.frame(FPR = sapply(th, function(t) mean(prob[truth == "no"] >= t)),
             TPR = sapply(th, function(t) mean(prob[truth == "yes"] >= t)),
             Model = model)
}
# Confusion matrix
# pred = predicted class "yes" or "no" for each client
# prob/truth same
# confusion matrix puts predictions in rows and actual outcomes in columns
# diagonal holds correct classifications
evaluate <- function(pred, prob, truth, name) {
  pred <- factor(pred, levels = c("no", "yes"))
  cm <- table(Predicted = pred, Actual = truth)
  cat("\n===", name, "- confusion matrix (test set) ===\n"); print(cm)
  data.frame(Model = name,
             Accuracy = sum(diag(cm)) / sum(cm), #amount of clients classified correctly
             Sensitivity = cm["yes", "yes"] / sum(cm[, "yes"]), #amount of actual defaulters correctly identified
             Specificity = cm["no",  "no"]  / sum(cm[, "no"]),  #number of non-defualters correctly identified
             AUC = auc_fun(prob, truth)) #auc_fun()
}

base_prob <- rep(0, nrow(test))
base_pred <- rep("no", nrow(test))
results <- evaluate(base_pred, base_prob, test$default, "Baseline (always 'no')")
print(results)

##########################################################
# 4. LOGISTIC REGRESSION
##########################################################
# Aim: Answer the main research question with nested logistic models
# does repayment behaviour add predictive power beyond credit limit and demographics?
# (b) Fit a lasso-penalised logistic regression (handles correlated bill amounts)
# for the model comparison.
# Analysing the output: likelihood-ratio test p-values (small = the added group helps),
# test AUC of each model (higher = better ranking of defaulters), lasso test metrics.

d_train <- prep(train)
d_test <- prep(test)

demog <- c("sex", "education", "marriage", "age")
rep_f <- paste0("pay_", 1:6, "_f")
money <- c(paste0("bill_amt", 1:6), paste0("pay_amt", 1:6))

m_demog <- glm(reformulate(demog, "default"), data = d_train, family = binomial)
m_limit <- glm(reformulate(c(demog, "limit_bal"), "default"), data = d_train, family = binomial)
m_rep <- glm(reformulate(c(demog, "limit_bal", rep_f), "default"), data = d_train, family = binomial)
m_full <- glm(reformulate(c(demog, "limit_bal", rep_f, money), "default"), data = d_train, family = binomial)
m_rep_only <- glm(reformulate(rep_f, "default"), data = d_train, family = binomial)

#Likelihood-ratio (deviance) tests: does each added group significantly improve the fit?
cat("\n---Likelihood-ratio tests (training set) ---\n") 
print(anova(m_demog, m_limit, m_rep, m_full, test = "Chisq"))

nested <- list("Demographics" = m_demog,
               "Demographics + limit" = m_limit,
               "Repayment status only" = m_rep_only,
               "Demographics + limit + repayment" = m_rep,
               "Full (+ bills and payments)" = m_full)
nested_auc <- sapply(nested, function(m) #test-set AUC of each nested model
  auc_fun(predict(m, newdata = d_test, type = "response"), test$default))
cat("\n---Test AUC of nested models---\n")
print(round(nested_auc, 3))
print(round(sapply(nested, AIC), 0)) #lower AIC = better fit for its complexity

nested_tab <- data.frame(Model = names(nested), ##Saving the tables to knit in the report
                         Test_AUC = round(nested_auc, 3),
                         AIC = round(sapply(nested, AIC), 0))
saveRDS(nested_tab, "outputs/nested_models.rds")

cat("\n--- Odds ratios for pay_1 (repayment model)---\n")
or <- exp(coef(m_rep)) #odds ratios relative to pay_1 = -2
print(round(or[grep("pay_1_f", names(or))], 2))

set.seed(seed)
cv_lasso <- cv.glmnet(X_train, y_train, family = "binomial", alpha = 1,
                      type.measure = "auc", nfolds = 10)
png("plots/lasso_cv.png", width = 1400, height = 1000, res = 200)
plot(cv_lasso)
dev.off()

cat("\nChosen lambda (max CV AUC):", signif(cv_lasso$lambda.min, 3),
    " CV AUC:", round(max(cv_lasso$cvm), 3), "\n")

lasso_coef <- coef(cv_lasso, s = "lambda.min") # coefficients at chosen lambda
cat("Non-zero coefficients:", sum(lasso_coef[-1] != 0), "of", nrow(lasso_coef) -1, "\n")
cat("Dropped by the lasso:", rownames(lasso_coef)[-1][lasso_coef[-1] == 0], "\n")
    
lasso_prob <- as.numeric(predict(cv_lasso, X_test, s = "lambda.min", type = "response"))
lasso_pred <- ifelse(lasso_prob > cutoff, "yes", "no")
results <- rbind(results, evaluate(lasso_pred, lasso_prob, test$default, "Lasso logistic"))
print(results)

########################################################################
# 5. LDA 
########################################################################
#Aim: Fit LDA as a alternative to logistic regression
#Check whether discriminant analysis predicts better than logistic regression.
# LDA assumes normal predictors within each group with the same covariance matrix

#assumption checks on the training set
num_cols <- c("limit_bal", "age", paste0("bill_amt", 1:6), paste0("pay_amt", 1:6))

#Equal covariance, comparing each variable spread in two groups
sd_by_class <- sapply(c("no", "yes"), function(g)
  apply(X_train[train$default == g, num_cols], 2, sd))
cat("\n---SD ratio (default / no default), standardised inputs---\n")
print(round(sd_by_class[, "yes"] / sd_by_class[, "no"], 2))

cat("\n---Within class skewness (non-defaulters)---\n") #skewness within the class. 0 is symmetric similar to a normal distribution
print(round(apply(X_train[train$default == "no", num_cols], 2, skew), 2))

lda_fit <- lda(x = X_train, grouping = train$default) #fit LDA on standardised training inputs
cat("\n---LDA prior probabilities---\n")
print(round(lda_fit$prior, 3)) #priors = class proportions in the training set

cat("\n---Largest LD1 coefficients (standardised inputs)---\n") 
ld1 <- lda_fit$scaling[, 1]
print(round(ld1[order(abs(ld1), decreasing = TRUE)][1:10], 3))

lda_prob <- predict(lda_fit, X_test)$posterior[, "yes"]
lda_pred <- ifelse(lda_prob > cutoff, "yes", "no")
results <- rbind(results, evaluate(lda_pred, lda_prob, test$default, "LDA"))
print(results)

########################################################################
# 6. Random Forest
########################################################################
# Aim: Check whether a flexible non-linear method predicts better
# Random forest grows many classification trees, each on a bootstrap sample of the training clients,
# mtry random predictors per split, and mtry tuned by OOB AUC

rf_vars <- c("limit_bal", "sex", "education", "marriage", "age", 
             paste0("pay_", 1:6), paste0("bill_amt", 1:6), paste0("pay_amt", 1:6))
rf_form <- reformulate(rf_vars, response = "default") # default ~ all 23 predictors

#choosing mtry by OOB AUC, each tree is tested on the training clients left out of the bootstrap sample
# so no separate validation set is needed
mtry_grid <- c(2, 4, 8)
oob_auc <- sapply(mtry_grid, function(m) {
  set.seed(seed)
  f <- randomForest(rf_form, data = train, ntree = 200, mtry = m)
  auc_fun(f$votes[, "yes"], train$default) #votes = OOB predicted probabilities
})
cat("\n---OOB AUC by mtry (training set)---\n")
print(data.frame(mtry = mtry_grid, OOB_AUC = round(oob_auc, 3)))
mtry_best <- mtry_grid[which.max(oob_auc)] 
cat("Chosen mtry:", mtry_best, "\n")

set.seed(seed) # final forest with the chosen mtry
rf_fit <- randomForest(rf_form, data = train, ntree = 500, mtry = mtry_best, importance = TRUE)
print(rf_fit) 
png("plots/rf_error.png", width = 1400, height = 1000, res = 200)
plot(rf_fit, main = "Random forest: OOB error vs number of trees") #lines begin to flatten about 100 trees
legend("right", legend = c("Overall", "No default", "Default"),
       col = 1:3, lty = 1:3, bty = "n")
dev.off()

#Variable importance: mean decrease in accuracy when each predictor is randomly permuted
cat("\n---Top 10 variables by importance (mean decrease in accuracy---\n")
imp <- importance(rf_fit, type = 1)
print(round(imp[order(imp[, 1], decreasing = TRUE), , drop = FALSE][1:10, , drop = FALSE], 1))
png("plots/rf_importance.png", width = 1400, height = 1000, res = 200)
varImpPlot(rf_fit, type = 1, n.var = 10, main = "Random forest: variable importance")
dev.off()

rf_prob <- predict(rf_fit, newdata = test, type = "prob")[, "yes"] # share of trees which vote default
rf_pred <- ifelse(rf_prob > cutoff, "yes", "no") #class usign cutoff
results <- rbind(results, evaluate(rf_pred, rf_prob, test$default, "Random forest"))
print(results)

########################################################################
# 7. MLP Neural Network
########################################################################
#Aim: Fit the required deep learning mode, and check whether its extra flexibility improves
# on the linear models and the random forest.
# Dropout and early stopping on validation AUC to minimise overfitting.
set_random_seed(seed)

#shuffling the training rows
perm <- sample(nrow(X_train)) 
X_tr_mlp <- X_train[perm, ]
y_tr_mlp <- y_train[perm]

mlp <- keras_model_sequential(input_shape = ncol(X_train)) %>% #48 inputs: 16 --> 16 --> 1 with dropout after each hidden layer
  layer_dense(units = 16, activation = "relu") %>%
  layer_dropout(rate = 0.3) %>%
  layer_dense(units = 16, activation = "relu") %>%
  layer_dropout(rate = 0.3) %>%
  layer_dense(units = 1, activation = "sigmoid") #output is probability of default
summary(mlp) 

mlp %>% compile(optimizer = optimizer_rmsprop(),
              loss = "binary_crossentropy",
              metrics = list(metric_auc(name = "auc"))) 

history <- mlp %>% fit( #Fitting holding back on 20% of training set for early stopping
  X_tr_mlp, y_tr_mlp,
  epochs = 50, batch_size = 256, validation_split = 0.2, verbose = 0,
  callbacks = list(callback_early_stopping(monitor = "val_auc", mode = "max",
                                           patience = 5, restore_best_weights = TRUE)))
p_hist <- plot(history) #Loss and AUC for training vs validation
print(p_hist)
ggsave("plots/mlp_history.png", p_hist, width = 7, height = 4.5, dpi = 200)  
cat("\nEpochs run: ", length(history$metrics$loss),
    "Best validation AUC:", round(max(history$metrics$val_auc), 3), "\n")

mlp_prob <- as.numeric(predict(mlp, X_test, verbose = 0)) #predict using proabbility of default
mlp_pred <- ifelse(mlp_prob > cutoff, "yes", "no") #class using cutoff
results <- rbind(results, evaluate(mlp_pred, mlp_prob, test$default, "MLP neural network"))
print(results)
########################################################################
# 8. Conclusions and Results
########################################################################
# Aim: Compare all models and draw conclusions
# AUC and thresholds tuned on training set
# Calibration checks to make sure predictions are accurate

# test set comparison at threshold 0.5
cat("\n---Test-set performance, 0.5 threshold ---\n")
print(results %>% mutate(across(where(is.numeric), ~round(.x, 3))))
saveRDS(results, "outputs/results_05.rds")

fits <- results[-1, ] #drop the baseline
cat("Highest test AUC:", fits$Model[which.max(fits$AUC)], "\n")

#ROC curves on the test set
roc_all <- rbind(roc_df(lasso_prob, test$default, "Lasso logistic regression"),
                 roc_df(lda_prob, test$default, "LDA"),
                 roc_df(rf_prob, test$default, "Random forest"),
                 roc_df(mlp_prob, test$default, "MLP"))

p_roc <- ggplot(roc_all, aes(FPR, TPR, colour = Model)) +
  geom_line(linewidth = 0.8) +
  geom_abline(linetype = "dashed") +
  labs(x = "False positive rate (1 - specificity)",
       y = "True positive rate (sensitivity)") +
  theme_minimal()
print(p_roc)
ggsave("plots/roc_curves.png", p_roc, width = 7, height = 5, dpi = 200)

#Calibration on the test set
test_prob <- list("Lasso logistic regression" = lasso_prob, "LDA" = lda_prob,
                  "Random forest" = rf_prob, "MLP" = mlp_prob)
cal_df <- do.call(rbind, lapply(names(test_prob), function(m){
  data.frame(p = test_prob[[m]], y = y_test, Model = m) %>%
    mutate(bin = ntile(p, 10)) %>%
    group_by(Model, bin) %>%
    summarise(pred = mean(p), obs = mean(y), .groups = "drop")
}))

cat("\n---Calibration by decile (test set)---\n")
print(cal_df %>% mutate(across(c(pred, obs), ~ round(.x, 3))), n = 40)

p_cal <- ggplot(cal_df, aes(pred, obs, colour = Model)) +
  geom_abline(linetype = "dashed") + 
  geom_point(size = 1.8) +
  geom_line(linewidth = 0.6) +
  facet_wrap(~ Model) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(title = "Test-set calibration by probability decile",
       x = "Mean predicted probability", y = "Observed default rate") +
  theme_minimal() +
  theme(legend.position = "none")
print(p_cal)
ggsave("plots/calibration.png", p_cal, width = 7, height = 6, dpi = 200)
saveRDS(cal_df, "outputs/calibration.rds")

#Conclusions:
# 1. Repayment status alone (test AUC 0.736) predicts default better than credit limit and demographics (0.629).
# Demographics alone have AUC 0.553. All the LR tests have p < 2.2e^-16, and adding repayment status reduced deviance
# by 3149 vs 554 for credit limit.
# Two months late in September gives 10.3x the odds of default vs no consumption
#2. The most recent month (pay_1) dominates every model, as we see the largest odd ratios, and largest LD1 rate (0.626) and RF importance
# 130 vs at most 46 for any other variable.
#3. Model Comparison: Test AUC lasso 0.773, LDA 0.773, RF 0.769, MLP 0.774. 
# Little predictive value from RF and MLP
# 4. Model assumptions: Equal covariance roughly holds (1.00-1.21), but normality doesn't hold
# as bills skew (2.6-3.3 for 0/1 dummies). LDA performs as well as logistic, even with these issues.
# Calibration:  Lasso kept 25 out of 48 coefficients
# 5. At threshold 0.5, all models only catch 34-38% of defaulters, because only 22% end up defaulting.
# A lower cost-based threshold would suit a lender better.
# 6. Logistic regression is recommended, as it is just as accurate as the others
# and interpretable due to its odds ratios, and much simpler than neural network (25 coefficients vs 1073 MLP parameters), and is stable.
# 7. Limitations of the dataset: Only have a single 70/30 split, in one bank
# There are undocumented repayment codes, and MLP results vary slightly between runs.
# Using sex and marital status as predictors has ethical concerns