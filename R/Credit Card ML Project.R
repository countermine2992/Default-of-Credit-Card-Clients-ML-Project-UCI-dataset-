###This code uses ML techniques to answer a research question
# of credit card clients from UCI data-set:
# (UCI_Credit_Card.csv)
# Do recent repayment behaviours predict default better than credit limit and demographics?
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

#####################################################################
# 0: SETUP AND VERSIONS
#####################################################################
# download the credit card ml_project and put in the same folder as the file. set working directory to that folder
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
ggplot(rate_pay1, aes(factor(pay_1), default_rate)) +
  geom_col(fill = "blue") + 
  geom_hline(yintercept = mean(dat$default =="yes"), linetype = 2) +
  labs(x = "Repayment status, most recent month (pay_1)", y = "Default rate",
       caption = "Note: Dashed line = overall default rate")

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
ggplot(dat, aes(default, limit_bal, fill = default)) + 
  geom_boxplot(show.legend = FALSE) +
  scale_y_log10() + #We get a lot of outliers if we don't use log scale due to clients with high credit limits, so log scale to make more symmetric
  labs(x = "Default next month", y = "Credit limit (NT$, log scale)")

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
ggplot(cdf, aes(Var1, Var2, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = round(Freq, 2)), size = 3) +
  scale_fill_gradient(low = "white", high = "red", limits = c(0.75,1)) + #everything is between 0.8-1 so for better colour disparities
  labs(x = "", y = "", fill = "r")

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

#---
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
               "Full (+ bills and payments" = m_full)
nested_auc <- sapply(nested, function(m)
  auc_fun(predict(m, newdata = d_test, type = "response"), test$default))
cat("\n---Test AUC of nested models---\n")
print(round(nested_auc, 3))
print(round(sapply(nested, AIC), 0))

cat("\n--- Odds ratios for pay_1 (repayment model)---\n")
or <- exp(coef(m_rep))
print(round(or[grep("pay_1_f", names(or))], 2))

set.seed(seed)
cv_lasso <- cv.glmnet(X_train, y_train, family = "binomial", alpha = 1,
                      type.measure = "auc", nfolds = 10)
plot(cv_lasso)
cat("\nChosen lambda (max CV AUC):", signif(cv_lasso$lambda.min, 3),
    " CV AUC:", round(max(cv_lasso$cvm), 3), "\n")

lasso_coef <- coef(cv_lasso, s = "lambda.min")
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

#Assumption checks (training set only)
num_cols <- c("limit_bal", "age", paste0("bill_amt", 1:6), paste0("pay_amt", 1:6))

#Equal covariance
sd_by_class <- sapply(c("no", "yes"), function(g)
  apply(X_train[train$default == g, num_cols], 2, sd))
cat("\n---SD ratio (default / no default), standardised inputs---\n")
print(round(sd_by_class[, "yes"] / sd_by_class[, "no"], 2))

cat("\n---Within class skewness (non-defaulters---\n")
print(round(apply(X_train[train$default == "no", num_cols], 2, skew), 2))

lda_fit <- lda(x = X_train, grouping = train$default)
cat("\n---LDA prior probabilities---\n")
print(round(lda_fit$prior, 3))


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


########################################################################
# 7. MLP Neural Network
########################################################################

########################################################################
# 8. Conclusions and Results
########################################################################
