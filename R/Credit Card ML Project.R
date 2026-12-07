###This code uses ML techniques to answer a research
# of credit card clients from UCI data-set:
# (default_of_credit_card_clients.xls)
# Do recent repayment behaviours predict default better than credit limit and demographics?
# Client Report Script:
# 0: Setup and Versions
# 1: Data quality checks
# 2: EDA to decide which types of analysis are appropriate
# 3: Train/test split
# 4: Logistic Regression
# 5: LDA/QDA?
# 6: TBA
# 7: TBA (need 3-4 models) Did KNN last time
# 8: Comparison and results

#####################################################################
# 0: SETUP AND VERSIONS
#####################################################################
# download the UCI_Credit_Card.csv and put in the same folder as the file. set working directory to that folder
# R Version: 4.3.0 or newer #########################################

#Packages: Versions used in testing
library(tidyverse)

#### USER DEFINED INPUTS ###########################################
data_raw <- read.csv("data/UCI_Credit_Card.csv", header=TRUE, stringsAsFactors = FALSE)
n.rows.exp <- 30000 #expected number of rows in the data-set
n.cols.exp <- 25 #expected number of columns in the data-set
age_range = c(18, 100)
sd_limit <- 3

####################################################################
### 1. DATA VALIDATION
####################################################################
# Aim: Validate the data. Confirm that the data is 30000 rows x 25 columns, no missing values
# No missing/impossible values, and variables are the right type. Count duplicates
# Analysing the output: Every check should show 0's except the duplicate count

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
  sum(rowSums(data_raw[, paste0("bill_amt", 1:6)] < 0) > 0), "\n")

# Outliers in hours_training: Flag values more than 3 sd from the mean
for (v in c("limit_bal", "age", "bill_amt1", "pay_amt1")) {
  z <- scale(data_raw[[v]])
  cat(v, "beyond", sd_limit, "SD: ", sum(abs(z) > sd_limit), "\n")
}

####################################################################################################################
# 2. Exploratory Data Analysis (EDA)
####################################################################################################################
#Aim: