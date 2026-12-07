###This code uses ML techniques to answer a research
# of credit card clients from UCI data-set:
# (default_of_credit_card_clients.xls)
# Do recent repayment behaviours predict default better than credit limit and demographics?
# Client Report Script:
# 0: Setup and Versions
# 1: Data quality Checks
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
# download the default_of_credit_card_clients.xls and put in the same folder as the file. set working directory to that folder
# R Version: 4.3.0 or newer #########################################

#Packages: Versions used in testing
library(tidyverse)

#### USER DEFINED INPUTS ###########################################
data <- 
