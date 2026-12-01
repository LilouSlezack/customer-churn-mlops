#cd "/mnt/c/Users/dekon/OneDrive/Bureau/inge3/Gestion de projet IA/customer-churn-mlops"
#source ~/.venvs/mlflow-env/bin/activate

import mlflow

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000") 
mlflow.set_experiment("Telco_Customer_Churn_Optuna") 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


tele = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
tele.head()
tele.info()
tele= tele.drop(columns='customerID')
