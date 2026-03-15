##!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Apr 20 17:11:16 2025

@author: dommal
"""
# ---------------------------import data ----------------------------------------
import pandas as pd
import os
import numpy as np
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt

# Navigate to the T-conn folder
os.chdir('/home/dommal/T-conn')  # For WSL Linux path

# Load the Excel file
df = pd.read_excel("DM Summary.xlsx", sheet_name="all", nrows=107)

# Step 1: Get all column labels
all_cols = df.columns

# Step 2: Delete columns N to X and AF to the end
cols_nx = all_cols[13:24]
cols_af_end = all_cols[31:]
cols_to_drop = cols_nx.tolist() + cols_af_end.tolist()

# Step 3: Drop them
df = df.drop(columns=cols_to_drop)

fm90NS = 11.52  # MPa
fm90EW=5.14 #MPa
#df = df[df["Max Load [N]"] <= 9000]  # Filter out outliers
df["t^2"] = df["t [mm]"] ** 2
df["density^2"] = df["Density [kg/m^3]"] ** 2
#%%-------------------------EDGE BEARING - NS -------------------------------
#df = df.drop(index=85) # missing data?
#%
# Function to calculate F_NS for a given alpha
def calculate_f_ns(alpha, df): # this is to find the best fitting L value 
    # Calculate L
    df["L"] = alpha * df["D [mm]"]

    # Calculate F_NS
    df["F_NS"] = (
        fm90NS * df["L"] * df["t [mm]"] * df["h"] * df["Ri"]
        / ((df["R (centreline)"] / np.pi) * (df["R (centreline)"] - df["Ri"] - df["h"]))
    )
    
    
    # Calculate R² for the total (all data)
    y_true_total = df["Max Load [N]"]
    y_pred_total = df["F_NS"]
    r2_total = r2_score(y_true_total, y_pred_total)

    return r2_total

# Range of alpha values to test
alpha_values = np.linspace(2, 4, 100)  # Test alpha from 2 to 4 with 100 steps

# Find the best alpha
best_r2 = -np.inf
best_alpha = None

for alpha in alpha_values:
    r2 = calculate_f_ns(alpha, df)
    if r2 > best_r2:
        best_r2 = r2
        best_alpha = alpha

# Output the best alpha and its R² value
print(f"Best alpha: {best_alpha}")
print(f"Maximum R² for total: {best_r2}")
#%

from sklearn.metrics import r2_score
df["L"] = best_alpha * df["D [mm]"]
df["F_NS"] = fm90NS * df["L"] * df["t [mm]"] * df["h"] * df["Ri"] / ((df["R (centreline)"] / np.pi) * (df["R (centreline)"] - df["Ri"] - df["h"]))
     
# Calculate R² for the total (all data)
y_true_total = df["Max Load [N]"]
y_pred_total = df["F_NS"]
ss_total_total = np.sum((y_true_total - np.mean(y_true_total))**2)
ss_residual_total = np.sum((y_true_total - y_pred_total)**2)
r2_total = 1 - (ss_residual_total / ss_total_total)

# Calculate R² for bolt dia = 8
df_dia_8 = df[df["bolt dia rounded"] == 8]
y_true_8 = df_dia_8["Max Load [N]"]
y_pred_8 = df_dia_8["F_NS"]
r2_8 = r2_score(y_true_8, y_pred_8)

# Calculate R² for bolt dia = 12
df_dia_12 = df[df["bolt dia rounded"] == 12]
y_true_12 = df_dia_12["Max Load [N]"]
y_pred_12 = df_dia_12["F_NS"]
r2_12 = r2_score(y_true_12, y_pred_12)

# Output the R² values for the total, dia = 8, and dia = 12
print(f"R² for the total (all data): {r2_total}")
print(f"R² for bolt dia = 8: {r2_8}")
print(f"R² for bolt dia = 12: {r2_12}")
#%
# Create the scatter plot with color-coded points based on 'bolt dia rounded'
plt.figure(figsize=(4, 3.5))

# First, add the grid
plt.grid(True, zorder=0)

# Then, plot the scatter plot
sns.scatterplot(x=df["F_NS"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)

# Add the line from (0, 0) to (12000, 12000)
plt.plot([0, 11000], [0, 11000], color='gray', linestyle='--', label="Line: y=x", zorder=1)

# Add labels and title
plt.xlabel(r"$F_{\text{pred,NS}}$ [N]")
plt.ylabel(r"$F_{\text{max}}$ [N]")
plt.title(r"NS")

# Modify legend labels manually
handles, labels = plt.gca().get_legend_handles_labels()

# Update the label for bolt dia 8 and 12
labels = [label.replace("8", "8 mm bolt").replace("12", "12 mm bolt") for label in labels]

# Set the new legend labels
plt.legend(handles, labels)
plt.xlim(0, 11900)  
plt.ylim(0, 11900)  
# Adjust layout
plt.tight_layout()

# Show the plot
plt.show()

#%%-------------------------EDGE BEARING - EW -------------------------------

# Function to calculate F_EW for a given alpha
def calculate_f_ew(alpha, df): # this is to find the best fitting L value 
    # Calculate L
    df["L"] = alpha * df["D [mm]"]

    # Calculate F_NS
    df["F_EW"] = (
        fm90EW * df["L"] * df["t [mm]"] * df["h"] * df["Ro"]
        / (df["R (centreline)"] * (1/np.pi - 0.5) * (-df["R (centreline)"] + df["Ro"] + df["h"])-0.5*df["Ro"])
    )
    
    
    # Calculate R² for the total (all data)
    y_true_total = df["Max Load [N]"]
    y_pred_total = df["F_EW"]
    r2_total = r2_score(y_true_total, y_pred_total)

    return r2_total

# Range of alpha values to test
alpha_values = np.linspace(-10, 10, 100)  # Test alpha from 2 to 4 with 100 steps

# Find the best alpha
best_r2 = -np.inf
best_alpha = None

for alpha in alpha_values:
    r2 = calculate_f_ew(alpha, df)
    if r2 > best_r2:
        best_r2 = r2
        best_alpha = alpha

# Output the best alpha and its R² value
print(f"Best alpha: {best_alpha}")
print(f"Maximum R² for total: {best_r2}")
#%

from sklearn.metrics import r2_score
df["L"] = best_alpha * df["D [mm]"]
df["F_EW"] =  fm90EW * df["L"] * df["t [mm]"] * df["h"] * df["Ro"] / (df["R (centreline)"] * (1/np.pi - 0.5) * (-df["R (centreline)"] + df["Ro"] + df["h"])-0.5*df["Ro"])
     
# Calculate R² for the total (all data)
y_true_total = df["Max Load [N]"]
y_pred_total = df["F_EW"]
ss_total_total = np.sum((y_true_total - np.mean(y_true_total))**2)
ss_residual_total = np.sum((y_true_total - y_pred_total)**2)
r2_total = 1 - (ss_residual_total / ss_total_total)

# Calculate R² for bolt dia = 8
df_dia_8 = df[df["bolt dia rounded"] == 8]
y_true_8 = df_dia_8["Max Load [N]"]
y_pred_8 = df_dia_8["F_EW"]
r2_8 = r2_score(y_true_8, y_pred_8)

# Calculate R² for bolt dia = 12
df_dia_12 = df[df["bolt dia rounded"] == 12]
y_true_12 = df_dia_12["Max Load [N]"]
y_pred_12 = df_dia_12["F_EW"]
r2_12 = r2_score(y_true_12, y_pred_12)

# Output the R² values for the total, dia = 8, and dia = 12
print(f"R² for the total (all data): {r2_total}")
print(f"R² for bolt dia = 8: {r2_8}")
print(f"R² for bolt dia = 12: {r2_12}")

#df = df[df["F_EW"] < 12500]  # Filter out outliers
#%
# Create the scatter plot with color-coded points based on 'bolt dia rounded'
plt.figure(figsize=(4, 3.5))

# First, add the grid
plt.grid(True, zorder=0)

# Then, plot the scatter plot
sns.scatterplot(x=df["F_EW"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)

# Add the line from (0, 0) to (12000, 12000)
plt.plot([0, 11000], [0, 11000], color='gray', linestyle='--', label="Line: y=x", zorder=1)

# Add labels and title
plt.xlabel(r"$F_{\text{pred,EW}}$ [N]")
plt.ylabel(r"$F_{\text{max}}$ [N]")
plt.title(r"EW")

# Modify legend labels manually
handles, labels = plt.gca().get_legend_handles_labels()

# Update the label for bolt dia 8 and 12
labels = [label.replace("8", "8 mm bolt").replace("12", "12 mm bolt") for label in labels]

# Set the new legend labels
plt.legend(handles, labels, loc="upper left")
plt.xlim(0, 11900)  
plt.ylim(0, 11900)  
# Adjust layout
plt.tight_layout()

# Show the plot
plt.show()

#%%
import statsmodels.api as sm


# Define predictor variables and response variable
Xy = df[["t [mm]", "t^2", "Density [kg/m^3]", "density^2", "Max Load [N]" ]]
Xy = Xy.dropna()  

# LINEAR---------------------------------------------------------------------
#X = Xy[["t [mm]", "Density [kg/m^3]", "density^2" ]]
#X = Xy[["t^2", "Density [kg/m^3]"]]
#X = Xy[["t^2"]]
#y = Xy["Max Load [N]"]

# POWER-------------------------------------------------------------------------
#X = np.log(Xy[["t [mm]", "Density [kg/m^3]"]])
X = np.log(Xy[["t [mm]"]])
y = np.log(Xy[["Max Load [N]"]])
# Add constant term to the predictors for intercept
X = sm.add_constant(X)

# Fit the linear regression model
model = sm.OLS(y, X).fit()
#%
# Get coefficients
print("Coefficients:")
print(model.params)


# Convert back to power law form
a = np.exp(model.params["const"])  # a = e^intercept
#b1, b2 = model.params["t [mm]"], model.params["Density [kg/m^3]"]  # Check column names!
b1 = model.params[["t [mm]"]]  # Check column names!

#print(f"\nPower Law Equation: y = {a:.4f} * X1^{b1:.4f} * X2^{b2:.4f}")
#print(f"\nPower Law Equation: y = {a:.4f} * X1^{b1:.4f}")

# Get adjusted R²
print(f"\nAdjusted R²: {model.rsquared_adj:.4f}")

# Optional: Full summary
# print(model.summary())
#%%--- PLOT BEST REGRESSION MODEL -------------------------------------------
df["F_regr"] = 0.0054* df["t [mm]"]**1.85*df["Density [kg/m^3]"]**1.41


# Create the scatter plot with color-coded points based on 'bolt dia rounded'
plt.figure(figsize=(3.7, 3.3))
plt.grid(True, zorder=0)
sns.scatterplot(x=df["F_regr"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="y=x", zorder=1)
plt.xlabel(r"$F_{\text{pred}}$ [N]")
plt.ylabel(r"$F_{\text{max}}$ [N]")
#plt.title(r"EW")
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm rod").replace("12", "12 mm rod") for label in labels]
plt.legend(handles, labels, loc="upper left")
plt.tight_layout()

#%% ------------------DIMENSIONAL ANALYSIS --------------------------------
df["pi1"]=df["Max Load [N]"]/(df["Density [kg/m^3]"]*9.81*(df["t [mm]"]/1000)**3)
df["pi2"]=df["D [mm]"]/df["t [mm]"]
df["pi3"]=df["bolt dia rounded"]/df["t [mm]"]
#%%
from sklearn.metrics import r2_score
import numpy as np

# Step 1: Drop NaNs in both x and y
df_clean = df[['pi2', 'pi1', 'pi3']].replace([np.inf, -np.inf], np.nan).dropna()

x = df_clean['pi2']
y = df_clean['pi1']

# fit polynomial equation -----------------------------------------------------

coeffs = np.polyfit(x, y, deg=2)
poly_func = np.poly1d(coeffs)

# Step 3: Predict values
y_pred = poly_func(x)

# Step 4: Print the polynomial equation (not the predictions)
print("Fitted polynomial:")
print(poly_func)  # This shows: ax² + bx + c

# Step 5: Compute R²
r2 = r2_score(y, y_pred)
print(f"R² = {r2:.4f}")

# fit linear equation --------------------------------------------------------

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
#
# Step 1: Filter only rows where bolt dia == 12 and clean data
x = df_clean['pi3'].values.reshape(-1, 1)
y = df_clean['pi1']
# Step 3: Fit linear regression
model = LinearRegression()
model.fit(x, y)
y_pred = model.predict(x)

# Step 4: Print the fitted equation
slope = model.coef_[0]
intercept = model.intercept_
print(f"Fitted linear model: y = {slope:.5f} * x + {intercept:.5f}")
r2 = r2_score(y, y_pred)
print(f"R² = {r2:.4f}")
#%%
# plot pi1 vs pi2 ------------------------------------------------------------- 
x = np.linspace(6.5, 16, 300)
#y = 2.3e-6 * x**2 + 2.6e-5 * x + 8.5e-5
y= 3.26e-5*10**9 *x**(1.24)
# pi1 vs pi2
plt.figure(figsize=(3.7, 3.3))
#plt.ylim(0)  # Force y-axis to start at zero
plt.grid(True, zorder=0)
sns.scatterplot(x=df["pi2"], y=df["pi1"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
#plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="Line: y=x", zorder=1)
plt.xlabel(r"$D/t$")
plt.ylabel(r"$F/(\rho g t^3)$")
plt.title(r"$\Pi_1$ vs. $\Pi_2$")
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm bolt").replace("12", "12 mm bolt") for label in labels]
plt.legend(handles, labels, loc="upper left")
plt.tight_layout()

plt.plot(x, y, color='black' )
plt.show()
#%%
# plot pi1 vs pi3 ------------------------------------------------------------- 
x = np.linspace(0.55, 2.1, 300)
y = 0.00037 * x *10**9 + 0.00027*10**9
plt.figure(figsize=(3.7, 3.3))
#plt.ylim(0)  # Force y-axis to start at zero
plt.grid(True, zorder=0)
sns.scatterplot(x=df["pi3"], y=df["pi1"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
#plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="Line: y=x", zorder=1)
plt.xlabel(r"$d/t$")
plt.ylabel(r"$F/(\rho g t^3)$")
plt.title(r"$\Pi_1$ vs. $\Pi_3$")
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm bolt").replace("12", "12 mm bolt") for label in labels]
plt.legend(handles, labels, loc="upper left")
plt.tight_layout()
plt.plot(x, y, color='black' )
plt.show()


#%% DIMENSIONAL ANALYSIS - REGRESSION ON y=pi1, x = [pi2, pi3]-------------------------------------------
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

    ### --- Linear Regression ONE VARIABLE ------------------------------------------------------

df_clean = df[['pi1', 'pi2', 'pi3']].copy()
df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna()
df_clean = df_clean[(df_clean['pi1'] > 0) & (df_clean['pi2'] > 0) & (df_clean['pi3'] > 0)]

X = df_clean[['pi2']]
y = df_clean['pi1']

linear_model = LinearRegression()
linear_model.fit(X, y)
y_pred_linear = linear_model.predict(X)

r2_linear = r2_score(y, y_pred_linear)
print("Linear Regression R²:", r2_linear)

# Coefficients
coeffs = linear_model.coef_
intercept = linear_model.intercept_

print("Fitted linear model:")
print(f"pi1 = {coeffs[0]:.6f} * pi2 + {intercept:.6f}")
print(f"R² = {r2_linear:.4f}")


# Predict in original scale
df_clean = df[['Max Load [N]', 'pi2','Density [kg/m^3]',"t [mm]"]].replace([np.inf, -np.inf], np.nan).dropna()
y_pred_original = (coeffs[0] * df_clean['pi2'] + intercept) *(df_clean["Density [kg/m^3]"]*9.81*df_clean["t [mm]"]**3)
y_true_original = df_clean['Max Load [N]']

# Compute true R² in original scale
from sklearn.metrics import r2_score
r2_true = r2_score(y_true_original, y_pred_original)
print(f"Power Regression R² (original scale): {r2_true:.4f}")

# Print the model
#print(f"Fitted model: pi1 = {a:.6f} * pi2^{alpha:.4f}")
#%%
        # -----------------POLYNOMIAL REGRESSION on pi1 vs pi2-----------------
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# Prepare clean data
df_clean = df[['pi1', 'pi2']].replace([np.inf, -np.inf], np.nan).dropna()
X = df_clean[['pi2']].values
y = df_clean['pi1'].values

# Create polynomial features (degree 2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

# Fit linear regression on transformed features
model = LinearRegression()
model.fit(X_poly, y)
y_pred = model.predict(X_poly)

# Print coefficients
coeffs = model.coef_
intercept = model.intercept_
print("Fitted polynomial model:")
print(f"pi1 = {coeffs[0]:.6f} * pi2 + {coeffs[1]:.6f} * pi2^2 + {intercept:.6f}")

# Predict in original scale
df_clean = df[['Max Load [N]', 'pi2','Density [kg/m^3]',"t [mm]"]].replace([np.inf, -np.inf], np.nan).dropna()
y_pred_original = ((coeffs[0] * df_clean['pi2'] + coeffs[1] * (df_clean['pi2'])**2) +intercept ) *(df_clean["Density [kg/m^3]"]*9.81*df_clean["t [mm]"]**3)
y_true_original = df_clean['Max Load [N]']

# Compute true R² in original scale
from sklearn.metrics import r2_score
r2_true = r2_score(y_true_original, y_pred_original)
print(f"Polinomial Regression R² (original scale): {r2_true:.4f}")
#%%
    ###-------Power Regression TWO VARIABLES ---------------------------------------------------

df_clean = df[['pi1', 'pi2', 'pi3']].copy()
df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna()
df_clean = df_clean[(df_clean['pi1'] > 0) & (df_clean['pi2'] > 0) & (df_clean['pi3'] > 0)]

X_log = np.log(df_clean[['pi2', 'pi3']])
y_log = np.log(df_clean['pi1'])

model = LinearRegression()
model.fit(X_log, y_log)
y_log_pred = model.predict(X_log)

r2 = r2_score(y_log, y_log_pred)
print("Power Regression R² (log-log):", r2)

alpha, beta = model.coef_
ln_a = model.intercept_
a = np.exp(ln_a)

print(f"Fitted model: pi1 = {a:.4f} * pi2^{alpha:.4f} * pi3^{beta:.4f}")

    ###-------Power Regression ONE VARIABLE---------------------------------------------------

df_clean = df[['pi1', 'pi2', 'pi3']].copy()
df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna()
df_clean = df_clean[(df_clean['pi1'] > 0) & (df_clean['pi2'] > 0) & (df_clean['pi3'] > 0)]

# Log-transform
X_log = np.log(df_clean[['pi2']])
y_log = np.log(df_clean['pi1'])

# Fit model
model = LinearRegression()
model.fit(X_log, y_log)
y_log_pred = model.predict(X_log)

# Compute R² in log-log space
r2_log = r2_score(y_log, y_log_pred)
print("Power Regression R² (log-log):", r2_log)

# Convert model back to original scale
alpha = model.coef_[0]
ln_a = model.intercept_
a = np.exp(ln_a)

# Predict in original scale
df_clean = df[['Max Load [N]', 'pi2','Density [kg/m^3]',"t [mm]"]].replace([np.inf, -np.inf], np.nan).dropna()
y_pred_original = a * df_clean['pi2']**alpha *(df_clean["Density [kg/m^3]"]*9.81*df_clean["t [mm]"]**3)
y_true_original = df_clean['Max Load [N]']

# Compute true R² in original scale
from sklearn.metrics import r2_score
r2_true = r2_score(y_true_original, y_pred_original)
print(f"Power Regression R² (original scale): {r2_true:.4f}")

# Print the model
print(f"Fitted model: pi1 = {a:.6f} * pi2^{alpha:.4f}")
#%%
    ### PLOT PRED - MAX - dimensional analysis -------------------------

df['F_pred_DA']=(df["Density [kg/m^3]"]*9.81*df["t [mm]"]**3)*3e-5* (df["D [mm]"]/df["t [mm]"])**1.27

#df['F_pred_DA']=(df["Density [kg/m^3]"]*9.81*df["t [mm]"]**3)*(0.000054 * (df["D [mm]"]/df["t [mm]"]) + 0.000183 *  (df["bolt dia rounded"]/df["t [mm]"]) + -0.000142)

plt.figure(figsize=(3.3, 3.4))
plt.grid(True, zorder=0)
sns.scatterplot(x=df["F_pred_DA"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="y=x", zorder=1)
plt.xlabel(r"$F_{\text{pred}}$ [N]")
plt.ylabel(r"$F_{\text{max}}$ [N]")
plt.xticks(np.arange(0, 10001, 2500))
plt.yticks(np.arange(0, 10001, 2500))
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm rod").replace("12", "12 mm rod") for label in labels]
plt.legend(handles, labels,  loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
plt.tight_layout()    
plt.show()

    ### the plot below explains why it is low R2 when F/pi1 is plotted on y rather than F

df['F_pred_DA']=3.26e-5* (df["D [mm]"]/df["t [mm]"])**1.24

#df['F_pred_DA']=(df["Density [kg/m^3]"]*9.81*df["t [mm]"]**3)*(0.000054 * (df["D [mm]"]/df["t [mm]"]) + 0.000183 *  (df["bolt dia rounded"]/df["t [mm]"]) + -0.000142)

plt.figure(figsize=(3.3, 3.4))
plt.grid(True, zorder=0)
sns.scatterplot(x=df["F_pred_DA"], y=df["pi1"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
plt.plot([0, 0.0015], [0, 0.0015], color='gray', linestyle='--', label="y=x", zorder=1)
plt.xlabel(r"Alpha*pi2^Beta")
plt.ylabel(r"pi1")
#plt.xticks(np.arange(0, 10001, 2500))
#plt.yticks(np.arange(0, 10001, 2500))
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm rod").replace("12", "12 mm rod") for label in labels]
plt.legend(handles, labels,  loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
plt.tight_layout()    
plt.show()
    
    
#%% MODEL 1 CHARACTERISTIC - based on characteristic density
#dens_k = df["Density [kg/m^3]"].quantile(q=0.05, interpolation='linear') # based on this data
dens_k=539.9 #kg/m^3 # based on previous papers published by Base

# method based on 5-th percentile 
#df["resid"]=df["Max Load [N]"]-df["F_regr"]
#p = 3  # 2 predictors + 1 intercept
#n = len(df)  # total number of observations
#s = np.sqrt(1 / (n - p) * np.sum(df["resid"]**2)) # standard dev of residuals
#kn=1.77 # for infinite test number, see EC0 App D
#df["F_predk_1"]=df["F_regr"]-kn*s # mean density


#df["F_predk_1"]=0.0054*df["t [mm]"]**1.85*dens_k**1.41 # characteristic density 

df['F_pred_DA_k']=(dens_k*9.81*df["t [mm]"]**3)*3e-5* (df["D [mm]"]/df["t [mm]"])**1.27


fail_count = (df["F_pred_DA_k"] / df["Max Load [N]"] > 1).sum()
total_count=len(df['F_pred_DA_k'])

failure_perc=fail_count /total_count
print(failure_perc)

# Create the scatter plot with color-coded points based on 'bolt dia rounded'
plt.figure(figsize=(3.8, 3.5))
plt.grid(True, zorder=0)
sns.scatterplot(x=df["F_pred_DA_k"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="y=x", zorder=1)
plt.xlabel(r"$F_{\text{pred,k}}$ [N]")
plt.ylabel(r"$F_{\text{max}}$ [N]")
plt.title(r"Model 1")
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm rod").replace("12", "12 mm rod") for label in labels]
plt.legend(handles, labels, loc="lower right")
plt.tight_layout()

#%% MODEL 2 CHARACTERISTIC

df["F_predk_2"]=0.0054*(0.067*df["D [mm]"])**1.85*dens_k**1.41

# Create the scatter plot with color-coded points based on 'bolt dia rounded'
plt.figure(figsize=(3.8, 3.5))
plt.grid(True, zorder=0)
sns.scatterplot(x=df["F_predk_2"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="Line: y=x", zorder=1)
plt.xlabel(r"$F_{\text{pred,k}}$ [N]")
plt.ylabel(r"$F_{\text{obs}}$ [N]")
plt.title(r"Model 2")
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm bolt").replace("12", "12 mm bolt") for label in labels]
plt.legend(handles, labels, loc="lower right")
plt.tight_layout()
#%% MONTI PAPER - CHARACTERISTIC MODEL PLOT based on REGRESSION equation

# Step 1: Compute model error δ_i = F_exp / F_theory
df['delta'] = df['Max Load [N]'] / df['F_regr']

#delta_var = df["delta"].var()

# Calculate means from DataFrame columns
t_mean = df["t [mm]"].mean()
t_sd = df["t [mm]"].std()
rho_mean = df["Density [kg/m^3]"].mean()
rho_sd = df["Density [kg/m^3]"].std()
delta_mean = df["delta"].mean()
delta_sd = df["delta"].std()

# Compute partial derivatives based on regression equation above times delta - see paper also
df["part_t"] = 0.0054 * 1.85 * df["t [mm]"]**0.85 * df["Density [kg/m^3]"]**1.41 * df['delta']
df["part_rho"] = 0.0054 * 1.41 * df["t [mm]"]**1.85 * df["Density [kg/m^3]"]**0.41 * df['delta']
df["part_delta"] = 0.0054 * df["t [mm]"]**1.85 * df["Density [kg/m^3]"]**1.41

t_cov = t_sd / t_mean
rho_cov = rho_sd / rho_mean
delta_cov = delta_sd / delta_mean

#t_var = df["t [mm]"].var()
#rho_var = df["Density [kg/m^3]"].var()

df["F_var"]=df["part_t"]**2 *t_cov + df["part_rho"]**2 *rho_cov + df["part_delta"]**2*delta_cov


df["Fk"]=df["F_regr"]-1.64*df["F_var"]**(0.5) #


# Create the scatter plot with color-coded points based on 'bolt dia rounded'
plt.figure(figsize=(3.8, 3.5))
plt.grid(True, zorder=0)
sns.scatterplot(x=df["Fk"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="Line: y=x", zorder=1)
plt.xlabel(r"$F_{\text{pred,k}}$ [N]")
plt.ylabel(r"$F_{\text{obs}}$ [N]")
plt.title(r"Model 1")
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm bolt").replace("12", "12 mm bolt") for label in labels]
plt.legend(handles, labels, loc="lower right")
plt.tight_layout()


#%%#% Fk by Monti method - simplify the equation -

import sympy as sp

# Define symbolic variables
t, rho, delta = sp.symbols('t rho delta')

# those are based on the data 
t_cov = 0.179
rho_cov = 0.143
delta_cov = 0.147
delta=1 # we are using regression model so pred/obs approx =1

# Define the symbolic expression for Fk 
Fk_symb = 0.0054 * t**(185/100) * rho**(141/100) - 1.64 * sp.sqrt(
    (0.0054 * 1.85 * t**(85/100) * rho**(141/100) * delta)**2 * t_cov +
    (0.0054 * 1.41 * t**(185/100) * rho**(41/100) * delta)**2 * rho_cov +
    (0.0054 * t**(185/100) * rho**(141/100))**2 * delta_cov
)

# Simplify and print more clearly
Fk_simplified = sp.simplify(Fk_symb)
print("Fk (simplified):\n")
print(str(Fk_simplified)) # it is still a long and complex equation!
#%% 
df["Fk_monti"] = (
    0.0054 * df["Density [kg/m^3]"]**1.41 * df["t [mm]"]**1.85
    - 1.64 * np.sqrt(
        8.29e-6 * df["Density [kg/m^3]"]**0.82 * df["t [mm]"]**3.7
        + 1.786e-5 * df["Density [kg/m^3]"]**2.82 * df["t [mm]"]**1.7
        + 4.286e-6 * df["Density [kg/m^3]"]**2.82 * df["t [mm]"]**3.7
    )
) # this is the result of Fk_simplified 

# The plot is the same as above
plt.figure(figsize=(3.8, 3.5))
plt.grid(True, zorder=0)
sns.scatterplot(x=df["Fk_monti"], y=df["Max Load [N]"], hue=df["bolt dia rounded"], palette="Set1", edgecolor='black', zorder=2)
plt.plot([0, 10000], [0, 10000], color='gray', linestyle='--', label="Line: y=x", zorder=1)
plt.xlabel(r"$F_{\text{pred,k}}$ [N]")
plt.ylabel(r"$F_{\text{obs}}$ [N]")
plt.title(r"Model 1")
handles, labels = plt.gca().get_legend_handles_labels()
labels = [label.replace("8", "8 mm bolt").replace("12", "12 mm bolt") for label in labels]
plt.legend(handles, labels, loc="lower right")
plt.tight_layout()

#%% LOAD-DISPLACEMENT - PART 1

import os
import pandas as pd
import matplotlib.pyplot as plt

# folder with your batch files
os.chdir('/home/dommal/T-conn')

# list of batch files
file_names = ['Batch 1-3.csv', 'Batch 4.csv', 'Batch 5.csv', 'Batch 6.csv', 'Batch 7.csv']

all_first_row_values = []          # one big list with everything
first_row_by_file = {}             # optional: per-file lists

for file_name in file_names:
    # read only the first row, no header
    df_first = pd.read_csv(file_name, header=None, nrows=1)
    
    # convert that first row to a python list
    vals = df_first.iloc[0].tolist()
    
    # clean: drop NaNs and empty strings, strip spaces
    vals = [str(v).strip() for v in vals if pd.notna(v) and str(v).strip() != ""]
    
    # store
    first_row_by_file[file_name] = vals
    all_first_row_values.extend(vals)

print(all_first_row_values)


def norm(s):
    return str(s).strip()

# Build base table with specimen, thickness and density
base = (
    pd.concat([
        df_dia_8[['specimen', 't [mm]', "Density [kg/m^3]"]],
        df_dia_12[['specimen', 't [mm]', "Density [kg/m^3]"]]
    ], ignore_index=True)
    .assign(specimen_norm=lambda d: d['specimen'].map(norm))
)

# Lookups: specimen_norm -> t and density
t_lookup = base.set_index('specimen_norm')['t [mm]']
rho_lookup = base.set_index('specimen_norm')["Density [kg/m^3]"]

# Create df with first column = names from all_first_row_values
df_spec = pd.DataFrame({'specimen': all_first_row_values})
df_spec['specimen_norm'] = df_spec['specimen'].map(norm)

# Look up thickness and density (NaN if no match)
df_spec['t [mm]'] = df_spec['specimen_norm'].map(t_lookup)
df_spec["Density [kg/m^3]"] = df_spec['specimen_norm'].map(rho_lookup)

# Keep final tidy table
df_spec = df_spec[['specimen', 't [mm]', "Density [kg/m^3]"]]

print(df_spec)


#%% LOAD-DISPLACEMENT - PART 2 (run PART 1 first)

# --- helper + lookup from df_spec ---------------------------------

df_spec = df_spec.copy()
df_spec["specimen_norm"] = df_spec["specimen"].map(norm)

thickness_lookup = (
    df_spec
    .set_index("specimen_norm")["t [mm]"]
    .to_dict()
)

rho_lookup = (
    df_spec
    .set_index("specimen_norm")["Density [kg/m^3]"]
    .to_dict()
)

def get_thickness_for_title(title):
    key = norm(title)
    t_val = thickness_lookup.get(key)
    # simple fallback: try substring match if exact fails
    if t_val is None:
        for spec, t in thickness_lookup.items():
            if spec in key or key in spec:
                t_val = t
                break
    return t_val

def get_rho_for_title(title):
    key = norm(title)
    rho_val = rho_lookup.get(key)
    # simple fallback: try substring match if exact fails
    if rho_val is None:
        for spec, rho in rho_lookup.items():
            if spec in key or key in spec:
                rho_val = rho
                break
    return rho_val

# --------------------------------------------------------------------
# Get Load-displacement data    

# Navigate to the T-conn folder (explicit, in case path changed)
os.chdir('/home/dommal/T-conn')

# List of file names
file_names = ['Batch 1-3.csv', 'Batch 4.csv', 'Batch 5.csv', 'Batch 6.csv', 'Batch 7.csv']

# Create a single figure and axes
fig, ax = plt.subplots(figsize=(15, 10))

size = 38
marker_size = 1  # Adjust marker size as needed
g = 9.81         # gravitational acceleration [m/s^2]

skip_titles = {"B43_2", "A43_2", "A-43", "B-1", "B-12", "A-2"}

# Loop through each file
for file_name in file_names:

    # Read the CSV file, using the first three rows as the header
    df = pd.read_csv(file_name, header=[0, 1, 2])
    
    # Extract the value from the first level of the header for the columns
    first_level_headers = df.columns.get_level_values(0)
    
    # Determine the number of plots
    num_plots = df.shape[1] // 3
    
    # Plot each data series on the same axes
    for i in range(num_plots):
        raw_title = first_level_headers[i * 3]
        title_str = str(raw_title).strip()

        # A is 12 mm, B is 8 mm
        if "B" not in title_str:
            continue
        
        # Skip specific tests
        if title_str in skip_titles:
            continue
        
        # Get thickness and density
        t_val = get_thickness_for_title(title_str)
        rho_val = get_rho_for_title(title_str)

        if t_val is None or pd.isna(t_val) or t_val == 0:
            continue
        if rho_val is None or pd.isna(rho_val) or rho_val == 0:
            continue

        x_column = df.iloc[:, i * 3 + 2].astype(float)
        y_column = df.iloc[:, i * 3 + 1].astype(float)

        # Normalise: F / (t^3 * rho * g), with t in m
        y_norm = y_column / ((t_val / 1000.0) ** 3 * rho_val * g)
        
        ax.plot(
            x_column,
            y_norm,
            marker='o',
            markersize=marker_size,
            color='black',
            label=f'{title_str} ({file_name})'
        )

# Axis labels, ticks, grid
ax.set_xlabel('Displacement [mm]', fontsize=size)
ax.set_ylabel(r'$F / (t^3 \rho g)$ [-]', fontsize=size)
ax.tick_params(axis='both', which='major', labelsize=size)
ax.grid(True)

# No scientific notation, show full numbers
ax.ticklabel_format(axis='y', style='plain')

# Cap y-scale at 1.3 × 10^6
ax.set_ylim(0, 1.3e6)

plt.tight_layout()
plt.show()