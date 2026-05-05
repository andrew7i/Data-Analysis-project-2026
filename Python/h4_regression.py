import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import statsmodels.api as sm
from google.colab import files
import io

print("Please upload the 'Egypt_terr_augmented_with_infilation.csv' file:")
uploaded = files.upload()

# Assuming only one file is uploaded, get its name
for fn in uploaded.keys():
    print(f'User uploaded file "{fn}"')
    # Read the uploaded file into a DataFrame
    df = pd.read_csv(io.BytesIO(uploaded[fn]))
    # Convert date
df['date'] = pd.to_datetime(df['date'])

# Create monthly time series
df['month'] = df['date'].dt.to_period('M')
monthly_df = df.groupby('month').agg({
    'eventid': 'count',
    'nkill': 'sum',
    'inflation_rate': 'mean'
}).rename(columns={'eventid': 'attacks'}).reset_index()

monthly_df['month'] = monthly_df['month'].dt.to_timestamp()

# Define key dates
arab_spring = pd.to_datetime('2011-01-01')
sisi_presidency = pd.to_datetime('2014-06-01')

# Create ITSA variables
monthly_df['time'] = np.arange(len(monthly_df))
monthly_df['post_arab_spring'] = (monthly_df['month'] >= arab_spring).astype(int)
monthly_df['post_sisi'] = (monthly_df['month'] >= sisi_presidency).astype(int)
monthly_df['time_post_arab_spring'] = monthly_df['time'] * monthly_df['post_arab_spring']
monthly_df['time_post_sisi'] = monthly_df['time'] * monthly_df['post_sisi']

# Create lagged inflation (1-month lag)
monthly_df['inflation_lag1'] = monthly_df['inflation_rate'].shift(1)

# Drop first row (NaN from lag)
monthly_df = monthly_df.dropna(subset=['inflation_lag1'])

# --- Model 1: Attacks ---
X_attacks = monthly_df[['time', 'post_arab_spring', 'time_post_arab_spring',
                         'post_sisi', 'time_post_sisi', 'inflation_lag1']]
X_attacks = sm.add_constant(X_attacks)
y_attacks = monthly_df['attacks']
model_attacks = sm.OLS(y_attacks, X_attacks).fit()

print("=" * 80)
print("=== H4 ATTACKS MODEL (with lagged inflation) ===")
print("=" * 80)
print(model_attacks.summary())
# Add model predictions
monthly_df['predicted_attacks'] = model_attacks.predict(X_attacks)
monthly_df['predicted_fatalities'] = model_fatalities.predict(X_fatalities)

# 1. Actual vs Predicted Attacks
plt.figure(figsize=(14, 6))
plt.plot(monthly_df['month'], monthly_df['attacks'], label='Actual Attacks')
plt.plot(monthly_df['month'], monthly_df['predicted_attacks'], linestyle='--', label='Predicted Attacks')
plt.axvline(arab_spring, linestyle='--', label='Arab Spring 2011')
plt.axvline(sisi_presidency, linestyle='--', label='Sisi Presidency 2014')
plt.title('Actual vs Predicted Terrorist Attacks with Lagged Inflation')
plt.xlabel('Date')
plt.ylabel('Number of Attacks')
plt.legend()
plt.grid(True)
plt.show()

# 2. Actual vs Predicted Fatalities
plt.figure(figsize=(14, 6))
plt.plot(monthly_df['month'], monthly_df['nkill'], label='Actual Fatalities')
plt.plot(monthly_df['month'], monthly_df['predicted_fatalities'], linestyle='--', label='Predicted Fatalities')
plt.axvline(arab_spring, linestyle='--', label='Arab Spring 2011')
plt.axvline(sisi_presidency, linestyle='--', label='Sisi Presidency 2014')
plt.title('Actual vs Predicted Fatalities with Lagged Inflation')
plt.xlabel('Date')
plt.ylabel('Number of Fatalities')
plt.legend()
plt.grid(True)
plt.show()

# 3. Lagged Inflation vs Attacks
plt.figure(figsize=(8, 6))
plt.scatter(monthly_df['inflation_lag1'], monthly_df['attacks'], alpha=0.6)
plt.title('Relationship Between Lagged Inflation and Terrorist Attacks')
plt.xlabel('Lagged Inflation Rate')
plt.ylabel('Number of Attacks')
plt.grid(True)
plt.show()

# 4. Lagged Inflation vs Fatalities
plt.figure(figsize=(8, 6))
plt.scatter(monthly_df['inflation_lag1'], monthly_df['nkill'], alpha=0.6)
plt.title('Relationship Between Lagged Inflation and Fatalities')
plt.xlabel('Lagged Inflation Rate')
plt.ylabel('Number of Fatalities')
plt.grid(True)
plt.show()

# --- Model 2: Fatalities ---
X_fatalities = monthly_df[['time', 'post_arab_spring', 'time_post_arab_spring',
                            'post_sisi', 'time_post_sisi', 'inflation_lag1']]
X_fatalities = sm.add_constant(X_fatalities)
y_fatalities = monthly_df['nkill']
model_fatalities = sm.OLS(y_fatalities, X_fatalities).fit()

print("\n")
print("=" * 80)
print("=== H4 FATALITIES MODEL (with lagged inflation) ===")
print("=" * 80)
print(model_fatalities.summary())