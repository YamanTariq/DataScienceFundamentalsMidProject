# -*- coding: utf-8 -*-
"""
This script prepares the `processed.csv` data for feeding into a Multilayer Perceptron (MLP).

Issues Found in processed.csv:
- `native.country` not encoded: Still contains string values
- Features not scaled: Different ranges (age: 17-90, fnlwgt: 10K-1.5M)
- Original categorical columns present: String columns that NN cannot process
- `fnlwgt` included: Census weight, not predictive for income

What This Script Does:
1. Encodes `native.country` to numeric
2. Drops unnecessary columns (original categoricals, fnlwgt)
3. Scales all features using StandardScaler
4. Saves the prepared data to `nn_ready.csv`
"""

# ## 1. Import Libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
import json
warnings.filterwarnings('ignore')

print("Libraries imported successfully!")

# ## 2. Load and Inspect Data
# Load the processed dataset
df = pd.read_csv("processed.csv")

print("Dataset Shape:", df.shape)
print("\nColumn names and data types:")
print("="*60)
for col in df.columns:
    print(f"  {col}: {df[col].dtype}")

print("\n" + "="*60)
print("First 3 rows:")
print(df.head(3))

# Check which columns are still strings (objects)
print("\nColumns with STRING (object) data type:")
print("="*60)
string_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in string_cols:
    unique_count = df[col].nunique()
    print(f"  {col}: {unique_count} unique values")
    if unique_count <= 10:
        print(f"    Values: {df[col].unique().tolist()}")

print("\n" + "="*60)
print(f"Total string columns that need attention: {len(string_cols)}")

# Check the range of numeric features (to see if scaling is needed)
print("\nNumeric Feature Ranges (showing need for scaling):")
print("="*70)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

print(f"{'Feature':<25} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12}")
print("-"*70)
for col in numeric_cols:
    print(f"{col:<25} {df[col].min():>12.2f} {df[col].max():>12.2f} {df[col].mean():>12.2f} {df[col].std():>12.2f}")

print("\n" + "="*70)
print("OBSERVATION: Features have vastly different scales!")
print("  - 'fnlwgt' ranges from ~10K to ~1.5M")
print("  - 'age' ranges from 17 to 90")
print("  - 'education.num' ranges from 1 to 16")
print("Neural networks require scaled features for optimal performance.")


# ## 3. Encode `native.country`
# The `native.country` column contains 42 unique countries. We'll use Label Encoding to convert these to numeric values.
# 
# **Why Label Encoding instead of One-Hot?**
# - One-hot encoding would add 42 columns (high dimensionality)
# - Most values (~90%) are "United-States"
# - For neural networks, label encoding works reasonably well when combined with proper scaling

# Check native.country distribution
print("\nTop 10 Native Countries:")
print("="*60)
country_counts = df['native.country'].value_counts()
print(country_counts.head(10))
print(f"\nTotal unique countries: {df['native.country'].nunique()}")
print(f"US percentage: {(country_counts['United-States'] / len(df) * 100):.2f}%")

# Encode native.country using LabelEncoder
le_country = LabelEncoder()
df['native.country.num'] = le_country.fit_transform(df['native.country'])

# Create a mapping for reference
country_mapping = dict(zip(le_country.classes_, le_country.transform(le_country.classes_)))

print("\nNative Country Encoding:")
print("="*60)
for country, code in sorted(country_mapping.items(), key=lambda x: x[1]):
    count = len(df[df['native.country'] == country])
    print(f"  {code:>2}: {country:<25} ({count:>5} records)")

print(f"\nNew column 'native.country.num' created!")
print(f"Range: {df['native.country.num'].min()} to {df['native.country.num'].max()}")


# ## 4. Select Features for Neural Network
# We will:
# - **Keep**: All numeric features and encoded categorical features (`.num` columns)
# - **Drop**: Original string categorical columns, `fnlwgt`, `income` (keep `income.num` as target)

# Define columns to drop
columns_to_drop = [
    # Original categorical columns (string values)
    'workclass',
    'education', 
    'marital.status',
    'occupation',
    'relationship',
    'race',
    'sex',
    'native.country',
    'income',           # Target string version (keep income.num)
    
    # fnlwgt - census sampling weight, not predictive for individual income
    'fnlwgt'
]

# Create a copy with only the columns we need
df_nn = df.drop(columns=columns_to_drop)

print("\nColumns DROPPED:")
print("="*60)
for col in columns_to_drop:
    print(f"  ✗ {col}")

print("\nColumns KEPT for Neural Network:")
print("="*60)
for col in df_nn.columns:
    print(f"  ✓ {col} ({df_nn[col].dtype})")

print(f"\nNew dataset shape: {df_nn.shape}")


# ## 5. Scale Features using StandardScaler
# **Why StandardScaler?**
# - Centers data to mean=0, std=1
# - Neural networks converge faster with normalized inputs
# - Prevents features with large values from dominating
# 
# **Important**: We scale ALL features EXCEPT the target variable (`income.num`)

# Separate features and target
target_col = 'income.num'
feature_cols = [col for col in df_nn.columns if col != target_col]

print(f"\nTarget column: {target_col}")
print(f"Feature columns ({len(feature_cols)}):")
for col in feature_cols:
    print(f"  - {col}")

# Apply StandardScaler to features
scaler = StandardScaler()

# Scale the features
df_nn_scaled = df_nn.copy()
df_nn_scaled[feature_cols] = scaler.fit_transform(df_nn[feature_cols])

print("\nFeatures BEFORE scaling (first 3 rows):")
print(df_nn[feature_cols].head(3))

print("\n" + "="*80)
print("\nFeatures AFTER scaling (first 3 rows):")
print(df_nn_scaled[feature_cols].head(3))

# Verify scaling: all features should now have mean ≈ 0 and std ≈ 1
print("\nVerification: Scaled Feature Statistics")
print("="*70)
print(f"{'Feature':<25} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
print("-"*70)

for col in feature_cols:
    mean = df_nn_scaled[col].mean()
    std = df_nn_scaled[col].std()
    min_val = df_nn_scaled[col].min()
    max_val = df_nn_scaled[col].max()
    print(f"{col:<25} {mean:>12.6f} {std:>12.6f} {min_val:>12.4f} {max_val:>12.4f}")

print("\n✓ All features now have mean ≈ 0 and std ≈ 1")


# ## 6. Save Scaler Parameters
# We save the scaler parameters so that new data can be transformed consistently during inference.

# Save scaler parameters
scaler_params = {
    'feature_names': feature_cols,
    'means': scaler.mean_.tolist(),
    'stds': scaler.scale_.tolist()
}

with open('scaler_params.json', 'w') as f:
    json.dump(scaler_params, f, indent=4)

print("\nScaler parameters saved to 'scaler_params.json'")
print("\nScaler Parameters:")
print("="*60)
for i, col in enumerate(feature_cols):
    print(f"  {col}: mean={scaler.mean_[i]:.4f}, std={scaler.scale_[i]:.4f}")


# ## 7. Save the Prepared Dataset
# The final dataset is ready for the neural network:
# - All features are numeric
# - All features are scaled (mean=0, std=1)
# - Target variable (`income.num`) is preserved as 0/1

# Save the scaled dataset
output_file = 'nn_ready.csv'
df_nn_scaled.to_csv(output_file, index=False)

print(f"\n✓ Prepared dataset saved to '{output_file}'")
print(f"\nDataset Summary:")
print("="*60)
print(f"  Rows: {len(df_nn_scaled)}")
print(f"  Features: {len(feature_cols)}")
print(f"  Target: {target_col}")
print(f"\nTarget Distribution:")
print(f"  <=50K (0): {(df_nn_scaled[target_col] == 0).sum()} ({(df_nn_scaled[target_col] == 0).mean()*100:.2f}%)")
print(f"  >50K  (1): {(df_nn_scaled[target_col] == 1).sum()} ({(df_nn_scaled[target_col] == 1).mean()*100:.2f}%)")

# Final verification: show the prepared data
print("\nFinal Dataset Preview (nn_ready.csv):")
print("="*100)
print(f"\nColumns: {df_nn_scaled.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df_nn_scaled.head())


# ## 8. Summary
# ### Transformations Applied
# | Step | Transformation | Details |
# |------|---------------|--------|
# | 1 | Encode `native.country` | LabelEncoder (42 countries → 0-41) |
# | 2 | Drop string columns | Removed original categorical columns |
# | 3 | Drop `fnlwgt` | Not predictive for income |
# | 4 | Scale features | StandardScaler (mean=0, std=1) |
# 
# ### Output Files
# | File | Description |
# |------|-------------|
# | `nn_ready.csv` | Scaled dataset ready for neural network |
# | `scaler_params.json` | Scaler parameters for inference |
# 
# ### How to Use in Perceptron Notebook
# ```python
# # Load the prepared data
# df = pd.read_csv('nn_ready.csv')
# 
# # Split features and target
# X = df.drop('income.num', axis=1).values
# y = df['income.num'].values
# 
# # Data is already scaled - ready for training!
# ```
