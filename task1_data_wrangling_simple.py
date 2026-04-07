import pandas as pd
from datetime import datetime

# =====================================================
# STEP 1 - Load and Explore the Dataset
# =====================================================

df = pd.read_csv('sales_data')

print("Shape:", df.shape)
print(df.head())
print(df.dtypes)
print(df.describe())


# =====================================================
# STEP 2 - Data Quality Check
# =====================================================

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Duplicate Rows ---")
print("Duplicates found:", df.duplicated().sum())

print("\n--- Unique Values (Inconsistency Check) ---")
print("Gender:", df['Gender'].unique())
print("ProductCategory:", df['ProductCategory'].unique())

print("\n--- Outlier Check ---")
print("UnitPrice max:", df['UnitPrice'].max())
print("Quantity max:", df['Quantity'].max())


# =====================================================
# STEP 3 - Clean and Transform the Data
# =====================================================

clean_df = df.copy()

# Remove duplicates
clean_df = clean_df.drop_duplicates().reset_index(drop=True)

# Fix Gender column (standardise to Male/Female/Unknown)
clean_df['Gender'] = clean_df['Gender'].str.strip().replace({
    'M': 'Male', 'F': 'Female', 'male': 'Male', 'female': 'Female'
}).fillna('Unknown')

# Fix ProductCategory (consistent Title Case)
clean_df['ProductCategory'] = (
    clean_df['ProductCategory'].str.strip().str.title()
    .replace({'Food And Beverage': 'Food & Beverage'})
)

# Fill missing values
clean_df['Quantity']         = clean_df['Quantity'].fillna(clean_df['Quantity'].median())
clean_df['UnitPrice']        = clean_df['UnitPrice'].fillna(clean_df['UnitPrice'].median())
clean_df['City']             = clean_df['City'].fillna('Unknown')
clean_df['CustomerSegment']  = clean_df['CustomerSegment'].fillna('Unknown')

# Fix outliers using clipping
clean_df['UnitPrice'] = clean_df['UnitPrice'].clip(upper=10000)
clean_df['Quantity']  = clean_df['Quantity'].clip(upper=50)

# Recalculate TotalAmount
clean_df['Quantity']    = clean_df['Quantity'].round().astype('Int64')
clean_df['TotalAmount'] = (clean_df['Quantity'] * clean_df['UnitPrice']).round(2)

# Feature Engineering: Create CustomerAge from DateOfBirth
def calculate_age(dob_str):
    for fmt in ['%Y-%m-%d', '%d/%m/%Y', '%d-%m-%Y']:
        try:
            dob = datetime.strptime(str(dob_str), fmt)
            return (datetime(2024, 1, 1) - dob).days // 365
        except:
            continue
    return None

clean_df['CustomerAge'] = clean_df['DateOfBirth'].apply(calculate_age)


# =====================================================
# STEP 4 - Final Check and Save
# =====================================================

print("\n--- Missing Values After Cleaning ---")
print(clean_df.isnull().sum())

print("\nOriginal shape:", df.shape, "→ Cleaned shape:", clean_df.shape)

clean_df.to_csv('cleaned_sales_data.csv', index=False)
print("\nSaved as cleaned_sales_data.csv")
