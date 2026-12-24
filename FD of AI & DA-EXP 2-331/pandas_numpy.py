import time
import numpy as np
import pandas as pd

# Show all columns neatly in the terminal
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

# 1. Load the dataset into a Pandas DataFrame
df = pd.read_csv("retail_sales.csv")

print("=== 1. RAW DATASET INSPECTION ===")
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nStructure (info):")
df.info()
print("\nMissing values (raw):")
print(df.isnull().sum())
print("\nDuplicate rows found:", df.duplicated().sum())

# 2. Remove duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

# 3. Fix incorrect data types
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Price"] = df["Price"].astype(str).str.replace("$", "", regex=False).str.strip()
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

print("\nMissing values (after converting bad Price values like 'abc' to NaN):")
print(df.isnull().sum())

# 4. Handle missing values
df["City"] = df["City"].fillna("Unknown")
df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median()).astype(int)
df["Price"] = df["Price"].fillna(df["Price"].median())

# Add Total column and save cleaned dataset
df["Total"] = df["Quantity"] * df["Price"]
df.to_csv("cleaned_retail_sales.csv", index=False)

print("\n=== 2. CLEANED DATASET ===")
print(df)
print("\nCleaned data types:")
print(df.dtypes)

# 5. Filter: orders with Total greater than 1500
high_value = df[df["Total"] > 1500]
print("\n=== 3. FILTERED ORDERS (Total > 1500) ===")
print(high_value)

# 6. Sort: highest Total first
sorted_df = df.sort_values(by="Total", ascending=False)
print("\n=== 4. SORTED ORDERS (Highest Total First) ===")
print(sorted_df[["OrderID", "Product", "Category", "City", "Total"]])

# 7. Group and Aggregate by Category
summary = (
    df.groupby("Category")
    .agg(
        Orders=("OrderID", "count"),
        Total_Units=("Quantity", "sum"),
        Total_Sales=("Total", "sum"),
        Avg_Order=("Total", "mean"),
    )
    .round(2)
)
print("\n=== 5. CATEGORY SUMMARY (Group & Aggregate) ===")
print(summary)

# 8. NumPy Vectorized Calculation vs Python Loop (1,000,000 prices)
print("\n=== 6. NUMPY VECTORIZED VS PYTHON LOOP ===")
size = 1_000_000
rng = np.random.default_rng(42)
prices_np = rng.uniform(100, 5000, size)
prices_list = prices_np.tolist()

# Python for loop: apply 10% discount
start_loop = time.perf_counter()
discounted_loop = []
for p in prices_list:
    discounted_loop.append(p * 0.9)
loop_time = time.perf_counter() - start_loop

# NumPy vectorized operation: apply 10% discount
start_np = time.perf_counter()
discounted_np = prices_np * 0.9
numpy_time = time.perf_counter() - start_np

speedup = loop_time / numpy_time if numpy_time > 0 else 0
print(f"Items processed : {size:,}")
print(f"Python loop time: {loop_time:.5f} seconds")
print(f"NumPy time      : {numpy_time:.5f} seconds")
print(f"Speedup factor  : {speedup:.2f}x faster")
print(f"Results match   : {np.allclose(discounted_loop, discounted_np)}")