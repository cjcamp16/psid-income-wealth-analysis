import pandas as pd
import os

# Path to your CSV file
data_path = os.path.join("data_raw", "J359602.csv")

print("Loading PSID data...")
df = pd.read_csv(data_path)

print("Data loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist()[:20], "...")