import pandas as pd

csv_path = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/processed_test_dataset/processed_test_dataset.csv"

# Read only first few rows
df = pd.read_csv(csv_path, nrows=10)

# Get column names
columns = df.columns.tolist()

print("Total columns:", len(columns))
print("Column names:", columns[:50], "...")  # print first 50 only
print("\nSample rows:\n", df.head())
