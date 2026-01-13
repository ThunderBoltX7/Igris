import pandas as pd

df = pd.read_csv("spam.csv", encoding="latin-1")

# Print columns for sanity
print("Original columns:", df.columns)

# Pick first two columns automatically
df = df.iloc[:, :2]

# Rename safely
df.columns = ['label', 'message']

# Drop empty rows
df.dropna(inplace=True)

# Normalize labels
df['label'] = df['label'].str.lower()

# Keep only spam/ham
df = df[df['label'].isin(['spam', 'ham'])]

# Save clean dataset
df.to_csv("dataset.csv", index=False)

print("✅ Clean dataset saved as dataset.csv")
print(df.head())
 