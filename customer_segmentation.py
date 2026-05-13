import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv(
    r"C:\Users\leela\OneDrive\Desktop\Customer_Segmentation\data\customers.csv"
)

# Show dataset
print(df.head())

# Select features for clustering
X = df[['age', 'price', 'quantity']]

# Apply KMeans clustering
kmeans = KMeans(n_clusters=5, random_state=42)

# Create Cluster column
df['Cluster'] = kmeans.fit_predict(X)

# IMPORTANT: Print columns
print(df.columns)

# Save updated dataset
df.to_csv(
    r"C:\Users\leela\OneDrive\Desktop\Customer_Segmentation\outputs\segmented_customers.csv",
    index=False
)

# Plot clusters
plt.scatter(df['age'], df['price'], c=df['Cluster'])

plt.xlabel("Age")
plt.ylabel("Price")
plt.title("Customer Segmentation")

plt.show()

print("Customer Segmentation Completed!")