import pandas as pd
from sklearn.cluster import KMeans
import pickle

# Load dataset
data = pd.read_csv("mall_customers.csv")

# Select features
X = data[["Annual Income (k$)", "Spending Score (1-100)"]]

# Train KMeans model
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

print("Model trained and saved as model.pkl")