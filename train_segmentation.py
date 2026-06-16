import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

# Load data
df = pd.read_csv('data/Mall_Customers.csv')
print("Dataset shape:", df.shape)
print(df.head())

# Select features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal clusters using Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

print("\nWCSS values for elbow method:", wcss)

# Train final model with optimal k=5 (standard for this dataset)
optimal_k = 5
kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42)
clusters = kmeans_final.fit_predict(X_scaled)

df['Cluster'] = clusters
print("\nCluster distribution:")
print(df['Cluster'].value_counts())

# Save model and scaler
joblib.dump(kmeans_final, 'models/segmentation_model.pkl')
joblib.dump(scaler, 'models/segmentation_scaler.pkl')

print("\n✅ Model and scaler saved to models/ folder!")