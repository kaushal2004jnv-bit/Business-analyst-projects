# Business-analyst-projects for Customer Segmentation 

#step1 import all libraries 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

#step2 load data 
# Load your dataset
data = pd.read_csv('customer_data.csv')
# Display the first few rows of the dataset
print(data.head())

#step3 data processing 
# Select relevant features for clustering
features = data[['age', 'annual_income', 'spending_score']]

# Standardize the features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

#step4 determine optimal number of clusters
# Use the Elbow method to find the optimal number of clusters
inertia = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(scaled_features)
    inertia.append(kmeans.inertia_)

# Plot the elbow curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), inertia, marker='o')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()

#step5 apply k means clustering 
# Choose the optimal number of clusters (e.g., 4)
optimal_clusters = 4
kmeans = KMeans(n_clusters=optimal_clusters, random_state=42)
data['cluster'] = kmeans.fit_predict(scaled_features)

#step6 analyze clusters 
# Analyze the characteristics of each cluster
cluster_summary = data.groupby('cluster').mean()
print(cluster_summary)

#step7 visualize clusters
# Visualize the clusters
plt.figure(figsize=(10, 6))
plt.scatter(data['annual_income'], data['spending_score'], c=data['cluster'], cmap='viridis')
plt.title('Customer Segments')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.colorbar(label='Cluster')
plt.show()

#step8 export data for powerBI
# Export the clustered data for further analysis in Power BI
data.to_csv('segmented_customers.csv', index=False)



