import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = pd.read_csv(r"C:\Users\DIVYA M B\OneDrive\Desktop\customer-segmentation\Mall_Customers.csv")

x = data[['Annual Income (k$)', 'Spending Score (1-100)']]

kmeans = KMeans(n_clusters=5)

kmeans.fit(x)

y = kmeans.predict(x)

plt.scatter(
    x['Annual Income (k$)'],
    x['Spending Score (1-100)'],
    c=y
)

plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")

plt.show()