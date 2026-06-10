import pandas as pd
import pickle

from sklearn.decomposition import PCA

from backend.preprocess import preprocess_data

df = pd.read_csv("datasets/Iris.csv")

X = df.select_dtypes(include=['int64','float64'])

X_scaled = preprocess_data(X)

pca = PCA(n_components=2)

pca.fit(X_scaled)

with open("pca_model.pkl", "wb") as f:
    pickle.dump(pca, f)

print("PCA Model Saved Successfully")