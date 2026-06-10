import pickle

def transform_data(X):

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("pca_model.pkl", "rb") as f:
        pca = pickle.load(f)

    X_scaled = scaler.transform(X)

    X_pca = pca.transform(X_scaled)

    return X_pca