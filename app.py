import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="PCA Visualization",
    layout="wide"
)

st.title("Principal Component Analysis (PCA)")

uploaded_file = st.file_uploader(
    "Upload Dataset",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    numeric_cols = df.select_dtypes(
        include=['int64','float64']
    ).columns.tolist()

    X = df[numeric_cols]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    n_components = st.slider(
        "Number of Principal Components",
        min_value=2,
        max_value=min(len(numeric_cols),10),
        value=2
    )

    pca = PCA(
        n_components=n_components
    )

    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(
        X_pca,
        columns=[
            f"PC{i+1}"
            for i in range(n_components)
        ]
    )

    st.subheader("Reduced Dataset")
    st.dataframe(pca_df.head())

    # Explained Variance

    st.subheader("Explained Variance Ratio")

    variance_df = pd.DataFrame({
        "Principal Component":
        [f"PC{i+1}" for i in range(n_components)],
        "Variance":
        pca.explained_variance_ratio_
    })

    st.dataframe(variance_df)

    # Scree Plot

    st.subheader("Scree Plot")

    fig1, ax1 = plt.subplots()

    ax1.plot(
        range(1,n_components+1),
        pca.explained_variance_ratio_,
        marker='o'
    )

    ax1.set_xlabel("Principal Components")
    ax1.set_ylabel("Explained Variance")
    ax1.set_title("Scree Plot")

    st.pyplot(fig1)

    # Cumulative Variance

    st.subheader("Cumulative Variance")

    cumulative_variance = (
        pca.explained_variance_ratio_
        .cumsum()
    )

    fig2, ax2 = plt.subplots()

    ax2.plot(
        range(1,n_components+1),
        cumulative_variance,
        marker='o'
    )

    ax2.set_xlabel("Components")
    ax2.set_ylabel("Cumulative Variance")

    st.pyplot(fig2)

    # PCA Scatter Plot

    if n_components >= 2:

        st.subheader("PCA Scatter Plot")

        fig3, ax3 = plt.subplots()

        ax3.scatter(
            X_pca[:,0],
            X_pca[:,1]
        )

        ax3.set_xlabel("PC1")
        ax3.set_ylabel("PC2")

        st.pyplot(fig3)

    # Metrics

    st.subheader("Summary")

    st.metric(
        "Original Dimensions",
        len(numeric_cols)
    )

    st.metric(
        "Reduced Dimensions",
        n_components
    )

    st.metric(
        "Variance Retained (%)",
        round(
            cumulative_variance[-1]*100,
            2
        )
    )