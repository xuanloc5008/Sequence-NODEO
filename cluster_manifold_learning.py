import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from classify_acdc_pathology import load_dataset
import warnings
warnings.filterwarnings('ignore')

def main():
    data_dir = "./nodeo-test-set"
    print(f"Loading data from {data_dir}...")
    df = load_dataset(data_dir)
    
    if df.empty:
        print("No data found!")
        return
        
    print(f"Found {len(df)} patients with {len(df.columns)-1} features.")
    
    X = df.drop(columns=["patient_id"])
    
    # 1. Scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 2. Manifold Learning (t-SNE)
    print("Running t-SNE manifold projection...")
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    X_manifold = tsne.fit_transform(X_scaled)
    
    # 3. Clustering in the Manifold Space
    print("Clustering in 2D manifold space using KMeans (k=5)...")
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_manifold)
    
    df["Manifold_Cluster"] = clusters
    
    # 4. Visualization
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=X_manifold[:, 0], 
        y=X_manifold[:, 1],
        hue=clusters,
        palette="tab10",
        s=100,
        alpha=0.8
    )
    plt.title("t-SNE Manifold Projection of ACDC Cardiac Biomarkers", fontsize=14)
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.legend(title="Phenotype Cluster")
    plt.grid(True, linestyle="--", alpha=0.5)
    
    # Save the plot directly to the agent's artifact brain directory
    out_img = "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/manifold_clustering.png"
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    print(f"Plot saved to {out_img}")
    
    # Print cluster centroids (in original feature space) to understand them
    print("\nCluster Centroids Overview (Original Features):")
    for c in range(5):
        cluster_data = df[df["Manifold_Cluster"] == c]
        print(f"\nCluster {c} (N={len(cluster_data)}):")
        print(f"  Avg LVEF: {cluster_data['LVEF'].mean():.1f}%")
        print(f"  Avg LV EDV: {cluster_data['LV_EDV'].mean():.1f} mm3")
        print(f"  Avg MYO Mass: {cluster_data['MYO_Mass'].mean():.1f} g")
        print(f"  Avg MYO Ecc (Strain): {cluster_data['MYO_Global_E_cc'].mean():.3f}")

if __name__ == "__main__":
    main()
