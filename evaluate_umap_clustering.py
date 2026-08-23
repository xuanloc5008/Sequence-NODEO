import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import umap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from classify_acdc_pathology import load_dataset
import warnings
warnings.filterwarnings('ignore')

def interpret_cluster(row):
    """
    Heuristic rule to assign clinical pathology name to a cluster based on its average metrics.
    ACDC classes: NOR (Normal), MINF (Myocardial Infarction), DCM (Dilated Cardiomyopathy), HCM (Hypertrophic), RV (Abnormal RV).
    """
    lvef = row['LVEF']
    edv = row['LV_EDV']
    mass = row['MYO_Mass']
    
    if lvef < 40 and edv > 150000:
        return "DCM / MINF (Severe LV Dysfunction)"
    elif mass > 140 and lvef >= 50:
        return "HCM (Hypertrophic)"
    elif lvef >= 50 and edv < 150000 and mass < 140:
        return "NOR (Normal / Mild)"
    else:
        return "RV / Other Abnormalities"

def main():
    data_dir = "./nodeo-test-set"
    print(f"Loading clinical (pathology) metrics from {data_dir}...")
    df = load_dataset(data_dir)
    
    if df.empty:
        print("No data found!")
        return
        
    print(f"Extracted features for {len(df)} patients.")
    
    X = df.drop(columns=["patient_id"])
    
    # Scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Run UMAP
    print("Running UMAP projection...")
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=10, min_dist=0.1)
    X_umap = reducer.fit_transform(X_scaled)
    
    # Clustering
    print("Clustering UMAP space into 5 groups (ACDC categories)...")
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_umap)
    
    df["UMAP_Cluster"] = clusters
    
    # Analyze clusters to infer pathology groups
    centroids = df.groupby("UMAP_Cluster")[X.columns].mean()
    cluster_labels = {}
    
    print("\n--- PHÂN TÍCH CÁC CỤM PATHOLOGY DỰA TRÊN CHỈ SỐ LÂM SÀNG ---")
    for c in range(5):
        row = centroids.loc[c]
        label = interpret_cluster(row)
        cluster_labels[c] = label
        print(f"\nCụm {c} - Dự đoán: {label} (Số lượng: {len(df[df['UMAP_Cluster']==c])})")
        print(f"  + LVEF trung bình: {row['LVEF']:.1f}%")
        print(f"  + LV EDV trung bình: {row['LV_EDV']:.1f} mm3")
        print(f"  + Khối lượng cơ tim (MYO Mass): {row['MYO_Mass']:.1f} g")
        print(f"  + Sức căng cơ tim (Global Ecc): {row['MYO_Global_E_cc']:.3f}")

    df["Predicted_Pathology"] = df["UMAP_Cluster"].map(cluster_labels)
    
    # Save the detailed extracted pathology info for each patient
    out_csv = "patient_pathology_umap_analysis.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nĐã lưu chi tiết thông số pathology và phân cụm của từng bệnh nhân vào {out_csv}")
    
    # Visualization
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=X_umap[:, 0], 
        y=X_umap[:, 1],
        hue=df["Predicted_Pathology"],
        palette="tab10",
        s=100,
        alpha=0.8
    )
    plt.title("Phân cụm Pathology bằng UMAP trên Test Set (ACDC)", fontsize=14)
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.legend(title="Dự đoán Pathology", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle="--", alpha=0.5)
    
    out_img = "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/umap_clustering.png"
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    print(f"Đã lưu biểu đồ UMAP vào {out_img}")

if __name__ == "__main__":
    main()
