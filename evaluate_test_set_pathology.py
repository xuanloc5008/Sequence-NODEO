import os
import pandas as pd
import numpy as np
from classify_acdc_pathology import load_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings('ignore')

def get_true_acdc_pathology(patient_id_str):
    """
    In the ACDC dataset, the testing set (patients 101-150) is ordered by pathology:
    101 - 110: NOR
    111 - 120: MINF
    121 - 130: DCM
    131 - 140: HCM
    141 - 150: RV
    """
    try:
        # Extract the numeric part of the patient_id (e.g., 'patient104' -> 104)
        pid = int(''.join(filter(str.isdigit, patient_id_str)))
        if 101 <= pid <= 110:
            return "NOR"
        elif 111 <= pid <= 120:
            return "MINF"
        elif 121 <= pid <= 130:
            return "DCM"
        elif 131 <= pid <= 140:
            return "HCM"
        elif 141 <= pid <= 150:
            return "RV"
        else:
            return "Unknown"
    except:
        return "Unknown"

def main():
    data_dir = "./nodeo-test-set"
    print(f"Loading clinical metrics from {data_dir}...")
    df = load_dataset(data_dir)
    
    if df.empty:
        print("No data found!")
        return
        
    print(f"Extracted features for {len(df)} patients.")
    
    # 1. Get True Pathology
    df["True_Pathology"] = df["patient_id"].apply(get_true_acdc_pathology)
    
    # 2. Extract Features for Clustering
    X = df.drop(columns=["patient_id", "True_Pathology"])
    
    # Fill missing values if any
    X = X.fillna(0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Unsupervised Clustering
    print("Running Unsupervised Clustering (KMeans, k=5)...")
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df["Cluster"] = clusters
    
    # 4. Map Clusters to True Pathology
    # We use the Hungarian algorithm to find the best mapping between Unsupervised Clusters and True Labels
    pathology_names = ["NOR", "MINF", "DCM", "HCM", "RV"]
    
    # Create cost matrix
    cost_matrix = np.zeros((5, 5))
    for c in range(5):
        cluster_patients = df[df["Cluster"] == c]
        for p_idx, p_name in enumerate(pathology_names):
            # Cost is negative number of matches (we want to maximize matches)
            matches = (cluster_patients["True_Pathology"] == p_name).sum()
            cost_matrix[c, p_idx] = -matches
            
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Create mapping dictionary
    cluster_to_pathology = {}
    for c, p_idx in zip(row_ind, col_ind):
        cluster_to_pathology[c] = pathology_names[p_idx]
        
    df["Predicted_Pathology"] = df["Cluster"].map(cluster_to_pathology)
    
    # 5. Evaluate
    print("\n--- KẾT QUẢ ĐỐI CHIẾU PHÂN CỤM VÀ GROUND TRUTH ---")
    correct = (df["Predicted_Pathology"] == df["True_Pathology"]).sum()
    total = len(df)
    accuracy = correct / total * 100
    
    print(f"Accuracy of unsupervised clustering (mapped to true labels): {accuracy:.2f}% ({correct}/{total})")
    
    print("\nChi tiết Mapping Cụm -> Bệnh lý:")
    for c in range(5):
        print(f"  + Cụm {c} được map với: {cluster_to_pathology[c]}")
        
    print("\nBáo cáo phân loại (Classification Report):")
    print(classification_report(df["True_Pathology"], df["Predicted_Pathology"], labels=pathology_names))
    
    # Save the comparison to CSV
    out_csv = "patient_pathology_comparison.csv"
    df[["patient_id", "True_Pathology", "Cluster", "Predicted_Pathology", "LVEF", "LV_EDV", "MYO_Mass"]].to_csv(out_csv, index=False)
    print(f"\nĐã lưu kết quả chi tiết từng bệnh nhân vào {out_csv}")
    
    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(df["True_Pathology"], df["Predicted_Pathology"], labels=pathology_names)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=pathology_names, yticklabels=pathology_names)
    plt.title("Confusion Matrix: True vs Clustered Pathology", fontsize=14)
    plt.ylabel("True Pathology (Ground Truth)")
    plt.xlabel("Predicted Pathology (Cluster)")
    
    out_img = "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/pathology_confusion_matrix.png"
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    print(f"Đã lưu biểu đồ Confusion Matrix vào {out_img}")

    # Generate UMAP Scatter Plot for Clustering
    import umap
    print("\nRunning UMAP to visualize the clustering...")
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    X_umap = reducer.fit_transform(X_scaled)
    
    plt.figure(figsize=(12, 8))
    # Scatter plot: Color = True Pathology, Style = Predicted Cluster
    sns.scatterplot(
        x=X_umap[:, 0], 
        y=X_umap[:, 1],
        hue=df["True_Pathology"],
        style=df["Predicted_Pathology"],
        palette="tab10",
        s=120,
        alpha=0.9
    )
    plt.title("Phân cụm Bệnh nhân (Clinical Metrics) - UMAP Projection\nMàu sắc: Bệnh lý thực tế (Ground Truth) | Hình dạng: Cụm Dự đoán (KMeans)", fontsize=13)
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle="--", alpha=0.5)
    
    out_scatter = "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/clinical_metrics_cluster_graph.png"
    plt.savefig(out_scatter, dpi=300, bbox_inches="tight")
    print(f"Đã lưu biểu đồ phân cụm Scatter Plot vào {out_scatter}")

if __name__ == "__main__":
    main()
