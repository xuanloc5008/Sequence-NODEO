import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def compute_global_strains(patient_dir):
    csv_path = os.path.join(patient_dir, "mechanics", "myo_sector_strain.csv")
    if not os.path.exists(csv_path):
        return None
    
    df = pd.read_csv(csv_path)
    global_df = df.groupby('frame_index').agg({
        'E_rr_mean': 'mean',
        'E_cc_mean': 'mean',
        'E_ll_mean': 'mean'
    }).reset_index()
    
    peak_GLS = global_df['E_ll_mean'].min() * 100
    peak_GCS = global_df['E_cc_mean'].min() * 100
    peak_GRS = global_df['E_rr_mean'].max() * 100
    
    return {
        'Patient': os.path.basename(patient_dir),
        'GLS': peak_GLS,
        'GCS': peak_GCS,
        'GRS': peak_GRS
    }

def main():
    patient_dirs = glob.glob("/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set/patient*")
    results = []
    for pdir in patient_dirs:
        res = compute_global_strains(pdir)
        if res:
            results.append(res)
            
    df = pd.DataFrame(results)
    
    # Drop rows with NaNs just in case
    df = df.dropna()
    
    # Since GLS is mostly ~0 and noisy, GCS and GRS are the main functional markers
    X = df[['GLS', 'GCS', 'GRS']]
    
    # Scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means clustering (let's use k=3 representing different severity levels)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Get unscaled centroids for interpretation
    centroids = df.groupby('Cluster')[['GLS', 'GCS', 'GRS']].mean().reset_index()
    counts = df.groupby('Cluster').size().reset_index(name='Count')
    cluster_summary = pd.merge(centroids, counts, on='Cluster')
    
    # Sort clusters by GCS (from most negative/best to least negative/worst)
    cluster_summary = cluster_summary.sort_values('GCS').reset_index(drop=True)
    # Remap cluster IDs so Cluster 0 is best function, 2 is worst
    remap_dict = {old_id: new_id for new_id, old_id in enumerate(cluster_summary['Cluster'])}
    df['Cluster'] = df['Cluster'].map(remap_dict)
    cluster_summary['Cluster'] = cluster_summary['Cluster'].map(remap_dict)
    cluster_summary = cluster_summary.sort_values('Cluster')
    
    # Visualization: 2D scatter plot of GCS vs GRS (since GLS is ~0)
    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=df, x='GCS', y='GRS', hue='Cluster', palette='viridis', s=100, alpha=0.8)
    
    # Plot centroids
    for _, row in cluster_summary.iterrows():
        plt.scatter(row['GCS'], row['GRS'], color='red', marker='X', s=200)
        plt.text(row['GCS'] + 0.5, row['GRS'], f"Cluster {int(row['Cluster'])}", color='red', fontsize=12, weight='bold')
    
    plt.title("Patient Clustering based on Myocardial Strain (GCS vs GRS)", fontsize=16)
    plt.xlabel("Global Circumferential Strain (GCS) [%] - Lower is better", fontsize=12)
    plt.ylabel("Global Radial Strain (GRS) [%] - Higher is better", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Reverse X axis so "better" (more negative) is on the right, matching clinical standard
    plt.gca().invert_xaxis()
    
    out_img = "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/strain_clusters.png"
    plt.savefig(out_img, dpi=300, bbox_inches='tight')
    plt.close()
    
    print("--- CLUSTER SUMMARY ---")
    print(cluster_summary.to_string(index=False))
    print("\nImage saved to:", out_img)
    
    # Print patient allocation
    for c in sorted(df['Cluster'].unique()):
        patients = df[df['Cluster'] == c]['Patient'].tolist()
        print(f"\nCluster {c} Patients ({len(patients)}):")
        # print first 5 to keep log short
        print(", ".join(patients[:10]) + ("..." if len(patients)>10 else ""))

if __name__ == '__main__':
    main()
