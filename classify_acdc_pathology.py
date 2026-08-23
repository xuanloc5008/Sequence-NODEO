import argparse
import glob
import os
import csv
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, silhouette_score
from sklearn.model_selection import cross_val_score

def extract_features_for_patient(patient_dir):
    patient_id = os.path.basename(patient_dir)
    features = {"patient_id": patient_id}
    
    # 1. Cycle Recovery / Volumes
    recovery_csv = os.path.join(patient_dir, "mechanics", "cycle_recovery_metrics.csv")
    if os.path.exists(recovery_csv):
        df = pd.read_csv(recovery_csv)
        if not df.empty:
            myo_ed = df["myo_volume_ed_mm3"].values[0]
            lv_ed = df["lv_volume_ed_mm3"].values[0]
            lv_es = df["lv_volume_last_mm3"].values[0]
            lvef = (lv_ed - lv_es) / lv_ed * 100 if lv_ed > 0 else 0.0
            
            features["LV_EDV"] = lv_ed
            features["LV_ESV"] = lv_es
            features["LVEF"] = lvef
            features["MYO_Mass"] = myo_ed * 1.05 / 1000.0 # g
            
    # 2. RV Volumes (if available from mechanics summary)
    rv_csv = os.path.join(patient_dir, "mechanics", "rv_regional_mechanics.csv")
    if os.path.exists(rv_csv):
        df = pd.read_csv(rv_csv)
        if not df.empty and "area_change_mm2" in df.columns:
            # Proxy for RV function based on 2D regional area
            features["RV_Area_Change_Max"] = df["area_change_mm2"].abs().max()
            features["RV_Inward_Disp_Max"] = df["inward_disp_mm"].abs().max()
            
    # 3. Peak Strains & Kinematics from Time-To-Peak
    ttp_csv = os.path.join(patient_dir, "mechanics", "time_to_peak.csv")
    if os.path.exists(ttp_csv):
        df = pd.read_csv(ttp_csv)
        
        # MYO Strains
        for metric in ["E_cc", "E_rr", "E_ll"]:
            myo_vals = df[(df["structure"] == "myo") & (df["metric"] == metric)]["peak_value"]
            if not myo_vals.empty:
                features[f"MYO_Global_{metric}"] = myo_vals.mean()
                
        # RV Displacements
        rv_disp = df[(df["structure"] == "rv") & (df["metric"] == "inward_disp_mm")]["peak_value"]
        if not rv_disp.empty:
            features["RV_Global_Disp"] = rv_disp.mean()
            
    return features


def load_dataset(data_dir):
    patient_dirs = sorted(glob.glob(os.path.join(data_dir, "patient*")))
    all_features = []
    
    for pdir in patient_dirs:
        feat = extract_features_for_patient(pdir)
        if len(feat) > 1: # more than just ID
            all_features.append(feat)
            
    df = pd.DataFrame(all_features).fillna(0) # Simple imputation for missing features
    return df


def main():
    parser = argparse.ArgumentParser(description="Pathology Classification based on Cardiac Biomarkers")
    parser.add_argument("--data_dir", type=str, default="./nodeo-test-set", help="Directory containing patient result folders")
    parser.add_argument("--labels_csv", type=str, default=None, help="Optional ground-truth CSV (patient_id, pathology)")
    args = parser.parse_args()

    print(f"Extracting biomarkers from {args.data_dir}...")
    df = load_dataset(args.data_dir)
    
    if df.empty:
        print("No valid mechanics data found. Please run the mechanics pipeline first.")
        return
        
    print(f"Extracted {len(df)} patients with {len(df.columns)-1} features.")
    
    # Separate features
    X = df.drop(columns=["patient_id"])
    patient_ids = df["patient_id"]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if args.labels_csv and os.path.exists(args.labels_csv):
        print(f"Loading ground truth from {args.labels_csv}...")
        labels_df = pd.read_csv(args.labels_csv)
        df = df.merge(labels_df, on="patient_id", how="inner")
        
        y = df["pathology"] # Assuming column name is 'pathology'
        X_train = scaler.transform(df.drop(columns=["patient_id", "pathology"]))
        
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        scores = cross_val_score(clf, X_train, y, cv=5)
        print("Random Forest 5-fold CV Accuracy: %0.2f (+/- %0.2f)" % (scores.mean(), scores.std() * 2))
        
        clf.fit(X_train, y)
        importances = clf.feature_importances_
        print("\nTop 5 Important Features for Classification:")
        feat_imp = sorted(zip(X.columns, importances), key=lambda x: x[1], reverse=True)
        for f, imp in feat_imp[:5]:
            print(f"  {f}: {imp:.4f}")
            
    else:
        print("\nNo ground-truth labels provided. Performing unsupervised Pathology Discovery (K-Means Clustering).")
        print("Assuming 5 pathology groups (e.g., ACDC: NOR, MINF, DCM, HCM, RV).")
        
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        df["Predicted_Pathology_Cluster"] = clusters
        score = silhouette_score(X_scaled, clusters)
        print(f"Clustering Silhouette Score: {score:.3f}")
        
        # Save output
        out_csv = "predicted_pathology_clusters.csv"
        df[["patient_id", "Predicted_Pathology_Cluster"]].to_csv(out_csv, index=False)
        print(f"\nSaved predicted cluster assignments to {out_csv}")
        
        print("\nCluster Centroids Overview (Scaled Features):")
        centroids = scaler.inverse_transform(kmeans.cluster_centers_)
        centroid_df = pd.DataFrame(centroids, columns=X.columns)
        centroid_df.index.name = "Cluster"
        print(centroid_df[["LVEF", "LV_EDV", "MYO_Mass", "MYO_Global_E_cc"]].round(2))

if __name__ == "__main__":
    main()
