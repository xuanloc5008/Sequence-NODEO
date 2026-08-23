import os
import pandas as pd
import numpy as np
from classify_acdc_pathology import load_dataset
import warnings
warnings.filterwarnings('ignore')

def classify_patient(row):
    """
    Rule-based classification for ACDC Pathology based on standard clinical metrics.
    Classes: NOR, MINF, DCM, HCM, RV.
    """
    lvef = row.get('LVEF', 0)
    lv_edv = row.get('LV_EDV', 0)
    myo_mass = row.get('MYO_Mass', 0)
    rv_disp = row.get('RV_Global_Disp', 0)
    rv_area = row.get('RV_Area_Change_Max', 0)
    
    # 1. Hypertrophic Cardiomyopathy (HCM)
    # High myocardial mass, preserved or high ejection fraction
    if myo_mass > 135 and lvef >= 50:
        return "HCM"
        
    # 2. Dilated Cardiomyopathy (DCM)
    # Severely depressed ejection fraction, dilated LV volume
    if lvef < 45 and lv_edv > 160000:
        return "DCM"
        
    # 3. Myocardial Infarction (MINF)
    # Depressed ejection fraction, but LV is not as dilated as DCM
    if lvef < 45 and lv_edv <= 160000:
        return "MINF"
        
    # 4. Abnormal Right Ventricle (RV)
    # Normal LV function but abnormal RV metrics (high RV volume/area change or poor RV displacement)
    # Assuming lower RV area change or abnormal displacement compared to cohort means RV pathology
    # In absence of exact RV EDV, we use a heuristic on RV displacement if it's very low or high
    if rv_disp < -8.0 or rv_area > 5000:  # Thresholds can be tuned
        # Note: ACDC RV cases typically have normal LV but abnormal RV volumes.
        # If LVEF is normal and Mass is normal, but they don't fit NOR perfectly.
        return "RV"
        
    # 5. Normal (NOR)
    # Good LVEF, normal mass, normal LV EDV
    if lvef >= 50 and myo_mass <= 135 and lv_edv < 160000:
        return "NOR"
        
    # Fallback for ambiguous cases
    return "NOR (Ambiguous)"

def main():
    data_dir = "./nodeo-test-set"
    print(f"Loading clinical metrics from {data_dir}...")
    df = load_dataset(data_dir)
    
    if df.empty:
        print("No data found!")
        return
        
    print(f"Extracted features for {len(df)} patients.")
    
    # Apply Classification Rules
    df["Predicted_Pathology"] = df.apply(classify_patient, axis=1)
    
    # Print Distribution
    dist = df["Predicted_Pathology"].value_counts()
    print("\n=== KẾT QUẢ PHÂN LOẠI BỆNH LÝ (RULE-BASED) ===")
    for path, count in dist.items():
        print(f"  - {path}: {count} bệnh nhân")
        
    # Save to CSV
    out_csv = "patient_pathology_classification.csv"
    columns_to_save = ["patient_id", "Predicted_Pathology", "LVEF", "LV_EDV", "MYO_Mass"]
    
    # Add RV metrics if available
    if "RV_Global_Disp" in df.columns:
        columns_to_save.append("RV_Global_Disp")
    if "RV_Area_Change_Max" in df.columns:
        columns_to_save.append("RV_Area_Change_Max")
        
    df[columns_to_save].to_csv(out_csv, index=False)
    print(f"\nĐã lưu kết quả phân loại chi tiết vào file: {out_csv}")
    
    # Print a few examples
    print("\nVí dụ một số bệnh nhân:")
    print(df[columns_to_save].head(10).to_string(index=False))

if __name__ == "__main__":
    main()
