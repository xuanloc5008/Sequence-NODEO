import pandas as pd
import numpy as np
import glob
import os

def compute_global_strains(patient_dir):
    csv_path = os.path.join(patient_dir, "mechanics", "myo_sector_strain.csv")
    if not os.path.exists(csv_path):
        return None
    
    df = pd.read_csv(csv_path)
    
    # Calculate GRS, GCS, GLS per frame
    # Group by frame_index and take the mean of E_rr_mean, E_cc_mean, E_ll_mean
    global_df = df.groupby('frame_index').agg({
        'E_rr_mean': 'mean',
        'E_cc_mean': 'mean',
        'E_ll_mean': 'mean'
    }).reset_index()
    
    # Peak strains are usually the minimum for LS and CS (most negative, i.e., shortening), and maximum for RS (thickening)
    peak_GLS = global_df['E_ll_mean'].min() * 100
    peak_GCS = global_df['E_cc_mean'].min() * 100
    peak_GRS = global_df['E_rr_mean'].max() * 100
    
    return {
        'patient': os.path.basename(patient_dir),
        'GLS': peak_GLS,
        'GCS': peak_GCS,
        'GRS': peak_GRS
    }

patient_dirs = glob.glob("/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set/patient*")
results = []
for pdir in patient_dirs:
    res = compute_global_strains(pdir)
    if res:
        results.append(res)

res_df = pd.DataFrame(results)
print(f"Computed strains for {len(results)} patients.")
print(f"Mean GLS: {res_df['GLS'].mean():.2f} ± {res_df['GLS'].std():.2f} %")
print(f"Mean GCS: {res_df['GCS'].mean():.2f} ± {res_df['GCS'].std():.2f} %")
print(f"Mean GRS: {res_df['GRS'].mean():.2f} ± {res_df['GRS'].std():.2f} %")

# Show Patient 105
p105 = res_df[res_df['patient'] == 'patient105']
print("\nPatient 105:")
print(p105)
