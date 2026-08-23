import os
import sys
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
import warnings

# Temporarily append path to import AblationSectorCorrect
sys.path.append("/Users/xuanloc/Documents/NODE/NODEO-DIR")
from AblationSectorCorrect import correct_label_sequence

warnings.filterwarnings("ignore")
os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"

def plot_side_by_side(labels_A, labels_B, output_filename, fps=5):
    T, X, Y, Z = labels_A.shape
    z = Z // 2
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig.patch.set_facecolor('black')
    ax1.set_facecolor('black')
    ax2.set_facecolor('black')
    
    cmap = ListedColormap(['black', 'red', 'green', 'blue'])
    
    img1 = ax1.imshow(labels_A[0, :, :, z], cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
    ax1.axis('off')
    
    img2 = ax2.imshow(labels_B[0, :, :, z], cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
    ax2.axis('off')
    
    def update(frame):
        img1.set_data(labels_A[frame, :, :, z])
        ax1.set_title(f"A: No Sector, Yes Smooth (Frame {frame})", color='white')
        
        img2.set_data(labels_B[frame, :, :, z])
        ax2.set_title(f"B: Yes Sector, No Smooth (Frame {frame})", color='white')
        
        return [img1, img2]
        
    anim = FuncAnimation(fig, update, frames=T, blit=True)
    anim.save(output_filename, fps=fps, writer='pillow')
    plt.close()

if __name__ == "__main__":
    input_file = "/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set/patient105/results/bidirectional_merged/patient105/merged_labels_sequence.nii.gz"
    nii = nib.load(input_file)
    raw_labels = np.asarray(nii.dataobj)
    
    corrected_A, _, _ = correct_label_sequence(
        raw_labels,
        enable_sector_correction=False,
        enable_contour_smoothing=True,
        enforce_rv_myo_attachment=False,
        enforce_edt_hole_filling=False,
    )
    
    corrected_B, _, _ = correct_label_sequence(
        raw_labels,
        enable_sector_correction=True,
        enable_contour_smoothing=False,
        enforce_rv_myo_attachment=False,
        enforce_edt_hole_filling=False,
    )
    
    plot_side_by_side(corrected_A, corrected_B, "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/ablation_side_by_side_patient105.gif")
