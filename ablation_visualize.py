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

def plot_labels_to_gif(labels, output_filename, fps=5):
    """Plot label sequence as GIF."""
    T, X, Y, Z = labels.shape
    
    # Pick a middle slice z for visualization (ACDC is usually ~10 slices, so index 5)
    z = Z // 2
    
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    
    cmap = ListedColormap(['black', 'red', 'green', 'blue'])
    
    img = ax.imshow(labels[0, :, :, z], cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
    ax.axis('off')
    
    def update(frame):
        img.set_data(labels[frame, :, :, z])
        ax.set_title(f"Time Frame {frame}", color='white')
        return [img]
        
    anim = FuncAnimation(fig, update, frames=T, blit=True)
    anim.save(output_filename, fps=fps, writer='pillow')
    plt.close()

if __name__ == "__main__":
    input_file = "/Users/xuanloc/Documents/NODE/NODEO-DIR/nodeo-test-set/patient105/results/bidirectional_merged/patient105/merged_labels_sequence.nii.gz"
    nii = nib.load(input_file)
    raw_labels = np.asarray(nii.dataobj)
    
    print("Running Scenario A: No sector correction, Contour smoothing ON")
    corrected_A, _, _ = correct_label_sequence(
        raw_labels,
        enable_sector_correction=False,
        enable_contour_smoothing=True,
        enforce_rv_myo_attachment=False, # Disable to isolate MYO
        enforce_edt_hole_filling=False,
    )
    plot_labels_to_gif(corrected_A, "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/scenario_A_no_sector_yes_smooth.gif")
    
    print("Running Scenario B: Sector correction ON, No contour smoothing")
    corrected_B, _, _ = correct_label_sequence(
        raw_labels,
        enable_sector_correction=True,
        enable_contour_smoothing=False,
        enforce_rv_myo_attachment=False, # Disable to isolate MYO
        enforce_edt_hole_filling=False,
    )
    plot_labels_to_gif(corrected_B, "/Users/xuanloc/.gemini/antigravity/brain/eb6e9b48-1d05-4f98-a04e-804e56edb81d/scenario_B_yes_sector_no_smooth.gif")
    
    print("Done. GIFs generated.")
