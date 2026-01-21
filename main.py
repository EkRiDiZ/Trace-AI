import matplotlib.pyplot as plt
import numpy as np
import os
from analyzers import calculate_slope_score, calculate_ela_score, analyze_metadata

# --- CONFIGURATION ---
SLOPE_THRESHOLD = -1.57
ELA_THRESHOLD = 0.68

def generate_visual_report(image_path, slope_data, ela_data, meta_data, final_verdict):
    slope, x_axis, y_axis, intercept = slope_data
    ela_score, ela_image = ela_data
    meta_status, meta_logs = meta_data

    # 1. Setup Figure (Height increased to 9 to fit text)
    fig = plt.figure(figsize=(14, 9))
    plt.suptitle(f"TRACE-AI Forensic Report: {final_verdict}", fontsize=16, weight='bold')

    # 2. FREQUENCY SLOPE GRAPH (Top Left)
    ax1 = plt.subplot2grid((3, 2), (0, 0), rowspan=2)
    ax1.set_title(f"Layer 1: Frequency Slope (Score: {slope:.2f})")
    ax1.set_xlabel("Frequency (log)")
    ax1.set_ylabel("Power (log)")
    
    ax1.loglog(x_axis, y_axis, label='Texture Power', color='blue', alpha=0.5)
    
    # Regression Line
    fit_y = 10**(intercept + slope * np.log10(x_axis))
    color = 'green' if slope > SLOPE_THRESHOLD else 'red'
    ax1.loglog(x_axis, fit_y, label=f'Slope: {slope:.2f}', color=color, linewidth=3, linestyle='--')
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)
    ax1.text(0.05, 0.05, f"Threshold: {SLOPE_THRESHOLD}", transform=ax1.transAxes, bbox=dict(facecolor='white', alpha=0.8))

    # 3. ELA HEATMAP (Top Right)
    ax2 = plt.subplot2grid((3, 2), (0, 1), rowspan=2)
    ax2.set_title(f"Layer 2: ELA Noise Map (Score: {ela_score:.2f})")
    ax2.imshow(ela_image)
    ax2.axis('off')
    
    ela_color = 'green' if ela_score < ELA_THRESHOLD else 'red'
    for spine in ax2.spines.values():
        spine.set_edgecolor(ela_color)
        spine.set_linewidth(3)

    # 4. METADATA TEXT BOX (Bottom Row)
    ax_text = plt.subplot2grid((3, 2), (2, 0), colspan=2)
    ax_text.axis('off')
    
    # Format the log text
    report_text = f"--- LAYER 0: METADATA ANALYSIS ---\n"
    report_text += f"STATUS: {meta_status}\n\n"
    report_text += "LOGS:\n"
    for log in meta_logs:
        report_text += f" > {log}\n"
        
    # Draw text box
    ax_text.text(0.02, 0.8, report_text, fontsize=11, fontfamily='monospace', 
                 verticalalignment='top', bbox=dict(facecolor='#f5f5f5', alpha=1.0, pad=10))

    # Save and Show
    output_file = "report.png"
    plt.tight_layout()
    plt.savefig(output_file)
    print(f"\n[INFO] Visual report saved to: {output_file}")
    plt.show()

def analyze_image(image_path):
    print(f"\n=== TRACE-AI FORENSIC ANALYSIS ===")
    print(f"Target: {image_path}")
    print("=" * 40)
    
    # CHECK IF FILE EXISTS
    if not os.path.exists(image_path):
        print(f"[ERROR] File not found: {image_path}")
        print("Please check the path and filename.")
        return

    # 1. Run Metadata Analysis
    meta_status, meta_logs = analyze_metadata(image_path)
    print(f"L0 Metadata: {meta_status}")
    
    # 2. Run Physics Analysis
    slope, x_axis, y_axis, intercept = calculate_slope_score(image_path)
    ela_score, ela_image = calculate_ela_score(image_path)
    
    print(f"L1 Slope:    {slope:.4f} (Threshold: {SLOPE_THRESHOLD})")
    print(f"L2 ELA:      {ela_score:.4f} (Threshold: {ELA_THRESHOLD})")
    
    # 3. Decision Logic (Heirarchy: Metadata > Physics)
    is_slope_real = slope > SLOPE_THRESHOLD
    is_ela_real = ela_score < ELA_THRESHOLD
    
    verdict = "UNCERTAIN"
    
    # Immediate Fail if Metadata has specific AI signatures
    if "FAKE" in meta_status:
        verdict = "FAKE (Metadata Signature)"
        print(">>> CONCLUSION: DEFINITELY FAKE (Metadata Found)")
    elif is_slope_real and is_ela_real:
        verdict = "REAL (Natural)"
        print(">>> CONCLUSION: PROBABLY REAL")
    elif not is_slope_real and not is_ela_real:
        verdict = "FAKE (Physics Artifacts)"
        print(">>> CONCLUSION: PROBABLY FAKE")
    else:
        verdict = "SUSPICIOUS (Mixed Results)"
        print(">>> CONCLUSION: INCONCLUSIVE")
        
    print("=" * 40)

    # 4. Generate Report
    if slope != 0 and ela_image is not None:
        generate_visual_report(
            image_path, 
            (slope, x_axis, y_axis, intercept), 
            (ela_score, ela_image),
            (meta_status, meta_logs),
            verdict
        )

if __name__ == "__main__":
    # Point this to your test image
    target_image = "images/real test.png" 
    analyze_image(target_image)