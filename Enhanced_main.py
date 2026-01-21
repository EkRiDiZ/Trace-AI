"""
TRACE-AI Enhanced Main Script
Improved decision logic, better visualization, and comprehensive reporting
"""

import matplotlib.pyplot as plt
import numpy as np
import os
from Enhanced_analyzers import (
    calculate_slope_score, 
    calculate_ela_score, 
    analyze_metadata,
    analyze_noise_consistency  # NEW!
)

# ============================================================================
# ENHANCED CONFIGURATION
# ============================================================================

class Config:
    """Centralized configuration with calibrated thresholds"""
    
    # Layer 1: Frequency Slope
    SLOPE_THRESHOLD = -1.57
    SLOPE_WEIGHT = 0.35
    
    # Layer 2: ELA
    ELA_THRESHOLD = 0.68
    ELA_WEIGHT = 0.35
    
    # Layer 3: Noise Consistency (NEW)
    NOISE_THRESHOLD = 0.3
    NOISE_WEIGHT = 0.30
    
    # Decision thresholds
    CONFIDENCE_HIGH = 0.75
    CONFIDENCE_MED = 0.50


# ============================================================================
# ENHANCED VISUAL REPORT GENERATOR
# ============================================================================

def generate_visual_report(image_path, slope_data, ela_data, meta_data, 
                          noise_data, final_verdict, confidence):
    """
    Enhanced visual report with 4 layers and confidence scoring.
    """
    slope, x_axis, y_axis, intercept = slope_data
    ela_score, ela_image = ela_data
    meta_status, meta_logs = meta_data
    noise_score, noise_verdict = noise_data
    
    # Setup enhanced figure
    fig = plt.figure(figsize=(16, 10))
    
    # Color-coded title based on verdict
    title_color = {
        'REAL': 'green',
        'FAKE': 'red',
        'SUSPICIOUS': 'orange',
        'UNCERTAIN': 'gray'
    }
    verdict_type = final_verdict.split('(')[0].strip()
    color = title_color.get(verdict_type, 'black')
    
    plt.suptitle(
        f"TRACE-AI Forensic Report: {final_verdict} (Confidence: {confidence:.1%})",
        fontsize=18, weight='bold', color=color
    )
    
    # ========== LAYER 1: FREQUENCY SLOPE ==========
    ax1 = plt.subplot2grid((3, 3), (0, 0), rowspan=2)
    ax1.set_title(f"Layer 1: Frequency Slope Analysis\nScore: {slope:.3f}", 
                  fontsize=11, weight='bold')
    ax1.set_xlabel("Frequency (log scale)", fontsize=9)
    ax1.set_ylabel("Power Spectral Density (log)", fontsize=9)
    
    # Plot data
    ax1.loglog(x_axis, y_axis, label='Texture Spectrum', 
               color='steelblue', alpha=0.6, linewidth=1.5)
    
    # Regression line
    fit_y = 10**(intercept + slope * np.log10(x_axis))
    line_color = 'green' if slope > Config.SLOPE_THRESHOLD else 'red'
    ax1.loglog(x_axis, fit_y, label=f'Slope: {slope:.3f}', 
               color=line_color, linewidth=3, linestyle='--')
    
    # Threshold indicator
    ax1.axhline(y=10**(intercept + Config.SLOPE_THRESHOLD * np.log10(np.mean(x_axis))), 
                color='orange', linestyle=':', alpha=0.5, label='Threshold')
    
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, which="both", alpha=0.3, linestyle=':')
    
    # Status box
    status_text = "✓ NATURAL" if slope > Config.SLOPE_THRESHOLD else "✗ SUSPICIOUS"
    box_color = 'lightgreen' if slope > Config.SLOPE_THRESHOLD else 'lightcoral'
    ax1.text(0.05, 0.05, f"{status_text}\nThreshold: {Config.SLOPE_THRESHOLD}", 
             transform=ax1.transAxes, fontsize=10, weight='bold',
             bbox=dict(facecolor=box_color, alpha=0.8, edgecolor='black', linewidth=2))
    
    # ========== LAYER 2: ELA HEATMAP ==========
    ax2 = plt.subplot2grid((3, 3), (0, 1), rowspan=2)
    ax2.set_title(f"Layer 2: Error Level Analysis\nScore: {ela_score:.3f}", 
                  fontsize=11, weight='bold')
    
    if ela_image is not None:
        ax2.imshow(ela_image)
        ax2.axis('off')
        
        # Color-coded border
        border_color = 'green' if ela_score < Config.ELA_THRESHOLD else 'red'
        for spine in ax2.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(4)
        
        # Status overlay
        status_text = "✓ CONSISTENT" if ela_score < Config.ELA_THRESHOLD else "✗ IRREGULAR"
        box_color = 'lightgreen' if ela_score < Config.ELA_THRESHOLD else 'lightcoral'
        ax2.text(0.05, 0.95, f"{status_text}\nThreshold: {Config.ELA_THRESHOLD}", 
                transform=ax2.transAxes, fontsize=10, weight='bold',
                verticalalignment='top',
                bbox=dict(facecolor=box_color, alpha=0.9, edgecolor='black', linewidth=2))
    else:
        ax2.text(0.5, 0.5, 'ELA Analysis Failed', 
                ha='center', va='center', fontsize=12, color='red')
        ax2.axis('off')
    
    # ========== LAYER 3: NOISE CONSISTENCY (NEW) ==========
    ax3 = plt.subplot2grid((3, 3), (0, 2), rowspan=2)
    ax3.set_title(f"Layer 3: Noise Consistency\nScore: {noise_score:.3f}", 
                  fontsize=11, weight='bold')
    ax3.axis('off')
    
    # Gauge visualization
    from matplotlib.patches import Wedge
    
    # Background arc
    wedge_bg = Wedge((0.5, 0.5), 0.4, 0, 180, width=0.1, 
                     facecolor='lightgray', transform=ax3.transAxes)
    ax3.add_patch(wedge_bg)
    
    # Score indicator (angle based on score)
    angle = 180 * min(noise_score / 1.0, 1.0)  # Scale to 0-180
    gauge_color = 'green' if noise_score > Config.NOISE_THRESHOLD else 'red'
    wedge_score = Wedge((0.5, 0.5), 0.4, 0, angle, width=0.1,
                        facecolor=gauge_color, alpha=0.7, transform=ax3.transAxes)
    ax3.add_patch(wedge_score)
    
    # Labels
    ax3.text(0.5, 0.3, f"{noise_verdict}", ha='center', va='center',
             transform=ax3.transAxes, fontsize=10, weight='bold')
    ax3.text(0.1, 0.55, 'Uniform', ha='center', va='center',
             transform=ax3.transAxes, fontsize=8, style='italic')
    ax3.text(0.9, 0.55, 'Natural', ha='center', va='center',
             transform=ax3.transAxes, fontsize=8, style='italic')
    
    # ========== METADATA TEXT BOX ==========
    ax_meta = plt.subplot2grid((3, 3), (2, 0), colspan=3)
    ax_meta.axis('off')
    
    # Format metadata report
    report_text = f"═══ LAYER 0: METADATA FORENSICS ═══\n"
    report_text += f"STATUS: {meta_status}\n\n"
    report_text += "FINDINGS:\n"
    
    # Limit to most important logs
    for i, log in enumerate(meta_logs[:15]):  # Show max 15 lines
        report_text += f"  • {log}\n"
    
    if len(meta_logs) > 15:
        report_text += f"  ... and {len(meta_logs) - 15} more entries\n"
    
    # Draw text box
    ax_meta.text(0.02, 0.95, report_text, fontsize=9, fontfamily='monospace',
                 verticalalignment='top', 
                 bbox=dict(facecolor='#f9f9f9', alpha=1.0, 
                          edgecolor='black', linewidth=1, pad=15))
    
    # Save and display
    output_file = "forensic_report.png"
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n[✓] Visual report saved: {output_file}")
    plt.show()


# ============================================================================
# ENHANCED DECISION ENGINE
# ============================================================================

def calculate_verdict(meta_status, slope, ela_score, noise_score):
    """
    Advanced weighted scoring system for final verdict.
    
    Returns:
        verdict (str): Final determination
        confidence (float): Confidence level (0-1)
    """
    
    # IMMEDIATE METADATA VERDICT
    if "FAKE" in meta_status:
        return f"FAKE (Metadata Signature: {meta_status})", 1.0
    
    # PHYSICS-BASED SCORING
    scores = []
    
    # Layer 1: Slope
    is_slope_natural = slope > Config.SLOPE_THRESHOLD
    slope_contribution = Config.SLOPE_WEIGHT if is_slope_natural else -Config.SLOPE_WEIGHT
    scores.append(slope_contribution)
    
    # Layer 2: ELA
    is_ela_natural = ela_score < Config.ELA_THRESHOLD
    ela_contribution = Config.ELA_WEIGHT if is_ela_natural else -Config.ELA_WEIGHT
    scores.append(ela_contribution)
    
    # Layer 3: Noise Consistency
    is_noise_natural = noise_score > Config.NOISE_THRESHOLD
    noise_contribution = Config.NOISE_WEIGHT if is_noise_natural else -Config.NOISE_WEIGHT
    scores.append(noise_contribution)
    
    # Calculate final score (-1 to +1 range)
    final_score = sum(scores)
    
    # Convert to confidence (0 to 1)
    confidence = abs(final_score)
    
    # Determine verdict based on score and confidence
    if final_score > Config.CONFIDENCE_HIGH:
        verdict = "REAL (High Confidence)"
    elif final_score > Config.CONFIDENCE_MED:
        verdict = "REAL (Medium Confidence)"
    elif final_score > 0:
        verdict = "LIKELY REAL (Low Confidence)"
    elif final_score > -Config.CONFIDENCE_MED:
        verdict = "SUSPICIOUS (Inconclusive)"
    elif final_score > -Config.CONFIDENCE_HIGH:
        verdict = "LIKELY FAKE (Medium Confidence)"
    else:
        verdict = "FAKE (High Confidence)"
    
    # Metadata suspicion modifier
    if "SUSPICIOUS" in meta_status and "FAKE" not in verdict:
        verdict += " ⚠️ Metadata Warning"
    
    return verdict, confidence


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def analyze_image(image_path):
    """
    Enhanced main analysis pipeline with comprehensive reporting.
    """
    print("\n" + "="*60)
    print("           TRACE-AI FORENSIC ANALYSIS v2.0")
    print("="*60)
    print(f"Target: {image_path}")
    print("="*60 + "\n")
    
    # Validate file
    if not os.path.exists(image_path):
        print(f"[✗] ERROR: File not found: {image_path}")
        print("    Please check the path and filename.")
        return
    
    # Progress tracking
    print("[1/4] Analyzing metadata...")
    meta_status, meta_logs = analyze_metadata(image_path)
    print(f"      └─ Result: {meta_status}")
    
    print("\n[2/4] Computing frequency slope...")
    slope, x_axis, y_axis, intercept = calculate_slope_score(image_path)
    slope_status = "NATURAL" if slope > Config.SLOPE_THRESHOLD else "SUSPICIOUS"
    print(f"      └─ Slope: {slope:.4f} [{slope_status}]")
    
    print("\n[3/4] Running ELA analysis...")
    ela_score, ela_image = calculate_ela_score(image_path)
    ela_status = "CONSISTENT" if ela_score < Config.ELA_THRESHOLD else "IRREGULAR"
    print(f"      └─ ELA Score: {ela_score:.4f} [{ela_status}]")
    
    print("\n[4/4] Analyzing noise consistency...")
    noise_score, noise_verdict = analyze_noise_consistency(image_path)
    print(f"      └─ Noise: {noise_score:.4f} [{noise_verdict}]")
    
    # Calculate final verdict
    verdict, confidence = calculate_verdict(meta_status, slope, ela_score, noise_score)
    
    # Display results
    print("\n" + "="*60)
    print("                    FINAL VERDICT")
    print("="*60)
    print(f"\n>>> {verdict}")
    print(f">>> Confidence Level: {confidence:.1%}\n")
    print("="*60)
    
    # Detailed breakdown
    print("\nDETAILED BREAKDOWN:")
    print(f"  Layer 0 (Metadata):  {meta_status}")
    print(f"  Layer 1 (Slope):     {slope:.4f} (Threshold: {Config.SLOPE_THRESHOLD})")
    print(f"  Layer 2 (ELA):       {ela_score:.4f} (Threshold: {Config.ELA_THRESHOLD})")
    print(f"  Layer 3 (Noise):     {noise_score:.4f} (Threshold: {Config.NOISE_THRESHOLD})")
    
    # Generate visual report
    if slope != 0 and ela_image is not None:
        print("\n[✓] Generating visual report...")
        generate_visual_report(
            image_path,
            (slope, x_axis, y_axis, intercept),
            (ela_score, ela_image),
            (meta_status, meta_logs),
            (noise_score, noise_verdict),
            verdict,
            confidence
        )
    else:
        print("\n[✗] Visual report generation failed (missing data)")
    
    print("\n" + "="*60)
    print("Analysis complete. Thank you for using TRACE-AI v2.0")
    print("="*60 + "\n")


# ============================================================================
# BATCH PROCESSING (NEW FEATURE)
# ============================================================================

def analyze_batch(image_folder):
    """
    Analyze all images in a folder and generate summary report.
    """
    import glob
    
    supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    
    for fmt in supported_formats:
        image_files.extend(glob.glob(os.path.join(image_folder, fmt)))
    
    if not image_files:
        print(f"[✗] No images found in {image_folder}")
        return
    
    print(f"\n[✓] Found {len(image_files)} images. Starting batch analysis...\n")
    
    results = []
    for i, img_path in enumerate(image_files, 1):
        print(f"\n{'='*60}")
        print(f"Processing {i}/{len(image_files)}: {os.path.basename(img_path)}")
        print(f"{'='*60}")
        
        try:
            # Run analysis (silent mode)
            meta_status, _ = analyze_metadata(img_path)
            slope, _, _, _ = calculate_slope_score(img_path)
            ela_score, _ = calculate_ela_score(img_path)
            noise_score, _ = analyze_noise_consistency(img_path)
            
            verdict, confidence = calculate_verdict(meta_status, slope, ela_score, noise_score)
            
            results.append({
                'file': os.path.basename(img_path),
                'verdict': verdict,
                'confidence': confidence
            })
            
            print(f"Result: {verdict} ({confidence:.1%})")
            
        except Exception as e:
            print(f"[✗] Error processing {img_path}: {e}")
            results.append({
                'file': os.path.basename(img_path),
                'verdict': 'ERROR',
                'confidence': 0
            })
    
    # Summary report
    print("\n" + "="*60)
    print("              BATCH ANALYSIS SUMMARY")
    print("="*60)
    
    for r in results:
        print(f"{r['file']:40s} | {r['verdict']:30s} | {r['confidence']:.1%}")
    
    print("="*60 + "\n")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Single image analysis
    target_image = "images/UnniFake.png"
    analyze_image(target_image)
    
    # Uncomment for batch analysis:
    # analyze_batch("images/")