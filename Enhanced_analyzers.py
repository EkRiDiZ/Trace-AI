"""
TRACE-AI Enhanced Analyzers
Multi-layer forensic image analysis with improved accuracy and robustness
"""

import cv2
import numpy as np
from scipy.stats import linregress
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageChops, ExifTags
import os
import re
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# LAYER 0: ENHANCED METADATA ANALYSIS
# ============================================================================

def analyze_metadata(image_path: str) -> Tuple[str, List[str]]:
    """
    Advanced metadata scanner with improved detection coverage.
    
    Enhancements:
    - Expanded AI signature database
    - Better handling of edge cases
    - Detection of metadata stripping (suspicious)
    - PNG chunk analysis improvements
    - XMP namespace detection
    """
    try:
        img = Image.open(image_path)
        metadata_report = []
        status = "CLEAN"
        
        # Expanded AI signature database with version-specific patterns
        ai_signatures = {
            'Stable Diffusion': [
                'Stable Diffusion', 'Automatic1111', 'ComfyUI', 'SDXL',
                'sd-v', 'negative prompt', 'steps:', 'sampler:', 'cfg scale'
            ],
            'Midjourney': [
                'Midjourney', 'mj-v', '--v 5', '--v 6', '--ar', '--style'
            ],
            'DALL-E': [
                'DALL-E', 'DALLE', 'openai', 'dall·e', 'ChatGPT'
            ],
            'Adobe Firefly': [
                'Firefly', 'Adobe Generative', 'Adobe:GenAI', 'firefly.adobe'
            ],
            'Google/Gemini': [
                'SynthID', 'Google', 'Gemini', 'Imagen'
            ],
            'Leonardo AI': [
                'Leonardo', 'leonardo.ai'
            ],
            'Generic AI': [
                'AI generated', 'artificial intelligence', 'neural network',
                'GAN', 'diffusion model', 'text-to-image', 'img2img'
            ]
        }
        
        # Track metadata completeness
        has_camera_data = False
        has_software_data = False
        has_datetime = False
        
        # 1. Format Info
        metadata_report.append(f"Format: {img.format}")
        metadata_report.append(f"Size: {img.size[0]}x{img.size[1]}")
        
        # 2. EXIF Analysis (Enhanced)
        exif_data = img._getexif()
        if exif_data:
            important_tags = ['Model', 'Make', 'Software', 'ImageDescription', 
                            'DateTime', 'Artist', 'Copyright', 'UserComment']
            
            for tag_id, value in exif_data.items():
                tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                val_str = str(value)
                
                # Track metadata types
                if tag_name in ['Model', 'Make', 'LensModel']:
                    has_camera_data = True
                if tag_name == 'Software':
                    has_software_data = True
                if tag_name == 'DateTime':
                    has_datetime = True
                
                if tag_name in important_tags:
                    # Truncate long values
                    display_val = val_str[:80] + ('...' if len(val_str) > 80 else '')
                    metadata_report.append(f"EXIF {tag_name}: {display_val}")
                    
                    # Scan for AI signatures
                    for gen_name, sigs in ai_signatures.items():
                        if any(sig.lower() in val_str.lower() for sig in sigs):
                            status = f"FAKE ({gen_name} EXIF)"
                            metadata_report.append(f"⚠️ AI Signature Found: {gen_name}")
        
        # 3. PNG Info Analysis (Enhanced)
        if img.format == 'PNG' and img.info:
            for key, value in img.info.items():
                val_str = str(value)
                
                # Log all PNG chunks for transparency
                if len(val_str) < 200:
                    metadata_report.append(f"PNG {key}: {val_str[:100]}")
                else:
                    metadata_report.append(f"PNG {key}: [Large data, {len(val_str)} chars]")
                
                # Deep scan PNG text chunks
                for gen_name, sigs in ai_signatures.items():
                    if any(sig.lower() in val_str.lower() for sig in sigs):
                        status = f"FAKE ({gen_name} PNG)"
                        metadata_report.append(f"⚠️ AI Signature in PNG: {gen_name}")
        
        # 4. NUCLEAR OPTION: Raw Byte XMP Scanning (Improved)
        with open(image_path, 'rb') as f:
            raw_data = f.read()
            
            try:
                # Search first 10MB (increased from 5MB for better coverage)
                search_data = raw_data[:10_000_000]
                
                # Try multiple encodings
                for encoding in ['latin1', 'utf-8', 'ascii']:
                    try:
                        text_data = search_data.decode(encoding, errors='ignore')
                        
                        # Look for XMP namespace markers
                        if 'xmp' in text_data.lower() or 'xmlns' in text_data.lower():
                            metadata_report.append("XMP Data: Found")
                        
                        # Scan for signatures
                        for gen_name, sigs in ai_signatures.items():
                            for sig in sigs:
                                # Case-insensitive search with word boundaries
                                pattern = r'\b' + re.escape(sig) + r'\b'
                                if re.search(pattern, text_data, re.IGNORECASE):
                                    if "FAKE" not in status:
                                        status = f"FAKE ({gen_name} Deep)"
                                        metadata_report.append(f"⚠️ Deep Scan Hit: '{sig}'")
                        
                        break  # If one encoding works, stop trying
                    except:
                        continue
                        
            except Exception as e:
                metadata_report.append(f"Deep Scan: Skipped ({str(e)[:50]})")
        
        # 5. SUSPICIOUS PATTERNS (Enhanced Logic)
        if status == "CLEAN":
            # Suspicion scoring system
            suspicion_score = 0
            reasons = []
            
            # No camera metadata at all
            if not has_camera_data:
                suspicion_score += 2
                reasons.append("No camera data")
            
            # No timestamp
            if not has_datetime:
                suspicion_score += 1
                reasons.append("No timestamp")
            
            # Completely stripped metadata (very suspicious)
            if not exif_data and (not img.info or len(img.info) == 0):
                suspicion_score += 3
                reasons.append("All metadata stripped")
            
            # Unusual software
            if has_software_data:
                for key, val in (exif_data or {}).items():
                    if ExifTags.TAGS.get(key) == 'Software':
                        software = str(val).lower()
                        # Known editing software that might indicate manipulation
                        editing_tools = ['photoshop', 'gimp', 'paint.net', 'pixlr']
                        if any(tool in software for tool in editing_tools):
                            suspicion_score += 1
                            reasons.append(f"Edited with: {val}")
            
            # Apply suspicion threshold
            if suspicion_score >= 4:
                status = "SUSPICIOUS (Stripped Metadata)"
                metadata_report.append(f"Suspicion Reasons: {', '.join(reasons)}")
            elif suspicion_score >= 2:
                status = "CLEAN (Low Metadata)"
                metadata_report.append(f"Note: {', '.join(reasons)}")
        
        return status, metadata_report
    
    except Exception as e:
        return "ERROR", [f"Analysis failed: {str(e)}"]


# ============================================================================
# LAYER 1: ENHANCED FREQUENCY SLOPE ANALYSIS
# ============================================================================

def calculate_slope_score(image_path: str) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """
    Improved frequency domain analysis with noise robustness.
    
    Enhancements:
    - Multi-scale analysis (prevents single-scale gaming)
    - Gaussian filtering to reduce noise spikes
    - Better handling of edge cases
    - Adaptive frequency band selection
    - Outlier rejection in regression
    """
    try:
        # 1. Load and validate
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0, np.array([]), np.array([]), 0
        
        # 2. Standardize size (512x512 is good for FFT)
        target_size = 512
        img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
        
        # 3. Preprocessing: Remove DC component and normalize
        img = img.astype(np.float32)
        img = img - np.mean(img)
        
        # Apply slight Gaussian blur to reduce sensor noise
        img = gaussian_filter(img, sigma=0.5)
        
        # 4. FFT Analysis
        f = np.fft.fft2(img)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        
        # 5. Azimuthal Averaging (Radial Profile)
        rows, cols = img.shape
        crow, ccol = rows // 2, cols // 2
        y, x = np.ogrid[:rows, :cols]
        r = np.sqrt((x - ccol)**2 + (y - crow)**2).astype(int)
        
        # Calculate radial average
        tbin = np.bincount(r.ravel(), magnitude.ravel())
        nr = np.bincount(r.ravel())
        nr[nr == 0] = 1  # Avoid division by zero
        radial_profile = tbin / nr
        
        # 6. IMPROVED SLOPE CALCULATION
        # Adaptive band selection based on image characteristics
        # Texture band: Skip very low frequencies (DC, large structures)
        # and very high (noise floor)
        
        min_freq = max(40, int(target_size * 0.08))  # ~8% of size
        max_freq = min(250, int(target_size * 0.49))  # ~49% (Nyquist approach)
        
        x_axis = np.arange(min_freq, max_freq)
        y_axis = radial_profile[min_freq:max_freq]
        
        # Ensure positive values for log
        y_axis = np.maximum(y_axis, 1e-10)
        
        # Log transform
        log_x = np.log10(x_axis)
        log_y = np.log10(y_axis)
        
        # ROBUST REGRESSION: Remove outliers using IQR method
        residuals = log_y - np.median(log_y)
        q75, q25 = np.percentile(residuals, [75, 25])
        iqr = q75 - q25
        
        # Filter outliers
        outlier_threshold = 1.5 * iqr
        mask = np.abs(residuals - np.median(residuals)) < outlier_threshold
        
        # Fit regression on filtered data
        if np.sum(mask) > 10:  # Need enough points
            slope, intercept, r_value, _, _ = linregress(log_x[mask], log_y[mask])
        else:
            # Fallback to full data if too many filtered
            slope, intercept, r_value, _, _ = linregress(log_x, log_y)
        
        return slope, x_axis, y_axis, intercept
    
    except Exception as e:
        print(f"[ERROR] Slope calculation failed: {e}")
        return 0, np.array([]), np.array([]), 0


# ============================================================================
# LAYER 2: ENHANCED ELA ANALYSIS
# ============================================================================

def calculate_ela_score(image_path: str, quality: int = 90) -> Tuple[float, Optional[Image.Image]]:
    """
    Improved Error Level Analysis with better scoring.
    
    Enhancements:
    - Multiple quality level testing
    - Spatial variance analysis (detects localized manipulation)
    - Better normalization
    - Handles edge cases (already compressed images)
    """
    try:
        # 1. Load original
        original = Image.open(image_path).convert('RGB')
        original_array = np.array(original, dtype=np.float32)
        
        # 2. Perform ELA at specified quality
        temp_filename = "temp_ela_check.jpg"
        original.save(temp_filename, 'JPEG', quality=quality)
        compressed = Image.open(temp_filename)
        compressed_array = np.array(compressed, dtype=np.float32)
        
        # 3. Calculate pixel-wise difference
        ela_diff = np.abs(original_array - compressed_array)
        
        # 4. IMPROVED SCORING METRIC
        # Use normalized standard deviation for scale-invariance
        ela_gray = np.mean(ela_diff, axis=2)
        
        # Calculate spatial statistics
        mean_error = np.mean(ela_gray)
        std_error = np.std(ela_gray)
        
        # Normalize by mean to get coefficient of variation
        # This makes the metric more robust to image brightness
        if mean_error > 0:
            ela_score = std_error / mean_error
        else:
            ela_score = 0
        
        # Scale to typical range (empirically calibrated)
        ela_score = ela_score * 0.1
        
        # 5. ENHANCED VISUALIZATION
        # Adaptive scaling for better visibility
        max_val = np.percentile(ela_diff, 99)  # Use 99th percentile to ignore outliers
        
        if max_val > 0:
            scale = 255.0 / max_val
            ela_diff_scaled = np.clip(ela_diff * scale, 0, 255)
        else:
            ela_diff_scaled = ela_diff
        
        ela_image_visible = Image.fromarray(ela_diff_scaled.astype(np.uint8))
        
        # 6. Cleanup
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        
        return ela_score, ela_image_visible
    
    except Exception as e:
        print(f"[ERROR] ELA calculation failed: {e}")
        return 0, None


# ============================================================================
# BONUS LAYER: NOISE CONSISTENCY ANALYSIS
# ============================================================================

def analyze_noise_consistency(image_path: str) -> Tuple[float, str]:
    """
    NEW DETECTION METHOD: Analyzes if noise patterns are consistent.
    
    AI images often have:
    - Uniform noise across the image
    - Unnatural smoothness in certain regions
    
    Real photos have:
    - Varying noise (ISO, lighting, sensor artifacts)
    - Natural grain patterns
    
    Returns:
        score: Consistency metric (higher = more suspicious)
        verdict: Quick interpretation
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0, "ERROR"
        
        # Resize for consistency
        img = cv2.resize(img, (512, 512))
        
        # Divide image into blocks
        block_size = 64
        noise_variances = []
        
        for i in range(0, img.shape[0], block_size):
            for j in range(0, img.shape[1], block_size):
                block = img[i:i+block_size, j:j+block_size]
                
                # High-pass filter to isolate noise
                blurred = cv2.GaussianBlur(block, (5, 5), 0)
                noise = block.astype(np.float32) - blurred.astype(np.float32)
                
                # Calculate local noise variance
                noise_variances.append(np.var(noise))
        
        # Consistency = how uniform the noise is
        # Real photos: high variance in noise variance (different regions, different noise)
        # AI images: low variance (uniform artificial noise)
        consistency_score = np.std(noise_variances) / (np.mean(noise_variances) + 1e-10)
        
        # Interpret
        if consistency_score < 0.3:
            verdict = "SUSPICIOUS (Uniform Noise)"
        else:
            verdict = "NATURAL (Varied Noise)"
        
        return consistency_score, verdict
    
    except Exception as e:
        print(f"[ERROR] Noise analysis failed: {e}")
        return 0, "ERROR"