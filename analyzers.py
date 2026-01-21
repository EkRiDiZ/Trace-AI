import cv2
import numpy as np
from scipy.stats import linregress
from PIL import Image, ImageChops, ExifTags
import os
import re
# --- LAYER 0: ADVANCED METADATA ANALYSIS ---
def analyze_metadata(image_path):
    """
    Universal Metadata Hunter.
    1. Checks Standard EXIF (Camera Data)
    2. Checks PNG Chunks (Stable Diffusion/ComfyUI)
    3. Checks XMP/Raw Bytes (Adobe Firefly, DALL-E, Photoshop AI)
    """
    try:
        img = Image.open(image_path)
        metadata_report = []
        status = "CLEAN"
        
        # known_ai_signatures = List of known generator fingerprints
        ai_signatures = {
            'Stable Diffusion': ['Stable Diffusion', 'Automatic1111', 'ComfyUI'],
            'Midjourney': ['Midjourney', 'mj-v'],
            'DALL-E': ['DALL-E', 'openai'],
            'Adobe Firefly': ['Firefly', 'Adobe Generative'],
            'Google/Gemini': ['SynthID', 'Google'],
            'Generic AI': ['AI generated', 'artificial intelligence']
        }
        
        # 1. Basic Format Info
        metadata_report.append(f"Format: {img.format}")
        
        # 2. Extract EXIF (Standard)
        exif_data = img._getexif()
        if exif_data:
            for tag_id, value in exif_data.items():
                tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                val_str = str(value)
                
                if tag_name in ['Model', 'Make', 'Software', 'ImageDescription']:
                    metadata_report.append(f"EXIF {tag_name}: {val_str[:50]}") # Truncate
                    
                    # Scan for signatures in EXIF
                    for gen_name, sigs in ai_signatures.items():
                        if any(sig.lower() in val_str.lower() for sig in sigs):
                            status = f"FAKE ({gen_name} Signature)"

        # 3. Extract PNG Info (The "Parameters" Chunk)
        if img.info:
            for key, value in img.info.items():
                val_str = str(value)
                if 'parameters' in key or 'comment' in key.lower():
                    metadata_report.append(f"PNG {key}: Found")
                    
                    # Scan for signatures in PNG Chunks
                    for gen_name, sigs in ai_signatures.items():
                        if any(sig.lower() in val_str.lower() for sig in sigs):
                            status = f"FAKE ({gen_name} Signature)"

        # 4. THE NUCLEAR OPTION: Raw Byte Scanning (XMP/XML Hunter)
        # This finds Adobe Firefly and DALL-E data hidden in XMP packets
        with open(image_path, 'rb') as f:
            raw_data = f.read()
            # Decode carefully, ignoring errors
            try:
                # We only search the first 5MB to avoid slowness on huge files
                text_data = raw_data[:5_000_000].decode('latin1') 
                
                for gen_name, sigs in ai_signatures.items():
                    for sig in sigs:
                        # Use Regex to find the signature with word boundaries or in XML
                        if re.search(f"{sig}", text_data, re.IGNORECASE):
                            if "FAKE" not in status: # Don't overwrite if already found
                                status = f"FAKE ({gen_name} XMP Trace)"
                                metadata_report.append(f"Deep Scan: Found '{sig}' trace")
            except Exception:
                pass # If raw read fails, skip it

        # 5. Final Verdict Logic
        if status == "CLEAN":
            # If no camera data AND no software data -> Suspicious
            has_camera_data = any("Model" in x for x in metadata_report)
            if not has_camera_data:
                status = "SUSPICIOUS (No Metadata)"
        
        return status, metadata_report

    except Exception as e:
        return "ERROR", [str(e)]
# --- LAYER 1: FREQUENCY SLOPE (Texture) ---
def calculate_slope_score(image_path):
    # 1. Load Image
    img = cv2.imread(image_path, 0)
    if img is None: return 0, None, None, None
    
    # 2. Forensic Resize
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)

    # 3. FFT Analysis
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)

    # 4. Azimuthal Average
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    r = np.sqrt((x - ccol)**2 + (y - crow)**2).astype(int)
    
    tbin = np.bincount(r.ravel(), magnitude.ravel())
    nr = np.bincount(r.ravel())
    nr[nr == 0] = 1
    radial_profile = tbin / nr
    
    # 5. Calculate Slope (Log-Log Regression)
    # Texture Band: Frequencies 40-250
    x_axis = np.arange(40, 250)
    y_axis = radial_profile[40:250]
    
    # Avoid log(0)
    y_axis = np.where(y_axis == 0, 1e-10, y_axis)
    
    # Get the regression line data
    slope, intercept, _, _, _ = linregress(np.log10(x_axis), np.log10(y_axis))
    
    return slope, x_axis, y_axis, intercept

# --- LAYER 2: ELA VARIANCE (Compression) ---
def calculate_ela_score(image_path):
    try:
        # 1. Prepare image
        original = Image.open(image_path).convert('RGB')
        
        # 2. Resave to force compression artifacts
        temp_filename = "temp_ela_check.jpg"
        original.save(temp_filename, 'JPEG', quality=90)
        compressed = Image.open(temp_filename)
        
        # 3. Calculate Difference
        ela_image = ImageChops.difference(original, compressed)
        
        # 4. VISIBILITY BOOST
        ela_data = np.array(ela_image)
        
        # Calculate score (raw variance)
        ela_gray_seq = np.mean(ela_data, axis=2) 
        ela_score = np.std(ela_gray_seq)
        
        # Boost for visualization
        max_val = np.max(ela_data)
        if max_val > 0:
            scale = 255.0 / max_val
            ela_data = ela_data * scale
            
        ela_data = ela_data.astype(np.uint8)
        ela_image_visible = Image.fromarray(ela_data)
        
        # Cleanup
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
            
        return ela_score, ela_image_visible
        
    except Exception as e:
        print(f"ELA Error: {e}")
        return 0, None