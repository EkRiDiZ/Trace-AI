import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import os

def analyze_ela(image_path):
    print(f"--- Running ELA on: {image_path} ---")
    
    # 1. Prepare filenames
    original = Image.open(image_path).convert('RGB')
    temp_filename = "temp_ela.jpg"
    
    # 2. THE TRAP: Resave the image at 90% Quality
    # This forces the image to compress. Real noise compresses one way;
    # AI "smooth" pixels compress differently.
    original.save(temp_filename, 'JPEG', quality=90)
    compressed = Image.open(temp_filename)
    
    # 3. Calculate the Difference (The "Error")
    ela_image = ImageChops.difference(original, compressed)
    
    # 4. Amplify the Error (Make it visible)
    # We find the maximum difference and scale it up so our eyes can see it.
    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    
    if max_diff == 0:
        max_diff = 1 # Avoid division by zero
        
    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    
    # 5. Clean up
    os.remove(temp_filename)
    
    return ela_image

# --- Visualization Logic ---
if __name__ == "__main__":
    # Change this to your test image
    target_image = "images/real_clouds.jpg"
    
    # Run Analysis
    result_image = analyze_ela(target_image)
    
    # Show the Result
    print("Displaying ELA Heatmap...")
    result_image.show()
    
    # Optional: Save it to put in your report
    result_image.save("ela_result.jpg")