from PIL import Image, PngImagePlugin

# Open any image you have
img = Image.open("images/ai_photo.jpg")

# Create fake AI metadata
meta = PngImagePlugin.PngInfo()
meta.add_text("parameters", "A cyberpunk city, high quality, 8k, by Midjourney v5")
meta.add_text("Software", "Stable Diffusion WebUI")

# Save it as a new PNG
img.save("images/fake_with_meta.png", pnginfo=meta)
print("Created images/fake_with_meta.png with AI signatures!")