from analyzers import calculate_ela_score

real = "images/real_clouds.jpg"
fake = "images/ai_photo.jpg"

print(f"REAL Image ELA Score: {calculate_ela_score(real):.2f}")
print(f"FAKE Image ELA Score: {calculate_ela_score(fake):.2f}")