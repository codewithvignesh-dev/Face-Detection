import os

KNOWN_DIR = "known"
valid_ext = [".jpg", ".jpeg", ".png"]

for person in os.listdir(KNOWN_DIR):
    person_path = os.path.join(KNOWN_DIR, person)

    if not os.path.isdir(person_path):
        continue

    print(f"\nProcessing: {person}")

    images = [f for f in os.listdir(person_path)
              if os.path.splitext(f.lower())[1] in valid_ext]

    images.sort()  # keep a stable ordering

    for i, img in enumerate(images, start=1):
        ext = os.path.splitext(img)[1]
        new_name = f"image{i}{ext}"
        old_path = os.path.join(person_path, img)
        new_path = os.path.join(person_path, new_name)

        os.rename(old_path, new_path)
        print(f"Renamed → {img} ➜ {new_name}")

print("\n✔ Renaming completed successfully!")
