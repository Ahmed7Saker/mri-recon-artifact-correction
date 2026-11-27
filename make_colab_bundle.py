"""Pack the code and the phantom into colab_bundle.zip, to upload in notebooks/run_on_colab.ipynb.

    python make_colab_bundle.py
"""
import os
import zipfile

ITEMS = ["mrisim", "steps", "data", "run_all.py", "requirements.txt"]

with zipfile.ZipFile("colab_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for item in ITEMS:
        if os.path.isfile(item):
            z.write(item)
            continue
        for root, dirs, files in os.walk(item):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in files:
                z.write(os.path.join(root, f))
print(f"saved colab_bundle.zip ({os.path.getsize('colab_bundle.zip') / 1e6:.1f} MB)")
