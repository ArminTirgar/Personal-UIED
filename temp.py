import os
import json

input_dir = "data/input"
images = [f for f in os.listdir(input_dir) if f.endswith('.webp')]

data = {"images": [{"file_name": f} for f in sorted(images)]}

with open("list1.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)
