import os
import json

input_folder = "data/input"
output_json = "list.json"

# فقط فایل‌هایی که پسوند تصویری دارند (مثلاً .png, .jpg)
image_files = sorted([
    f for f in os.listdir(input_folder)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
])

# ساختار مناسب برای list.json
data = {
    "images": [{"file_name": f} for f in image_files]
}

# ذخیره به list.json
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print(f"[✅] list.json ساخته شد با {len(image_files)} تصویر.")
