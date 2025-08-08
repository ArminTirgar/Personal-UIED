import os
import json
import cv2
from tqdm import tqdm
from os.path import join as pjoin, exists, basename, splitext

import detect_compo.ip_region_proposal as ip
import detect_text.text_detection as text
import merge


def resize_height_by_longest_edge(img_path, resize_length=800):
    org = cv2.imread(img_path)
    if org is None:
        raise FileNotFoundError(f"❌ Cannot read image: {img_path}")
    height, width = org.shape[:2]
    return resize_length if height > width else int(resize_length * (height / width))


if __name__ == '__main__':
    # ---------- تنظیم مسیرها ----------
    input_img_root = "data/input"
    output_root = "data/output"
    json_path = "list.json"

    # ---------- ساخت پوشه‌های خروجی ----------
    os.makedirs(pjoin(output_root, "ip"), exist_ok=True)
    os.makedirs(pjoin(output_root, "ocr"), exist_ok=True)
    os.makedirs(pjoin(output_root, "merged"), exist_ok=True)

    # ---------- تنظیمات اجرای ماژول‌ها ----------
    is_ip = True    # Component detection
    is_ocr = True   # Text detection
    is_merge = True # Merging components + texts

    # ---------- پارامترهای UIED ----------
    key_params = {
        'min-grad': 10,
        'ffl-block': 5,
        'min-ele-area': 50,
        'merge-contained-ele': True,
        'max-word-inline-gap': 10,
        'max-line-ingraph-gap': 4,
        'remove-top-bar': True
    }

    # ---------- بارگذاری فایل JSON ورودی ----------
    if not exists(json_path):
        raise FileNotFoundError(f"❌ JSON file not found: {json_path}")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if 'images' not in data:
        raise ValueError("❌ JSON file must contain 'images' key")

    input_imgs = [
        os.path.normpath(pjoin(input_img_root, os.path.basename(img['file_name'])))
        for img in data['images']
    ]

    input_imgs = sorted(input_imgs, key=lambda x: int(basename(x).split('_')[0]))

    # ---------- اجرای پردازش روی هر تصویر ----------
    for img_path in tqdm(input_imgs, desc="🔄 Processing Images", ncols=80):
        if not exists(img_path):
            print(f"[⚠️] Skipping missing image: {img_path}")
            continue

        try:
            index = splitext(basename(img_path))[0]
            resized_height = resize_height_by_longest_edge(img_path)

            if is_ocr:
                text.text_detection(img_path, output_root, show=False)

            if is_ip:
                ip.compo_detection(img_path, output_root, key_params, resize_by_height=resized_height, show=False)

            if is_merge:
                compo_path = pjoin(output_root, 'ip', f"{index}.json")
                ocr_path = pjoin(output_root, 'ocr', f"{index}.json")
                merge_root = pjoin(output_root, "merged")
                if not exists(compo_path):
                    print(f"[⚠️] Missing compo file: {compo_path}")
                    continue
                if not exists(ocr_path):
                    print(f"[⚠️] Missing OCR file: {ocr_path}")
                    continue
                merge.merge(img_path, compo_path, ocr_path, merge_root, is_remove_bar=key_params['remove-top-bar'], show=False)


        except Exception as e:
            print(f"[❌] Error processing {img_path}: {str(e)}")
