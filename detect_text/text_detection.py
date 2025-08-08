import detect_text.ocr as ocr
from detect_text.Text import Text
import numpy as np
import cv2
import json
import time
import os
from os.path import join as pjoin

# اگر easyocr نصب نیست: pip install easyocr
import easyocr

def save_detection_json(file_path, texts, img_shape):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)  # ✅ اطمینان از وجود پوشه مقصد
    with open(file_path, 'w', encoding='utf-8') as f_out:   # ✅ اصلاح charset
        output = {'img_shape': img_shape, 'texts': []}
        for text in texts:
            c = {'id': text.id, 'content': text.content}
            loc = text.location
            c['column_min'], c['row_min'], c['column_max'], c['row_max'] = loc['left'], loc['top'], loc['right'], loc['bottom']
            c['width'] = text.width
            c['height'] = text.height
            output['texts'].append(c)
        json.dump(output, f_out, indent=4, ensure_ascii=False)


def visualize_texts(org_img, texts, shown_resize_height=None, show=False, write_path=None):
    img = org_img.copy()
    for text in texts:
        text.visualize_element(img, line=2)

    img_resize = img
    if shown_resize_height is not None:
        img_resize = cv2.resize(img, (int(shown_resize_height * (img.shape[1]/img.shape[0])), shown_resize_height))

    if show:
        cv2.imshow('texts', img_resize)
        cv2.waitKey(0)
        cv2.destroyWindow('texts')
    if write_path is not None:
        cv2.imwrite(write_path, img)

def text_sentences_recognition(texts):
    changed = True
    while changed:
        changed = False
        temp_set = []
        for text_a in texts:
            merged = False
            for text_b in temp_set:
                if text_a.is_on_same_line(text_b, 'h', bias_justify=0.2 * min(text_a.height, text_b.height), bias_gap=2 * max(text_a.word_width, text_b.word_width)):
                    text_b.merge_text(text_a)
                    merged = True
                    changed = True
                    break
            if not merged:
                temp_set.append(text_a)
        texts = temp_set.copy()
    for i, text in enumerate(texts):
        text.id = i
    return texts

def merge_intersected_texts(texts):
    changed = True
    while changed:
        changed = False
        temp_set = []
        for text_a in texts:
            merged = False
            for text_b in temp_set:
                if text_a.is_intersected(text_b, bias=2):
                    text_b.merge_text(text_a)
                    merged = True
                    changed = True
                    break
            if not merged:
                temp_set.append(text_a)
        texts = temp_set.copy()
    return texts

def text_cvt_orc_format_easyocr(easy_result):
    texts = []
    for i, detection in enumerate(easy_result):
        box = detection[0]
        content = detection[1]
        if not box or not content:
            continue
        xs = [int(p[0]) for p in box]
        ys = [int(p[1]) for p in box]
        location = {
            'left': min(xs),
            'top': min(ys),
            'right': max(xs),
            'bottom': max(ys)
        }
        texts.append(Text(i, content, location))
    return texts

def text_filter_noise(texts):
    valid_texts = []
    for text in texts:
        if len(text.content) <= 1 and text.content.lower() not in ['a', ',', '.', '!', '?', '$', '%', ':', '&', '+']:
            continue
        valid_texts.append(text)
    return valid_texts

def text_detection(input_file='../data/input/1.png', output_file='../data/output', show=False, method='easy', paddle_model=None):
    start = time.perf_counter()
    name = os.path.splitext(os.path.basename(input_file))[0]
    ocr_root = pjoin(output_file, 'ocr')
    os.makedirs(ocr_root, exist_ok=True)  # ✅ ایجاد پوشه خروجی در صورت عدم وجود

    img = cv2.imread(input_file)
    if img is None:
        raise FileNotFoundError(f"[❌] Cannot read input image: {input_file}")

    texts = []

    if method == 'easy':
        print('*** Detect Text through EasyOCR ***')
        reader = easyocr.Reader(['en', 'fa'], gpu=True)
        result = reader.readtext(input_file)
        print("[DEBUG] EasyOCR result before parsing:")
        print(result)
        texts = text_cvt_orc_format_easyocr(result)
    else:
        raise ValueError(f"[❌] Unknown OCR method: {method}")

    texts = merge_intersected_texts(texts)
    texts = text_filter_noise(texts)
    texts = text_sentences_recognition(texts)

    if not texts:
        print("[⚠️] No texts detected, skipping save/visualization")
        return

    visualize_texts(img, texts, shown_resize_height=800, show=show, write_path=pjoin(ocr_root, name + '.png'))
    save_detection_json(pjoin(ocr_root, name + '.json'), texts, img.shape)
    print("[Text Detection Completed in %.3f s] Input: %s Output: %s" % (time.perf_counter() - start, input_file, pjoin(ocr_root, name + '.json')))
