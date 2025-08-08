import json
import cv2
import numpy as np
from os.path import join as pjoin
import os
import shutil

from detect_merge.Element import Element

def show_elements(org_img, eles, show=False, win_name='element', wait_key=0, shown_resize=None, line=2):
    color_map = {'Text': (0, 0, 255), 'Compo': (0, 255, 0), 'Block': (0, 255, 0), 'Text Content': (255, 0, 255)}
    img = org_img.copy()
    for ele in eles:
        color = color_map.get(ele.category, (255, 255, 255))
        ele.visualize_element(img, color, line)
    if shown_resize is not None:
        img = cv2.resize(img, shown_resize)
    if show:
        cv2.imshow(win_name, img)
        cv2.waitKey(wait_key)
        if wait_key == 0:
            cv2.destroyWindow(win_name)
    return img

def save_elements(output_file, elements, img_shape):
    components = {'compos': [], 'img_shape': img_shape}
    for i, ele in enumerate(elements):
        components['compos'].append(ele.wrap_info())
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(components, f, indent=4, ensure_ascii=False)
    return components

def reassign_ids(elements):
    for i, element in enumerate(elements):
        element.id = i

def refine_texts(texts, img_shape):
    return [text for text in texts if len(text.text_content) > 1 and text.height / img_shape[0] < 0.075]

def merge_text_line_to_paragraph(elements, max_line_gap=5):
    texts = [e for e in elements if e.category == 'Text']
    non_texts = [e for e in elements if e.category != 'Text']
    changed = True
    while changed:
        changed = False
        temp = []
        for a in texts:
            merged = False
            for b in temp:
                inter_area, _, _, _ = a.calc_intersection_area(b, bias=(0, max_line_gap))
                if inter_area > 0:
                    b.element_merge(a)
                    merged = True
                    changed = True
                    break
            if not merged:
                temp.append(a)
        texts = temp.copy()
    return non_texts + texts

def refine_elements(compos, texts, intersection_bias=(2, 2), containment_ratio=0.8):
    elements = []
    contained_texts = []
    for compo in compos:
        is_valid = True
        text_area = 0
        for text in texts:
            inter, _, ioa, iob = compo.calc_intersection_area(text, bias=intersection_bias)
            if inter > 0:
                if ioa >= containment_ratio:
                    is_valid = False
                    break
                text_area += inter
                if iob >= containment_ratio and compo.category != 'Block':
                    contained_texts.append(text)
        if is_valid and text_area / compo.area < containment_ratio:
            elements.append(compo)
    for text in texts:
        if text not in contained_texts:
            elements.append(text)
    return elements

def check_containment(elements):
    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            relation = elements[i].element_relation(elements[j], bias=(2, 2))
            if relation == -1:
                elements[j].children.append(elements[i])
                elements[i].parent_id = elements[j].id
            elif relation == 1:
                elements[i].children.append(elements[j])
                elements[j].parent_id = elements[i].id

def remove_top_bar(elements, img_height):
    return [ele for ele in elements if not (ele.row_min < 10 and ele.height < img_height * 0.04)]

def remove_bottom_bar(elements, img_height):
    return [ele for ele in elements if not (ele.row_min > 750 and 20 <= ele.height <= 30 and 20 <= ele.width <= 30)]

def merge(img_path, compo_path, text_path, merge_root=None, is_paragraph=False, is_remove_bar=True, show=False, wait_key=0):
    with open(compo_path, 'r', encoding='utf-8') as f:
        compo_json = json.load(f)
    with open(text_path, 'r', encoding='utf-8') as f:
        text_json = json.load(f)

    ele_id = 0
    compos = [Element(ele_id := ele_id+1, (c['column_min'], c['row_min'], c['column_max'], c['row_max']), c['class']) for c in compo_json['compos']]
    texts = [Element(ele_id := ele_id+1, (t['column_min'], t['row_min'], t['column_max'], t['row_max']), 'Text', text_content=t['content']) for t in text_json['texts']]

    if compo_json['img_shape'] != text_json['img_shape']:
        resize_ratio = compo_json['img_shape'][0] / text_json['img_shape'][0]
        for text in texts:
            text.resize(resize_ratio)

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"[❌] Cannot read image: {img_path}")
    img_resize = cv2.resize(img, (compo_json['img_shape'][1], compo_json['img_shape'][0]))
    show_elements(img_resize, texts + compos, show=show, win_name='all elements before merging', wait_key=wait_key)

    texts = refine_texts(texts, compo_json['img_shape'])
    elements = refine_elements(compos, texts)
    if is_remove_bar:
        elements = remove_top_bar(elements, compo_json['img_shape'][0])
        elements = remove_bottom_bar(elements, compo_json['img_shape'][0])
    if is_paragraph:
        elements = merge_text_line_to_paragraph(elements, max_line_gap=7)

    reassign_ids(elements)
    check_containment(elements)
    board = show_elements(img_resize, elements, show=show, win_name='elements after merging', wait_key=wait_key)

    os.makedirs(merge_root, exist_ok=True)
    name = os.path.splitext(os.path.basename(img_path))[0]
    json_path = pjoin(merge_root, name + '.json')
    img_output_path = pjoin(merge_root, name + '.jpg')
    save_elements(json_path, elements, img_resize.shape)
    cv2.imwrite(img_output_path, board)
    print(f'[Merge Completed] Input: {img_path} Output: {img_output_path}')
    return board, elements
