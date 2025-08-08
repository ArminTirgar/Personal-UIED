import cv2
import time
import json
import numpy as np
import os
from os.path import join as pjoin, exists, basename, splitext

import detect_compo.lib_ip.ip_preprocessing as pre
import detect_compo.lib_ip.ip_draw as draw
import detect_compo.lib_ip.ip_detection as det
import detect_compo.lib_ip.file_utils as file
import detect_compo.lib_ip.Component as Compo

from config.CONFIG_UIED import Config
C = Config()

def nesting_inspection(org, grey, compos, ffl_block):
    nesting_compos = []
    for i, compo in enumerate(compos):
        if compo.height > 50:
            replace = False
            clip_grey = compo.compo_clipping(grey)
            n_compos = det.nested_components_detection(clip_grey, org, grad_thresh=ffl_block, show=False)
            Compo.cvt_compos_relative_pos(n_compos, compo.bbox.col_min, compo.bbox.row_min)

            for n_compo in n_compos:
                if n_compo.redundant:
                    compos[i] = n_compo
                    replace = True
                    break
            if not replace:
                nesting_compos += n_compos
    return nesting_compos

def compo_detection(input_img_path, output_root, uied_params,
                    resize_by_height=800, classifier=None, show=False, wai_key=0):

    start = time.perf_counter()

    # استخراج دقیق نام فایل
    name = splitext(basename(input_img_path))[0]
    ip_root = file.build_directory(pjoin(output_root, "ip"))  # ⬅ مسیر خروجی درست

    # *** Step 1: پیش‌پردازش
    org, grey = pre.read_img(input_img_path, resize_by_height)
    if org is None:
        raise FileNotFoundError(f"[❌] Cannot read image: {input_img_path}")

    binary = pre.binarization(org, grad_min=int(uied_params['min-grad']))

    # *** Step 2: تشخیص اجزای اولیه
    det.rm_line(binary, show=show, wait_key=wai_key)
    uicompos = det.component_detection(binary, min_obj_area=int(uied_params['min-ele-area']))

    # *** Step 3: فیلتر و اصلاح نتایج
    uicompos = det.compo_filter(uicompos, min_area=int(uied_params['min-ele-area']), img_shape=binary.shape)
    uicompos = det.merge_intersected_compos(uicompos)
    det.compo_block_recognition(binary, uicompos)

    if uied_params.get('merge-contained-ele', True):
        uicompos = det.rm_contained_compos_not_in_block(uicompos)

    Compo.compos_update(uicompos, org.shape)
    Compo.compos_containment(uicompos)

    # *** Step 4: بررسی تودرتویی (Nested Components)
    uicompos += nesting_inspection(org, grey, uicompos, ffl_block=uied_params['ffl-block'])
    Compo.compos_update(uicompos, org.shape)

    # *** Step 5: ترسیم و ذخیره نتایج
    draw.draw_bounding_box(
        org,
        uicompos,
        show=show,
        name='merged compo',
        write_path=pjoin(ip_root, name + '.png'),
        wait_key=wai_key
    )

    if not uicompos:
        print(f"[⚠️] No components detected in {name}. Skipping JSON save.")
        return

    file.save_corners_json(pjoin(ip_root, name + '.json'), uicompos)
    print("[✅ Compo Detection Completed in %.3f s] Input: %s → Output: %s" % (
        time.perf_counter() - start,
        input_img_path,
        pjoin(ip_root, name + '.json')
    ))
