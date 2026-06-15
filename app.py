import json
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# ── Paths (all relative to this file) ────────────────────────────────────────
ROOT         = Path(__file__).parent
MODELS_DIR   = ROOT / 'models'
FIGURES_DIR  = ROOT / 'figures'
SAMPLES_DIR  = ROOT / 'sample_images'
RESULTS_JSON = ROOT / 'bone_fracture_results.json'

# ── Style registry — matches notebook EXP_STYLE exactly ──────────────────────
EXP_STYLE = {
    'yolo11_nano':         {'color': '#4e79a7', 'label': 'YOLO11n (fine-tune)', 'imgsz': 640},
    'yolo11_nano_frozen':  {'color': '#76b7b2', 'label': 'YOLO11n (frozen)',    'imgsz': 640},
    'yolo11_small':        {'color': '#b07aa1', 'label': 'YOLO11s (fine-tune)', 'imgsz': 640},
    'yolo11_small_frozen': {'color': '#f28e2b', 'label': 'YOLO11s (frozen)',    'imgsz': 640},
    'yolo11_medium_1024':  {'color': '#9c755f', 'label': 'YOLO11m 1024',        'imgsz': 1024},
}

CLASS_NAMES = ['boneanomaly', 'fracture', 'metal', 'periostealreaction', 'pronatorsign', 'softtissue']

CLASS_INFO = {
    'boneanomaly':        'Structural bone abnormality not classified as fracture.',
    'fracture':           'Primary target — cortical break in bone.',
    'metal':              'Surgical hardware (pins, plates, screws).',
    'periostealreaction': 'New bone formation along the periosteum.',
    'pronatorsign':       'Radiographic sign of subtle fracture alignment.',
    'softtissue':         'Soft-tissue swelling or calcification.',
}

# ── Loaders ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_results():
    with open(RESULTS_JSON) as f:
        return json.load(f).get('eval_results', {})

@st.cache_resource
def load_model(exp_name: str) -> YOLO:
    onnx = MODELS_DIR / exp_name / 'best.onnx'
    pt   = MODELS_DIR / exp_name / 'best.pt'
    return YOLO(str(onnx if onnx.exists() else pt))

def open_image(path) -> np.ndarray:
    """Load any image (including 16-bit PNGs) as uint8 RGB numpy array."""
    img = Image.open(path)
    arr = np.array(img)
    if arr.dtype != np.uint8:
        # Normalize high-bit-depth image to 0-255 before converting
        lo, hi = arr.min(), arr.max()
        if hi > lo:
            arr = ((arr.astype(np.float32) - lo) / (hi - lo) * 255).astype(np.uint8)
        else:
            arr = np.zeros_like(arr, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Bone Fracture Detection — YOLO11',
    page_icon='🦴',
    layout='wide',
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(str(FIGURES_DIR / 'eda_class_distribution.png'), use_column_width=True)
    st.markdown('---')

    st.markdown('### Model')
    exp_keys   = list(EXP_STYLE.keys())
    exp_labels = [EXP_STYLE[k]['label'] for k in exp_keys]
    sel_idx    = st.selectbox(
        'Select experiment',
        range(len(exp_keys)),
        format_func=lambda i: exp_labels[i],
    )
    selected_exp = exp_keys[sel_idx]

    st.markdown('### Inference settings')
    conf_thresh = st.slider('Confidence threshold', 0.10, 0.90, 0.25, 0.05)

    st.markdown('---')
    st.caption(
        '**Dataset:** GRAZPEDWRI-DX  \n'
        '**Classes:** 6  \n'
        '**Train images:** ~14 k  \n'
        '**Val images:** ~4 k  \n'
        '**Backbone:** YOLO11 n / s / m'
    )

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_overview, tab_infer, tab_compare, tab_perclass = st.tabs([
    '📋 Overview', '🔍 Live Inference', '📊 Model Comparison', '🎯 Per-class Analysis',
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    st.title('🦴 Bone Fracture Detection — YOLO11 Comparison')
    st.markdown(
        'This project trains and compares **5 YOLO11 experiments** on the '
        'GRAZPEDWRI-DX paediatric wrist X-ray dataset to answer two questions:\n\n'
        '1. **Fine-tune vs frozen backbone** — does full fine-tuning beat frozen transfer?\n'
        '2. **Model size & resolution scaling** — nano → small → medium at 1024 px.'
    )

    st.markdown('### Experiments')
    results = load_results()
    rows = []
    for exp, style in EXP_STYLE.items():
        r = results.get(exp, {})
        rows.append({
            'Model':      style['label'],
            'Img size':   style['imgsz'],
            'mAP@50':     round(r.get('map50',  float('nan')), 4),
            'mAP@50:95':  round(r.get('map',    float('nan')), 4),
            'AR@100':     round(r.get('ar100',   float('nan')), 4),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('**Training samples**')
        st.image(str(FIGURES_DIR / 'eda_grid_training_samples.png'), use_column_width=True)
    with c2:
        st.markdown('**Validation samples**')
        st.image(str(FIGURES_DIR / 'eda_grid_validation_samples.png'), use_column_width=True)

    st.markdown('### Class definitions')
    for cls, desc in CLASS_INFO.items():
        st.markdown(f'- **{cls}** — {desc}')

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — LIVE INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
with tab_infer:
    st.markdown(f'### Live Inference — {EXP_STYLE[selected_exp]["label"]}')

    img_source = st.radio('Image source', ['Upload', 'Sample images'], horizontal=True)

    pil_image    = None
    infer_source = None   # file path (preferred) or numpy array for uploads
    image_label  = ''

    if img_source == 'Upload':
        uploaded = st.file_uploader('Upload an X-ray (PNG / JPG)', type=['png', 'jpg', 'jpeg'])
        if uploaded:
            suffix = Path(uploaded.name).suffix or '.png'
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded.getvalue())
            tmp.flush()
            infer_source = tmp.name
            pil_image    = open_image(infer_source)
            image_label  = uploaded.name
    else:
        # Detect layout: flat files (legacy) OR class subfolders
        class_dirs = sorted([d for d in SAMPLES_DIR.iterdir() if d.is_dir()])

        if class_dirs:
            # ── Class-organised layout ────────────────────────────────────────
            cls_names = [d.name for d in class_dirs]
            sel_class = st.selectbox(
                'Select class',
                cls_names,
                format_func=lambda c: f'{c}  —  {CLASS_INFO.get(c, "")}',
            )
            cls_dir  = SAMPLES_DIR / sel_class
            cls_imgs = sorted(cls_dir.glob('*.png'))

            if cls_imgs:
                def _display(p):
                    stem  = p.stem
                    parts = stem.split('_', 2)
                    return f'#{parts[1]}  {parts[2]}' if len(parts) == 3 and parts[1].isdigit() else stem

                chosen_name  = st.selectbox(
                    f'Select image from "{sel_class}" ({len(cls_imgs)} available)',
                    [p.name for p in cls_imgs],
                    format_func=lambda n: _display(SAMPLES_DIR / sel_class / n),
                )
                chosen_path  = cls_dir / chosen_name
                pil_image    = open_image(chosen_path)
                infer_source = str(chosen_path)
                image_label  = f'Class: **{sel_class}**  |  {chosen_name}'
            else:
                st.warning(f'No images found in {cls_dir}')
        else:
            # ── Flat layout (legacy) ──────────────────────────────────────────
            flat_imgs = sorted(SAMPLES_DIR.glob('*.png'))
            if flat_imgs:
                chosen_name  = st.selectbox('Pick a sample', [p.name for p in flat_imgs])
                chosen_path  = SAMPLES_DIR / chosen_name
                pil_image    = open_image(chosen_path)
                infer_source = str(chosen_path)
                image_label  = chosen_name
            else:
                st.info('No sample images found in sample_images/.')

    if pil_image is not None and infer_source is not None:
        col_orig, col_pred = st.columns(2)
        col_orig.markdown(f'**Original** — {image_label}')
        col_orig.image(pil_image, use_column_width=True)

        with st.spinner(f'Loading {EXP_STYLE[selected_exp]["label"]} …'):
            model = load_model(selected_exp)

        with st.spinner('Running inference …'):
            result = model.predict(
                source=infer_source,
                imgsz=EXP_STYLE[selected_exp]['imgsz'],
                conf=conf_thresh,
                verbose=False,
            )[0]

        col_pred.markdown('**Detections**')
        col_pred.image(result.plot()[:, :, ::-1], use_column_width=True)

        boxes = result.boxes
        if boxes and len(boxes):
            st.markdown('#### Detected objects')
            det_rows = []
            for box in boxes:
                cls_id = int(box.cls[0].item())
                det_rows.append({
                    'Class':      CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id),
                    'Confidence': f'{box.conf[0].item():.3f}',
                    'x1': int(box.xyxy[0][0]), 'y1': int(box.xyxy[0][1]),
                    'x2': int(box.xyxy[0][2]), 'y2': int(box.xyxy[0][3]),
                })
            st.dataframe(det_rows, use_container_width=True, hide_index=True)
        else:
            st.info('No detections above the selected confidence threshold.')
    else:
        st.info('Upload an X-ray or select a sample to run inference.')

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    st.markdown('### Model Comparison')

    figure_pairs = [
        ('Overall mAP@50',              'comparison_bone_fracture_detection_—_yolo11_results.png'),
        ('mAP@50 vs mAP@50:95',         'dual_map_comparison.png'),
        ('Radar — multi-metric profile', 'radar_model_comparison.png'),
        ('Top-3 class mAP@50',          'top3_map50_comparison.png'),
    ]

    for i in range(0, len(figure_pairs), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(figure_pairs):
                title, fname = figure_pairs[i + j]
                fpath = FIGURES_DIR / fname
                if fpath.exists():
                    col.markdown(f'**{title}**')
                    col.image(str(fpath), use_column_width=True)

    st.markdown('---')
    st.markdown('### Full metrics table')
    results = load_results()
    table = []
    for exp, style in EXP_STYLE.items():
        r  = results.get(exp, {})
        pc = r.get('map_per_class', [])
        row = {
            'Model':     style['label'],
            'mAP@50':    round(r.get('map50', float('nan')), 4),
            'mAP@50:95': round(r.get('map',   float('nan')), 4),
            'AR@100':    round(r.get('ar100',  float('nan')), 4),
        }
        for ci, cname in enumerate(CLASS_NAMES):
            v = float(pc[ci]) if hasattr(pc, '__len__') and ci < len(pc) else float('nan')
            row[cname[:8]] = round(v, 3)
        table.append(row)
    st.dataframe(table, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — PER-CLASS ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_perclass:
    st.markdown('### Per-class Analysis')

    c1, c2 = st.columns(2)
    for col, fname, title in [
        (c1, 'per_class_ap50_comparison.png',  'Per-class AP@50 — all models'),
        (c2, 'fracture_ap50_deepdive.png',     'Fracture class deep-dive'),
    ]:
        fpath = FIGURES_DIR / fname
        if fpath.exists():
            col.markdown(f'**{title}**')
            col.image(str(fpath), use_column_width=True)

    st.markdown('---')
    st.markdown('### Sample predictions per model')
    pred_cols = st.columns(len(EXP_STYLE))
    for col, (exp, style) in zip(pred_cols, EXP_STYLE.items()):
        fpath = FIGURES_DIR / f'pred_{exp}.png'
        if fpath.exists():
            col.markdown(f'**{style["label"]}**')
            col.image(str(fpath), use_column_width=True)
