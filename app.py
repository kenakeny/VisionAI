import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Group 6",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)



# ── Constants ─────────────────────────────────────────────────────────────────
YOLO_MODELS = {
    #Detection and segmentation models, segmentation is denoted by 2 in the name
    "DetA1":      "models/DetA1.pt",
    "DetA2":      "models/DetA2.pt",
    "DetB1":      "models/DetB1.pt",
    "DetB2":      "models/DetB2.pt",
    #classification models, denoted by Class in the name
    "ClassA":    "models/ClassA.pt",
    "ClassB1":    "models/ClassB1.pt",
    "ClassB2":    "models/ClassB2.pt",
   
}



STATS_FOLDER = "stats"   

YOLO_STATS = {
    key: {
        "results": os.path.join(STATS_FOLDER, f"Results{key}.png"),
        "matrix":  os.path.join(STATS_FOLDER, f"Matrix{key}.png"),
    }
    for key in YOLO_MODELS
}

VGG_STATS = {
    "results":  os.path.join(STATS_FOLDER, "ResultsVGG.png"),
    "matrix":   os.path.join(STATS_FOLDER, "MatrixVGG.png"),
}

VGG_CLASS_NAMES = ["Bird", "Cow", "Deer", "Giraffe", "Pig", "Sheep"]
NUM_CLASSES = len(VGG_CLASS_NAMES)

VGG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

CLASS_EMOJIS = {
    "Bird":    "🐦",
    "Cow":     "🐄",
    "Deer":    "🦌",
    "Giraffe": "🦒",
    "Pig":     "🐷",
    "Sheep":   "🐑",
}


@st.cache_resource
def load_yolo(path: str):
    try:
        return YOLO(path)
    except Exception as e:
        st.error(f"Could not load `{path}`: {e}")
        return None

@st.cache_resource
def load_vgg(path: str):
    try:
        m = models.vgg11()
        m.classifier[6] = nn.Linear(4096, NUM_CLASSES)
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        m.eval()
        return m
    except Exception as e:
        st.error(f"Could not load VGG model `{path}`: {e}")
        return None

def show_stat_image(path: str, caption: str):
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.warning(f"Image not found: `{path}`")

def run_model(model_key: str, image: Image.Image, confidence: float = 0.25, iou: float = 0.45) -> dict:

    if model_key == "VGG11":
        model = load_vgg("models/vgg11.pt")
        if model is None:
            return {"type": "vgg", "error": "Model failed to load."}
        t0 = time.time()
        input_tensor = VGG_TRANSFORM(image).unsqueeze(0)
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output[0], dim=0)
        elapsed = time.time() - t0
        top_prob, top_idx = probs.topk(NUM_CLASSES)
        top_label = VGG_CLASS_NAMES[top_idx[0].item()]
        return {
            "type": "vgg",
            "elapsed": elapsed,
            "top_label": top_label,
            "top_emoji": CLASS_EMOJIS[top_label],
            "top_prob": top_prob,
            "top_idx": top_idx,
        }
    else:
        model = load_yolo(YOLO_MODELS[model_key])
        if model is None:
            return {"type": "yolo", "error": "Model failed to load."}
        t0 = time.time()
        results = model.predict(image, conf=confidence, iou=iou)
        elapsed = time.time() - t0
        annotated = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
        if results[0].probs is not None:
            return {
                "type": "classification",
                "elapsed": elapsed,
                "probabilities": results[0].probs.data.tolist(),
                "names": results[0].names,
            }
        boxes = results[0].boxes
        return {
            "type": "yolo",
            "elapsed": elapsed,
            "annotated": annotated,
            "boxes": boxes,
            "names": model.names,
        }

def show_probabilities(names, probabilities, elapsed):
    st.metric("Inference time", f"{elapsed * 1000:.0f} ms")
    for index in sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True):
        label, bar, value = st.columns([2, 5, 1])
        probability = probabilities[index]
        label.write(names[index])
        bar.progress(probability)
        value.write(f"{probability:.1%}")


# ─Sidebar nav 
with st.sidebar:
    st.markdown("## Visual Project")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Home", "Yolo Models", "VGG Classifier", "Model Stats", "Compare Models"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("Upload an image and let the models predict")


# PAGE: HOME 
if page == "Home":
    st.markdown("# Group 6")
    st.markdown("### Choose between: Yolo Models and VGG")
    st.divider()

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('Object Detection')
        st.markdown("## 🎯 YOLO Detector")
        st.write(
            "Detect and localise multiple objects in a single image. "
            ""
            "Returns bounding boxes, class labels, and confidence scores."
        )
        st.markdown("**Models available:** DetA1, DetA2, DetB1, DetB2, ClassA, ClassB1, ClassB2")

    with col2:
        st.markdown('Image Classification')
        st.markdown("## 🐾 Animal Classifier")
        st.write(
            "Classify an image into one of six animal categories using a "
            "VGG11 model trained from scratch. Returns probabilities across "
            "all classes."
        )
        st.markdown("**Classes:** Bird · Cow · Deer · Giraffe · Pig · Sheep")

    st.divider()

    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown("#### 📷  Step 1")
        st.write("Upload a JPG, PNG, WEBP, or BMP image.")
    with c2:
        st.markdown("#### ⚙️  Step 2")
        st.write("Pick a model and tune your settings.")
    with c3:
        st.markdown("#### ⚡  Step 3")
        st.write("Get instant predictions with confidence scores.")

# ── PAGE: YOLO 
elif page == "Yolo Models":
    st.markdown("# Yolo Models")
    st.write("Detect, Segment and classify animals using YOLO. Supports multiple objects per image for detection.")
    st.divider()

    ctrl_col, res_col = st.columns([1, 2], gap="large")

    with ctrl_col:
        st.subheader("⚙️ Settings")

        selected_key = st.selectbox("Model", options=list(YOLO_MODELS.keys()))

        confidence = st.slider("Confidence threshold", 0.01, 1.0, 0.25, 0.01)
        iou = st.slider("IoU threshold (NMS)", 0.10, 0.90, 0.45, 0.05)

        st.divider()
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )

    with res_col:
        st.subheader("📊 Results")

        if uploaded_file is None:
            st.info("⬆️ Upload an image on the left to get started.")
        else:
            image = Image.open(uploaded_file).convert("RGB")
            model = load_yolo(YOLO_MODELS[selected_key])

            if model is None:
                st.error("Model failed to load.")
            else:
                img_col, det_col = st.columns(2)

                with img_col:
                    st.caption("Original image")
                    st.image(image, use_container_width=True)

                with det_col:
                    st.caption("Model output")
                    with st.spinner("Running model…"):
                        t0 = time.time()
                        results = model.predict(image, conf=confidence, iou=iou)
                        elapsed = time.time() - t0

                    annotated = results[0].plot()
                    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    st.image(annotated, use_container_width=True)

                st.divider()

                result = results[0]
                if result.probs is not None:
                    st.subheader("Class probabilities")
                    show_probabilities(result.names, result.probs.data.tolist(), elapsed)
                    st.stop()

                boxes = result.boxes
                avg_conf = 0.0
                unique_classes = set()

                if boxes is not None and len(boxes) > 0:
                    n_det = len(boxes)
                    confs = boxes.conf.tolist()
                    avg_conf = sum(confs) / len(confs)
                    class_ids = boxes.cls.tolist()
                    unique_classes = {model.names[int(c)] for c in class_ids}
                else:
                    n_det = 0

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Objects found", n_det)
                s2.metric("Unique classes", len(unique_classes))
                s3.metric("Avg confidence", f"{avg_conf:.1%}")
                s4.metric("Inference time", f"{elapsed*1000:.0f} ms")

                st.divider()
                st.subheader("Detection details")

                if boxes is None or len(boxes) == 0:
                    st.info(f"No objects found above {confidence:.0%} confidence.")
                else:
                    det_data = sorted(
                        zip(boxes.cls.tolist(), boxes.conf.tolist()),
                        key=lambda x: x[1],
                        reverse=True,
                    )
                    for cls_id, conf_val in det_data:
                        label = model.names[int(cls_id)]
                        lbl_col, bar_col, val_col = st.columns([2, 5, 1])
                        lbl_col.write(f"**{label}**")
                        bar_col.progress(conf_val)
                        val_col.write(f"{conf_val:.1%}")

# ── PAGE: VGG 
elif page == "VGG Classifier":
    st.markdown("# VGG Classifier")
    st.write("Upload an image and the VGG11 model will classify it into one of six animal categories.")
    st.divider()

    ctrl_col, res_col = st.columns([1, 2], gap="large")

    with ctrl_col:
        st.subheader("⚙️ Settings")
        st.markdown("**Model:** VGG11 (fine-tuned)")
        st.markdown("**Classes:**")
        for name, emoji in CLASS_EMOJIS.items():
            st.markdown(f"- {emoji} {name}")

        st.divider()
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )

    with res_col:
        st.subheader("📊 Results")

        if uploaded_file is None:
            st.info("⬆️ Upload an image on the left to get started.")
        else:
            image = Image.open(uploaded_file).convert("RGB")
            model = load_vgg("models/vgg11.pt")

            if model is None:
                st.error("VGG model failed to load.")
            else:
                img_col, pred_col = st.columns(2)

                with img_col:
                    st.caption("Uploaded image")
                    st.image(image, use_container_width=True)

                with pred_col:
                    st.caption("Classification output")

                    with st.spinner("Classifying…"):
                        t0 = time.time()
                        input_tensor = VGG_TRANSFORM(image).unsqueeze(0)
                        with torch.no_grad():
                            output = model(input_tensor)
                            probs = torch.softmax(output[0], dim=0)
                        elapsed = time.time() - t0

                    top_prob, top_idx = probs.topk(NUM_CLASSES)
                    top_label = VGG_CLASS_NAMES[top_idx[0].item()]
                    top_emoji = CLASS_EMOJIS[top_label]

                    st.markdown(f"## {top_emoji} {top_label}")
                    st.caption("Top prediction")

                st.divider()

                m1, m2 = st.columns(2)
                m1.metric("Prediction", f"{top_emoji} {top_label}")
                m2.metric("Inference time", f"{elapsed*1000:.0f} ms")

                st.divider()
                st.subheader("📋 All class probabilities")

                for prob, idx in zip(top_prob, top_idx):
                    label = VGG_CLASS_NAMES[idx.item()]
                    emoji = CLASS_EMOJIS[label]
                    prob_val = prob.item()

                    lbl_col, bar_col, val_col = st.columns([2, 5, 1])
                    lbl_col.write(f"**{emoji} {label}**")
                    bar_col.progress(prob_val)
                    val_col.write(f"{prob_val:.1%}")

# ── PAGE: MODEL STATS 
elif page == "Model Stats":
    st.markdown("# 📈 Model Stats")
    st.write("Training results and evaluation metrics for all models.")
    st.divider()

    tab_names = list(YOLO_MODELS.keys()) + ["VGG11"]
    tabs = st.tabs(tab_names)

    # ── YOLO model tabs 
    for tab, key in zip(tabs[:-1], YOLO_MODELS.keys()):
        with tab:
            st.subheader(f"🎯 {key}")
            st.caption(f"Weights: `{YOLO_MODELS[key]}`")
            st.divider()

            res_col, mat_col = st.columns(2, gap="large")
            with res_col:
                st.markdown("#### Training Results")
                show_stat_image(YOLO_STATS[key]["results"], f"{key} — results")
            with mat_col:
                st.markdown("#### Confusion Matrix")
                show_stat_image(YOLO_STATS[key]["matrix"], f"{key} — confusion matrix")

    # ── VGG tab 
    with tabs[-1]:
        st.subheader("🐾 VGG11 Classifier")
        st.caption("Weights: `vgg11.pt`")
        st.divider()

        res_col, mat_col = st.columns(2, gap="large")
        with res_col:
            st.markdown("#### Training Results")
            show_stat_image(VGG_STATS["results"], "VGG11 — results")
        with mat_col:
            st.markdown("#### Confusion Matrix")
            show_stat_image(VGG_STATS["matrix"], "VGG11 — confusion matrix")

# ── PAGE: COMPARE MODELS 
elif page == "Compare Models":
    st.markdown("# ⚖️ Compare Models")
    st.write("Upload one image and run two models side by side to compare their predictions.")
    st.divider()

    ALL_MODEL_KEYS = list(YOLO_MODELS.keys()) + ["VGG11"]

    ctrl_col, res_col = st.columns([1, 3], gap="large")

    with ctrl_col:
        st.subheader("⚙️ Settings")

        model_a = st.selectbox("Model A", options=ALL_MODEL_KEYS, index=0)
        model_b = st.selectbox("Model B", options=ALL_MODEL_KEYS, index=1)

        if model_a == model_b:
            st.warning("Pick two different models.")

        confidence = st.slider("Confidence threshold (YOLO)", 0.01, 1.0, 0.25, 0.01)
        iou = st.slider("IoU threshold (YOLO)", 0.10, 0.90, 0.45, 0.05)

        st.divider()
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )

    with res_col:
        if uploaded_file is None:
            st.info("⬆️ Upload an image on the left to get started.")
        elif model_a == model_b:
            st.error("Please select two different models.")
        else:
            image = Image.open(uploaded_file).convert("RGB")

            col_a, col_b = st.columns(2, gap="large")

            # ── Run both models 
            with col_a:
                st.subheader(f"🅰️ {model_a}")
                with st.spinner(f"Running {model_a}…"):
                    res_a = run_model(model_a, image, confidence, iou)

                if "error" in res_a:
                    st.error(res_a["error"])
                elif res_a["type"] == "classification":
                    st.image(image, use_container_width=True)
                    show_probabilities(res_a["names"], res_a["probabilities"], res_a["elapsed"])
                elif res_a["type"] == "yolo":
                    st.image(res_a["annotated"], use_container_width=True)
                    boxes = res_a["boxes"]
                    if boxes is not None and len(boxes) > 0:
                        confs = boxes.conf.tolist()
                        avg_conf = sum(confs) / len(confs)
                        unique = {res_a["names"][int(c)] for c in boxes.cls.tolist()}
                        st.metric("Objects found", len(boxes))
                        st.metric("Avg confidence", f"{avg_conf:.1%}")
                        st.metric("Inference time", f"{res_a['elapsed']*1000:.0f} ms")
                        st.divider()
                        for cls_id, conf_val in sorted(zip(boxes.cls.tolist(), confs), key=lambda x: x[1], reverse=True):
                            label = res_a["names"][int(cls_id)]
                            lc, bc, vc = st.columns([2, 5, 1])
                            lc.write(f"**{label}**")
                            bc.progress(conf_val)
                            vc.write(f"{conf_val:.1%}")
                    else:
                        st.info("No objects detected.")
                        st.metric("Inference time", f"{res_a['elapsed']*1000:.0f} ms")
                else:  # VGG
                    st.image(image, use_container_width=True)
                    st.markdown(f"## {res_a['top_emoji']} {res_a['top_label']}")
                    st.metric("Inference time", f"{res_a['elapsed']*1000:.0f} ms")
                    st.divider()
                    for prob, idx in zip(res_a["top_prob"], res_a["top_idx"]):
                        label = VGG_CLASS_NAMES[idx.item()]
                        lc, bc, vc = st.columns([2, 5, 1])
                        lc.write(f"**{CLASS_EMOJIS[label]} {label}**")
                        bc.progress(prob.item())
                        vc.write(f"{prob.item():.1%}")

            with col_b:
                st.subheader(f"🅱️ {model_b}")
                with st.spinner(f"Running {model_b}…"):
                    res_b = run_model(model_b, image, confidence, iou)

                if "error" in res_b:
                    st.error(res_b["error"])
                elif res_b["type"] == "classification":
                    st.image(image, use_container_width=True)
                    show_probabilities(res_b["names"], res_b["probabilities"], res_b["elapsed"])
                elif res_b["type"] == "yolo":
                    st.image(res_b["annotated"], use_container_width=True)
                    boxes = res_b["boxes"]
                    if boxes is not None and len(boxes) > 0:
                        confs = boxes.conf.tolist()
                        avg_conf = sum(confs) / len(confs)
                        st.metric("Objects found", len(boxes))
                        st.metric("Avg confidence", f"{avg_conf:.1%}")
                        st.metric("Inference time", f"{res_b['elapsed']*1000:.0f} ms")
                        st.divider()
                        for cls_id, conf_val in sorted(zip(boxes.cls.tolist(), confs), key=lambda x: x[1], reverse=True):
                            label = res_b["names"][int(cls_id)]
                            lc, bc, vc = st.columns([2, 5, 1])
                            lc.write(f"**{label}**")
                            bc.progress(conf_val)
                            vc.write(f"{conf_val:.1%}")
                    else:
                        st.info("No objects detected.")
                        st.metric("Inference time", f"{res_b['elapsed']*1000:.0f} ms")
                else:  # VGG
                    st.image(image, use_container_width=True)
                    st.markdown(f"## {res_b['top_emoji']} {res_b['top_label']}")
                    st.metric("Inference time", f"{res_b['elapsed']*1000:.0f} ms")
                    st.divider()
                    for prob, idx in zip(res_b["top_prob"], res_b["top_idx"]):
                        label = VGG_CLASS_NAMES[idx.item()]
                        lc, bc, vc = st.columns([2, 5, 1])
                        lc.write(f"**{CLASS_EMOJIS[label]} {label}**")
                        bc.progress(prob.item())
                        vc.write(f"{prob.item():.1%}")