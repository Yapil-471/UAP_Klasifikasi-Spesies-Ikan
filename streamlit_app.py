"""Versi Streamlit dari aplikasi klasifikasi ikan (memakai inferensi yang sama dengan Flask)."""
import base64
import io
import json
from pathlib import Path

import streamlit as st
from PIL import Image

from app.inference import Classifier, available_models
from app.preprocess import load_rgb

REPORTS = Path(__file__).parent / "reports"

st.set_page_config(page_title="FishLens", page_icon="🐟", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ocean-bg: #071821;
        --ocean-panel: #102731;
        --ocean-panel-soft: #132f39;
        --ocean-border: rgba(167, 220, 220, .14);
        --ocean-text: #eaf5f4;
        --ocean-muted: #9cb8bc;
        --ocean-accent: #50dfc0;
        --ocean-blue: #62bbff;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(35, 136, 143, .18), transparent 34rem),
            radial-gradient(ellipse at 96% 12%, rgba(56, 117, 184, .12), transparent 30rem),
            var(--ocean-bg);
        background-size: 130% 130%, 130% 130%, auto;
        color: var(--ocean-text);
        animation: ocean-drift 22s ease-in-out infinite alternate;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMain"] { color: var(--ocean-text); }
    .block-container {
        max-width: 1240px;
        padding-top: 2.8rem;
        padding-bottom: 4rem;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"] {
        color: var(--ocean-muted);
    }

    .hero {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        padding: clamp(1.7rem, 4vw, 3.2rem);
        margin: .4rem 0 1.7rem;
        border: 1px solid rgba(133, 221, 212, .22);
        border-radius: 28px;
        background:
            radial-gradient(circle at 88% 40%, rgba(77, 222, 190, .16), transparent 15rem),
            linear-gradient(118deg, #123843 0%, #102832 56%, #132d40 100%);
        box-shadow: 0 24px 70px rgba(0, 0, 0, .24), inset 0 1px rgba(255,255,255,.05);
        animation: fade-rise .8s cubic-bezier(.2, .75, .25, 1) both;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 250px;
        height: 250px;
        right: 7%;
        top: -150px;
        border: 1px solid rgba(102, 222, 208, .15);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(102, 222, 208, .035), 0 0 0 58px rgba(102, 222, 208, .025);
        pointer-events: none;
        animation: ring-breathe 7s ease-in-out infinite alternate;
    }
    .hero-copy {
        position: relative;
        z-index: 1;
        animation: fade-rise .8s .12s cubic-bezier(.2, .75, .25, 1) both;
    }
    .hero-kicker, .section-kicker {
        color: var(--ocean-accent);
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero-title {
        margin: .45rem 0 .55rem;
        color: #f3fbfa;
        font-size: clamp(2.5rem, 6vw, 4.1rem);
        font-weight: 800;
        letter-spacing: -.055em;
        line-height: 1;
    }
    .hero-description {
        max-width: 650px;
        margin: 0;
        color: #b7d0d1;
        font-size: 1.02rem;
        line-height: 1.7;
    }
    .hero-mark {
        position: relative;
        z-index: 1;
        display: grid;
        width: 112px;
        height: 112px;
        flex: 0 0 112px;
        place-items: center;
        border: 1px solid rgba(133, 221, 212, .3);
        border-radius: 30px;
        background: rgba(8, 29, 38, .52);
        box-shadow: inset 0 0 30px rgba(70, 212, 188, .1), 0 14px 36px rgba(0,0,0,.2);
        font-size: 3.6rem;
        transform: rotate(3deg);
        animation: fish-float 5s ease-in-out infinite;
        will-change: transform;
    }
    .section-kicker { margin: 1.1rem 0 .4rem; }
    h2, h3 { color: var(--ocean-text) !important; }

    @keyframes fade-rise {
        from { opacity: 0; transform: translateY(16px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fish-float {
        0%, 100% { transform: translateY(0) rotate(3deg); }
        50% { transform: translateY(-9px) rotate(-1deg); }
    }
    @keyframes ring-breathe {
        from { transform: scale(.94); opacity: .55; }
        to { transform: scale(1.06); opacity: 1; }
    }
    @keyframes ocean-drift {
        from { background-position: 0% 0%, 100% 0%, 0 0; }
        to { background-position: 18% 22%, 78% 18%, 0 0; }
    }

    [data-baseweb="tab-list"] {
        gap: .55rem;
        border-bottom: 1px solid var(--ocean-border);
    }
    [data-baseweb="tab"] {
        height: 3.25rem;
        padding: 0 1.2rem;
        border-radius: 12px 12px 0 0;
        color: var(--ocean-muted);
        font-weight: 650;
        transition: color .2s ease, background-color .2s ease, transform .2s ease;
    }
    [data-baseweb="tab"]:hover {
        color: var(--ocean-text);
        background: rgba(80, 223, 192, .06);
        transform: translateY(-2px);
    }
    [data-baseweb="tab"][aria-selected="true"] {
        color: var(--ocean-accent);
        background: rgba(80, 223, 192, .08);
    }
    [data-baseweb="tab-highlight"] { background-color: var(--ocean-accent); }
    [data-testid="stFileUploader"] section {
        border: 1px dashed rgba(102, 208, 201, .4);
        border-radius: 18px;
        background: rgba(16, 39, 49, .72);
        transition: border-color .25s ease, background-color .25s ease, transform .25s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--ocean-accent);
        background: rgba(19, 53, 62, .85);
        transform: translateY(-2px);
    }
    [data-testid="stFileUploader"] label,
    [data-testid="stSlider"] label,
    [data-testid="stRadio"] label { color: var(--ocean-text) !important; }
    [data-testid="stSlider"] [role="slider"] { background: var(--ocean-accent); }
    [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p { color: var(--ocean-text); }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--ocean-border);
        border-radius: 20px;
        background: linear-gradient(145deg, rgba(18, 45, 55, .9), rgba(13, 34, 43, .9));
        box-shadow: 0 16px 38px rgba(0, 0, 0, .16);
        transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-3px);
        border-color: rgba(80, 223, 192, .3);
        box-shadow: 0 20px 46px rgba(0, 0, 0, .24);
    }
    [data-testid="stMetric"] {
        padding: .8rem 1rem;
        border: 1px solid var(--ocean-border);
        border-radius: 14px;
        background: rgba(7, 24, 33, .45);
        transition: transform .2s ease, border-color .2s ease, background-color .2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(80, 223, 192, .32);
        background: rgba(15, 47, 56, .8);
    }
    [data-testid="stMetricLabel"] { color: var(--ocean-muted) !important; }
    [data-testid="stMetricValue"] { color: var(--ocean-text) !important; }
    [data-testid="stTable"] {
        overflow: hidden;
        border: 1px solid var(--ocean-border);
        border-radius: 16px;
        background: rgba(16, 39, 49, .72);
    }
    [data-testid="stTable"] table { border-collapse: collapse; }
    [data-testid="stTable"] thead tr { background: rgba(80, 223, 192, .09); }
    [data-testid="stTable"] th {
        color: var(--ocean-accent);
        font-weight: 700;
        white-space: nowrap;
    }
    [data-testid="stTable"] td { color: var(--ocean-text); }
    [data-testid="stTable"] th, [data-testid="stTable"] td {
        border-bottom: 1px solid var(--ocean-border);
        padding: .8rem .9rem;
    }
    [data-testid="stAlert"] { border-radius: 14px; }
    [data-testid="stImage"] img { border-radius: 14px; }
    div.stButton > button {
        border: 1px solid rgba(80, 223, 192, .35);
        border-radius: 12px;
        background: rgba(80, 223, 192, .1);
        color: var(--ocean-accent);
        transition: transform .2s ease, background-color .2s ease, box-shadow .2s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        background: rgba(80, 223, 192, .18);
        box-shadow: 0 8px 22px rgba(36, 185, 157, .14);
    }
    @media (prefers-reduced-motion: reduce) {
        *, *:before, *:after {
            animation-duration: .01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: .01ms !important;
        }
    }
    @media (max-width: 640px) {
        .block-container { padding: 1.2rem 1rem 3rem; }
        .hero { align-items: flex-start; }
        .hero-mark { width: 72px; height: 72px; flex-basis: 72px; border-radius: 20px; font-size: 2.4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_classifier(key):
    return Classifier(key)


def overlay(img, data_uri, alpha):
    heat = Image.open(io.BytesIO(base64.b64decode(data_uri.split(",")[1]))).convert("RGB")
    return Image.blend(img, heat, alpha)


st.markdown(
    """
    <div class="hero">
      <div class="hero-copy">
        <div class="hero-kicker">AI-powered fish recognition</div>
        <div class="hero-title">FishLens</div>
        <p class="hero-description">
          Kenali spesies ikan lewat kecerdasan visual. Bandingkan prediksi dua model
          dan lihat bagian gambar yang menjadi fokus AI dengan Grad-CAM.
        </p>
      </div>
      <div class="hero-mark" aria-hidden="true">🐟</div>
    </div>
    """,
    unsafe_allow_html=True,
)

models = available_models()
tab_predict, tab_eval = st.tabs(["Prediksi", "Evaluasi model"])

with tab_predict:
    st.markdown('<div class="section-kicker">Eksplorasi spesies</div>', unsafe_allow_html=True)
    st.subheader("Mulai dari sebuah foto")
    st.caption("Unggah foto ikan yang jelas untuk membandingkan hasil ResNet50 dan MobileNetV2.")
    upload = st.file_uploader(
        "Pilih foto ikan · JPG, PNG, atau WEBP",
        type=["jpg", "jpeg", "png", "webp"],
    )
    alpha = st.slider("Intensitas overlay Grad-CAM", 0.0, 0.8, 0.45)
    if upload:
        try:
            img = load_rgb(upload)
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("File tidak bisa dibaca sebagai gambar.")
            st.stop()
        img.thumbnail((720, 720))
        for col, (key, name) in zip(st.columns(len(models)), models.items()):
            result = get_classifier(key).predict(img)
            with col:
                with st.container(border=True):
                    st.markdown('<div class="section-kicker">Hasil model</div>', unsafe_allow_html=True)
                    st.subheader(name)
                    options = {f"{t['label']} · {t['prob']:.1%}": t for t in result["top"]}
                    pick = st.radio("Tampilkan heatmap kelas", list(options), key=key)
                    st.image(overlay(img, options[pick]["heatmap"], alpha), use_container_width=True)
                    st.metric("Waktu inferensi", f"{result['time_ms']} ms")
    else:
        st.info("Foto yang diunggah akan ditampilkan berdampingan dengan heatmap dari kedua model.")

with tab_eval:
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    data_summary = json.loads((REPORTS / "data_summary.json").read_text())
    st.markdown('<div class="section-kicker">Performa model</div>', unsafe_allow_html=True)
    st.subheader("Evaluasi pada data uji")
    data_cols = st.columns(4)
    data_cols[0].metric("Foto asli", f"{data_summary['total_original']:,}")
    data_cols[1].metric("Hasil augmentasi", f"{data_summary['total_augmented']:,}")
    data_cols[2].metric("Total gambar", f"{data_summary['total_images']:,}")
    data_cols[3].metric("Rasio augmentasi", f"1:{data_summary['ratio']}")
    st.info(
        f"Jumlah saat ini {data_summary['total_images']:,} gambar dengan rasio maksimal "
        f"1:{data_summary['ratio']}."
    )
    st.table([
        {
            "Model": model["name"],
            "Akurasi": f"{model['accuracy']:.2%}",
            "Presisi": f"{model['precision']:.2%}",
            "Recall": f"{model['recall']:.2%}",
            "F1 (macro)": f"{model['f1']:.2%}",
            "Akurasi foto asli": f"{model['accuracy_original']:.2%}",
            "Ukuran (MB)": f"{model['size_mb']}",
            "Waktu (ms)": f"{model['latency_ms']}",
        }
        for model in metrics["models"].values()
    ])

    st.markdown('<div class="section-kicker">Analisis prediksi</div>', unsafe_allow_html=True)
    st.subheader("Confusion matrix")
    matrix_cols = st.columns(len(models))
    for col, (key, name) in zip(matrix_cols, models.items()):
        with col:
            with st.container(border=True):
                st.image(
                    str(REPORTS / f"cm_{key}.png"),
                    caption=f"Confusion matrix · {name}",
                    use_container_width=True,
                )

    with st.expander("Lihat riwayat training"):
        history_cols = st.columns(len(models))
        for col, (key, name) in zip(history_cols, models.items()):
            with col:
                st.markdown(f"**{name}**")
                with st.container(border=True):
                    st.image(
                        str(REPORTS / f"history_{key}.png"),
                        caption=f"Riwayat training · {name}",
                        use_container_width=True,
                    )
