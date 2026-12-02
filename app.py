import os
from pathlib import Path

import streamlit as st
import pandas as pd
from PIL import Image
from dotenv import load_dotenv

from src.rag_engine import initialize_clients, process_pdf, answer_question
from src.defect_detector import predict_defect


# ============================================================
# MACHINEGUARD AI — VISUAL DASHBOARD
# ============================================================

st.set_page_config(
    page_title="MachineGuard AI | Industrial Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets" / "colab_outputs"

# Optional Colab-exported visuals. The app still works if these are absent.
OUTPUT_IMAGES = {
    "Custom CNN Training Curves": ASSET_DIR / "custom_cnn_training_curves.png",
    "Custom CNN Confusion Matrix": ASSET_DIR / "custom_cnn_confusion_matrix.png",
    "MobileNetV2 Training Curves": ASSET_DIR / "mobilenetv2_training_curves.png",
    "MobileNetV2 Confusion Matrix": ASSET_DIR / "mobilenetv2_confusion_matrix.png",
    "Grad-CAM Explanation": ASSET_DIR / "gradcam_result.png",
}
COMPARISON_CSV = BASE_DIR / "models" / "trained" / "model_comparison.csv"

# ----------------------- Styling ----------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 8% 0%, rgba(16,185,129,.10), transparent 26%),
          radial-gradient(circle at 95% 5%, rgba(59,130,246,.10), transparent 24%),
          #0b1220;
        color: #e5edf7;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101b2d 0%, #0d1524 100%);
        border-right: 1px solid rgba(148,163,184,.16);
    }
    [data-testid="stHeader"] { background: rgba(11,18,32,.75); }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f8fafc; }
    p, label, .stMarkdown { color: #cbd5e1; }
    .hero {
        padding: 30px 32px;
        border: 1px solid rgba(148,163,184,.20);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(15,38,56,.98), rgba(18,33,58,.94));
        box-shadow: 0 18px 50px rgba(0,0,0,.22);
        margin: 4px 0 22px 0;
    }
    .eyebrow {
        color: #6ee7b7; font-size: 12px; font-weight: 700;
        letter-spacing: 2px; text-transform: uppercase;
    }
    .hero-title {
        color: #f8fafc; font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(28px, 4vw, 42px); font-weight: 700;
        margin: 8px 0 8px 0; line-height: 1.12;
    }
    .hero-sub { color: #bdcadb; font-size: 15px; max-width: 850px; }
    .pill {
        display:inline-block; padding:6px 11px; margin: 12px 7px 0 0;
        border-radius: 999px; color:#a7f3d0; background:rgba(16,185,129,.12);
        border:1px solid rgba(110,231,183,.25); font-size:12px; font-weight:600;
    }
    .section-kicker {
        color:#6ee7b7; font-size:11px; font-weight:700;
        letter-spacing:1.8px; text-transform:uppercase; margin-bottom:4px;
    }
    .info-card {
        padding:17px 18px; border-radius:16px; min-height:126px;
        background:linear-gradient(145deg, rgba(23,37,59,.96), rgba(16,28,46,.96));
        border:1px solid rgba(148,163,184,.17);
    }
    .info-card .icon { font-size:23px; }
    .info-card .heading { color:#f1f5f9; font-weight:700; margin-top:8px; }
    .info-card .desc { color:#9fb0c5; font-size:13px; margin-top:5px; }
    .result-card {
        padding:20px; border-radius:17px;
        background:linear-gradient(145deg, rgba(6,78,59,.34), rgba(15,35,52,.95));
        border:1px solid rgba(52,211,153,.30);
    }
    .small-muted { color:#94a3b8; font-size:12px; }
    div[data-testid="stMetric"] {
        background: rgba(18,32,51,.82); border:1px solid rgba(148,163,184,.17);
        padding:14px 16px; border-radius:15px;
    }
    .stButton > button {
        border-radius: 11px; font-weight:700; min-height:43px;
        border:1px solid rgba(110,231,183,.25);
    }
    .stTabs [data-baseweb="tab-list"] { gap:8px; }
    .stTabs [data-baseweb="tab"] {
        background:rgba(30,41,59,.65); border-radius:10px 10px 0 0;
        padding:12px 18px; color:#cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background:rgba(16,185,129,.16) !important;
        color:#a7f3d0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------- Cached services -------------------

@st.cache_resource
def load_services(api_key):
    return initialize_clients(api_key)


if not API_KEY:
    st.error("Gemini API key not found. Check that GEMINI_API_KEY is set in your .env file.")
    st.stop()

try:
    gemini_client, collection = load_services(API_KEY)
except Exception as error:
    st.error(f"Could not initialize the maintenance assistant: {error}")
    st.stop()


# ----------------------- Session state ---------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# ----------------------- Sidebar ---------------------------

with st.sidebar:
    st.markdown("## ⚙️ MachineGuard AI")
    st.caption("INDUSTRIAL INTELLIGENCE WORKSPACE")
    st.divider()

    st.markdown("### 📚 Knowledge base")
    try:
        chunk_count = collection.count()
    except Exception:
        chunk_count = 0
    st.metric("Stored document chunks", chunk_count)

    uploaded_pdfs = st.file_uploader(
        "Add equipment / maintenance manuals",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload PDF manuals, then process them to add their content to the searchable knowledge base.",
    )

    if st.button("Process PDF manuals", use_container_width=True, type="primary"):
        if not uploaded_pdfs:
            st.warning("Please select at least one PDF first.")
        else:
            for pdf in uploaded_pdfs:
                try:
                    with st.spinner(f"Processing {pdf.name}..."):
                        result = process_pdf(
                            gemini_client,
                            collection,
                            pdf.getvalue(),
                            pdf.name,
                        )
                    st.success(
                        f"{result['filename']} processed — "
                        f"{result['pages']} pages, {result['chunks']} chunks."
                    )
                except Exception as error:
                    st.error(f"Could not process {pdf.name}: {error}")
            st.rerun()

    st.divider()
    st.markdown("### 🧭 Project modules")
    st.markdown("- 🔍 Steel defect classification")
    st.markdown("- 🧠 Explainable AI (Grad-CAM)")
    st.markdown("- 💬 RAG maintenance assistant")
    st.markdown("- 📊 Model evaluation gallery")
    st.divider()

    if st.button("Clear maintenance chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Academic prototype • NEU-DET steel dataset")


# ----------------------- Hero header -----------------------

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AI FOR SMARTER INDUSTRIAL OPERATIONS</div>
      <div class="hero-title">MachineGuard AI</div>
      <div class="hero-sub">
        An AI-powered industrial defect detection and maintenance assistant.
        Explore steel surface classification, model explainability, evaluation
        outputs, and document-grounded maintenance support in one workspace.
      </div>
      <span class="pill">CNN + Transfer Learning</span>
      <span class="pill">Grad-CAM Explainability</span>
      <span class="pill">Gemini + RAG</span>
      <span class="pill">Streamlit Dashboard</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------- Overview cards --------------------

c1, c2, c3, c4 = st.columns(4)
overview = [
    (c1, "🔍", "Defect classification", "Six NEU-DET surface defect classes"),
    (c2, "🧠", "Deep learning models", "Custom CNN and MobileNetV2"),
    (c3, "🔥", "Explainability", "Grad-CAM visual heatmaps"),
    (c4, "📚", "Maintenance RAG", "Answers grounded in uploaded manuals"),
]
for col, icon, heading, desc in overview:
    with col:
        st.markdown(
            f"""<div class="info-card">
            <div class="icon">{icon}</div>
            <div class="heading">{heading}</div>
            <div class="desc">{desc}</div>
            </div>""",
            unsafe_allow_html=True,
        )

st.write("")
st.markdown('<div class="section-kicker">WORKSPACE</div>', unsafe_allow_html=True)
st.title("Explore project modules")

defect_tab, maintenance_tab, insights_tab, about_tab = st.tabs(
    ["🔍 Defect detection", "💬 Maintenance assistant", "📊 Model insights", "ℹ️ About project"]
)


# ============================================================
# TAB 1 — DEFECT CLASSIFICATION
# ============================================================

with defect_tab:
    st.subheader("Steel surface defect detection")
    st.write(
        "Upload a steel surface image. The trained classifier predicts one of the "
        "six NEU-DET categories."
    )

    left, right = st.columns([1.05, 1.25], gap="large")
    with left:
        uploaded_image = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "bmp"],
            key="steel_image",
        )
        if uploaded_image:
            try:
                image = Image.open(uploaded_image).convert("RGB")
                st.image(image, caption="Input steel surface image", use_container_width=True)
                run_prediction = st.button(
                    "⚡ Analyse image",
                    type="primary",
                    use_container_width=True,
                )
                if run_prediction:
                    with st.spinner("Running the trained defect classifier..."):
                        st.session_state.last_prediction = predict_defect(image)
            except Exception as error:
                st.error(f"Unable to read this image: {error}")
        else:
            st.markdown(
                """<div class="info-card">
                <div class="icon">🖼️</div>
                <div class="heading">Upload a steel image to begin</div>
                <div class="desc">Accepted formats: JPG, JPEG, PNG and BMP.</div>
                </div>""",
                unsafe_allow_html=True,
            )

    with right:
        result = st.session_state.last_prediction
        if result:
            st.markdown('<div class="section-kicker">LATEST MODEL OUTPUT</div>', unsafe_allow_html=True)
            st.markdown(
                f"""<div class="result-card">
                <div class="small-muted">PREDICTED DEFECT</div>
                <h2 style="color:#a7f3d0;margin:5px 0 8px 0;">
                {result['predicted_class'].replace('_', ' ').title()}
                </h2>
                <div class="small-muted">MODEL: {result['model_name']}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            m1, m2 = st.columns(2)
            m1.metric("Softmax score", f"{result['confidence']:.2f}%")
            m2.metric("Classes", len(result["probabilities"]))

            probability_df = pd.DataFrame(
                list(result["probabilities"].items()),
                columns=["Defect class", "Score (%)"],
            )
            probability_df["Defect class"] = (
                probability_df["Defect class"].str.replace("_", " ").str.title()
            )
            probability_df = probability_df.sort_values("Score (%)", ascending=False)
            st.markdown("#### Class-wise scores")
            st.bar_chart(probability_df.set_index("Defect class"))
            with st.expander("View score table"):
                st.dataframe(probability_df, use_container_width=True, hide_index=True)
        else:
            st.info("Your prediction and class-wise scores will appear here after analysis.")

    st.divider()
    st.markdown("#### Supported defect categories")
    defect_names = [
        ("Crazing", "Fine network-like cracks"),
        ("Inclusion", "Foreign material within the surface"),
        ("Patches", "Irregular surface patches"),
        ("Pitted surface", "Small pit-like surface marks"),
        ("Rolled-in scale", "Scale pressed into the steel surface"),
        ("Scratches", "Linear surface marks"),
    ]
    class_cols = st.columns(3)
    for i, (name, description) in enumerate(defect_names):
        with class_cols[i % 3]:
            st.markdown(
                f"""<div class="info-card" style="min-height:95px;margin-bottom:10px;">
                <div class="heading">{name}</div>
                <div class="desc">{description}</div></div>""",
                unsafe_allow_html=True,
            )


# ============================================================
# TAB 2 — MAINTENANCE RAG ASSISTANT
# ============================================================

with maintenance_tab:
    st.subheader("Document-grounded maintenance assistant")
    st.write(
        "Upload equipment manuals from the sidebar, process them, and ask questions "
        "about the information contained in those documents."
    )

    rag_a, rag_b = st.columns(2)
    rag_a.metric("Knowledge-base chunks", collection.count())
    rag_b.metric("Chat messages", len(st.session_state.messages))

    if collection.count() == 0:
        st.info("No document chunks are stored yet. Upload and process a PDF using the sidebar.")
    else:
        st.success("Knowledge base is ready. Ask a question below.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources", [])
            if sources:
                with st.expander("📎 Retrieved document sources"):
                    for idx, source in enumerate(sources, start=1):
                        st.markdown(f"**Source {idx}:** {source.get('source', 'Unknown document')}")
                        st.write(f"Page: {source.get('page', 'Not available')}")
                        if source.get("distance") is not None:
                            st.caption(f"Retrieval distance: {source['distance']:.4f}")
                        st.divider()

    question = st.chat_input("Ask about the uploaded maintenance manual...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if collection.count() == 0:
                answer = "Please upload and process a maintenance PDF before asking questions."
                sources = []
                st.warning(answer)
            else:
                try:
                    with st.spinner("Retrieving manual content and generating an answer..."):
                        answer, sources = answer_question(gemini_client, collection, question)
                    st.markdown(answer)
                    if sources:
                        with st.expander("📎 Retrieved document sources"):
                            for idx, source in enumerate(sources, start=1):
                                st.markdown(f"**Source {idx}:** {source.get('source', 'Unknown document')}")
                                st.write(f"Page: {source.get('page', 'Not available')}")
                                if source.get("distance") is not None:
                                    st.caption(f"Retrieval distance: {source['distance']:.4f}")
                except Exception as error:
                    answer = f"Unable to answer this question: {error}"
                    sources = []
                    st.error(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


# ============================================================
# TAB 3 — COLAB OUTPUTS / MODEL INSIGHTS
# ============================================================

with insights_tab:
    st.subheader("Training and evaluation gallery")
    st.write(
        "This section displays figures exported from the completed Google Colab notebook. "
    )

    if COMPARISON_CSV.exists():
        st.markdown("#### Model comparison")
        try:
            comparison_df = pd.read_csv(COMPARISON_CSV)
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        except Exception as error:
            st.warning(f"Could not read model_comparison.csv: {error}")
    else:
        st.info(
            "Model comparison CSV not found. Expected location: "
            "models/trained/model_comparison.csv"
        )

    for title, image_path in OUTPUT_IMAGES.items():
        st.markdown(f"#### {title}")
        if image_path.exists():
            st.image(str(image_path), use_container_width=True)
        else:
            st.info(
                f"Image not added yet. Save the corresponding Colab output as: "
                f"assets/colab_outputs/{image_path.name}"
            )


# ============================================================
# TAB 4 — ABOUT / PROJECT WORKFLOW
# ============================================================

with about_tab:
    st.subheader("About MachineGuard AI")
    st.write(
        "MachineGuard AI is a prototype demonstrating two independent AI "
        "pipelines through one Streamlit dashboard."
    )

    st.markdown("#### Pipeline 1 — Steel defect classification")
    steps = st.columns(4)
    pipeline_1 = [
        ("01", "Input image", "Upload a steel surface image"),
        ("02", "Preprocessing", "Resize, tensor conversion and normalization"),
        ("03", "Classification", "Custom CNN / MobileNetV2"),
        ("04", "Explanation", "Grad-CAM visualisation from the Colab workflow"),
    ]
    for col, (number, title, desc) in zip(steps, pipeline_1):
        with col:
            st.markdown(
                f"""<div class="info-card">
                <div class="eyebrow">{number}</div>
                <div class="heading">{title}</div>
                <div class="desc">{desc}</div></div>""",
                unsafe_allow_html=True,
            )

    st.markdown("#### Pipeline 2 — RAG maintenance assistant")
    rag_steps = st.columns(5)
    pipeline_2 = [
        ("01", "PDF upload", "Equipment manual"),
        ("02", "Extraction", "PyMuPDF"),
        ("03", "Embeddings", "Gemini embeddings"),
        ("04", "Vector search", "ChromaDB"),
        ("05", "Answer", "Gemini with retrieved context"),
    ]
    for col, (number, title, desc) in zip(rag_steps, pipeline_2):
        with col:
            st.markdown(
                f"""<div class="info-card">
                <div class="eyebrow">{number}</div>
                <div class="heading">{title}</div>
                <div class="desc">{desc}</div></div>""",
                unsafe_allow_html=True,
            )

