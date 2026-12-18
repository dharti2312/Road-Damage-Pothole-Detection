import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime
from PIL import Image
import cv2
import tempfile
from database import init_db, add_inspection, get_inspections, get_stats, add_category, get_categories
from detector import detect_image, model_status
from reports import make_pdf

st.set_page_config(page_title="Smart Road Intelligence", page_icon="🛣️", layout="wide")
init_db()
st.markdown("""
<style>
.main {background:#f7f9fc}
[data-testid="stMetric"] {background:white;padding:16px;border-radius:12px;border:1px solid #e7ebf2}
.block-container {padding-top:1.5rem}
</style>
""", unsafe_allow_html=True)

st.title("🛣️ Smart Road Intelligence")
st.caption("AI-assisted road damage inspection and maintenance prioritization")

page = st.sidebar.radio("Navigation", ["Dashboard", "New Inspection", "Inspection History", "Manage Categories", "Model Setup", "How to Use"])
st.sidebar.markdown("---")
st.sidebar.caption("Smart Road Intelligence · Portfolio Project")

roads = get_categories("road")
damages = get_categories("damage")
severities = ["Low", "Medium", "High", "Critical"]

if page == "Dashboard":
    st.subheader("Overview")
    df = get_inspections()
    stats = get_stats()
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total inspections", stats["total"])
    c2.metric("High / critical", stats["urgent"])
    c3.metric("Road types", len(roads))
    c4.metric("Damage categories", len(damages))
    left,right = st.columns(2)
    with left:
        st.markdown("#### Inspections by road type")
        if not df.empty:
            st.bar_chart(df["road_type"].value_counts())
        else:
            st.info("No inspection records yet. Start from New Inspection.")
    with right:
        st.markdown("#### Inspections by severity")
        if not df.empty:
            st.bar_chart(df["severity"].value_counts())
        else:
            st.info("Charts will appear after your first inspection.")
    st.markdown("#### Recent inspections")
    if not df.empty:
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    st.info("Detection requires your own trained road-damage YOLO weights. Without weights, you can still create manual inspection records.")

elif page == "New Inspection":
    st.subheader("Create a road inspection")
    st.write("Upload an image or video. If a trained YOLO model is configured, the app will run automatic detection. You can also record a manual inspection.")
    mode = st.radio("Input type", ["Image", "Video"], horizontal=True)
    uploaded = st.file_uploader("Upload road image" if mode=="Image" else "Upload road video",
                                type=["jpg","jpeg","png"] if mode=="Image" else ["mp4","avi","mov","mkv"])
    col1,col2 = st.columns(2)
    with col1:
        road = st.selectbox("Road type", roads if roads else ["Unspecified"])
        location = st.text_input("Location / GPS coordinates (optional)", placeholder="e.g. Ring Road, Surat or 21.17, 72.83")
    with col2:
        damage = st.selectbox("Damage category (for manual record)", damages if damages else ["Unspecified"])
        severity = st.selectbox("Severity", severities)
    notes = st.text_area("Inspection notes (optional)")
    if uploaded:
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            temp_path = tmp.name
        if mode == "Image":
            st.image(uploaded, caption="Uploaded road image", use_container_width=True)
            if st.button("Run AI detection", type="primary"):
                with st.spinner("Checking configured model..."):
                    result = detect_image(temp_path)
                if result["available"]:
                    st.image(result["image"], caption="Model output", use_container_width=True)
                    st.success(f"Detection completed. {result['count']} object(s) returned by your model.")
                    st.write("Detections:", result["detections"])
                    st.session_state["last_ai_count"] = result["count"]
                else:
                    st.warning(result["message"])
        else:
            st.video(uploaded)
            st.caption("Video is uploaded for inspection. Configure a trained YOLO model to add frame-by-frame video inference in a future extension.")
    if st.button("Save inspection record"):
        if not uploaded:
            st.error("Please upload an image or video before saving.")
        else:
            count = int(st.session_state.get("last_ai_count", 0))
            add_inspection(uploaded.name, mode, road, location, damage, severity, notes, count)
            st.success("Inspection record saved to the local SQLite database.")
            st.session_state["last_ai_count"] = 0

elif page == "Inspection History":
    st.subheader("Inspection history")
    df = get_inspections()
    if df.empty:
        st.info("No saved inspections yet.")
    else:
        search = st.text_input("Filter by road type, damage, or location")
        if search:
            mask = df.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
            df = df[mask]
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), "road_inspections.csv", "text/csv")
        selected = st.selectbox("Choose inspection ID for PDF report", df["id"].tolist())
        row = df[df["id"] == selected].iloc[0].to_dict()
        if st.button("Generate PDF report"):
            pdf = make_pdf(row)
            st.download_button("Download PDF report", pdf, f"inspection_{selected}.pdf", "application/pdf")

elif page == "Manage Categories":
    st.subheader("Manage road types and damage categories")
    st.write("Add custom values here. They are saved in SQLite and appear in the New Inspection form.")
    a,b = st.columns(2)
    with a:
        st.markdown("#### Road types")
        new_road = st.text_input("New road type", key="newroad", placeholder="e.g. Industrial road")
        if st.button("Add road type"):
            if new_road.strip():
                add_category("road", new_road.strip())
                st.success("Road type saved.")
                st.rerun()
        st.write(roads)
    with b:
        st.markdown("#### Damage categories")
        new_damage = st.text_input("New damage category", key="newdamage", placeholder="e.g. Rutting")
        if st.button("Add damage category"):
            if new_damage.strip():
                add_category("damage", new_damage.strip())
                st.success("Damage category saved.")
                st.rerun()
        st.write(damages)

elif page == "Model Setup":
    st.subheader("Connect your trained AI model")
    st.write("This project supports Ultralytics YOLO weights. The ZIP does not include a trained pothole model; you must train/download a suitable model and place its weights at the configured path.")
    st.code("models/best.pt", language="text")
    st.write("Model status:", model_status())
    st.markdown("**Steps**")
    st.markdown("""
1. Prepare an annotated road-damage dataset in YOLO format.
2. Train a YOLO detection model (see `TRAINING_GUIDE.md`).
3. Copy the resulting `best.pt` into the `models` folder.
4. Restart the app and upload a road image.
""")
    st.warning("A generic COCO YOLO model is not a reliable pothole detector. Use a road-damage model trained on suitable labels.")

elif page == "How to Use":
    st.subheader("How to run this project")
    st.markdown("""
1. Install Python 3.10 or 3.11.
2. Extract the ZIP file.
3. Open a terminal inside the extracted project folder.
4. Create a virtual environment and install dependencies.
5. Run `streamlit run app.py`.
6. Open the local URL shown in the terminal (usually http://localhost:8501).

**To add road types or damage categories:** open *Manage Categories*, type a new value, and click Add. The value is saved in the local database and becomes available in future inspections.

**AI model:** the dashboard works for manual inspection records immediately. Automatic detection becomes active after you add your own trained YOLO weights in `models/best.pt`.
""")
    st.markdown("See `README.md` and `TRAINING_GUIDE.md` for detailed instructions.")
