
# DairyFusion AI - Yoghurt Cup Defect Detection and RAG Summary Application

# Import the required libraries
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from ultralytics import YOLO

import dairyfusion_utils as dfu


# Get the folder where this application file is stored
APP_DIR = Path(__file__).parent

# Set the application title, icon, and page layout
st.set_page_config(
    page_title="DairyFusion AI",
    page_icon="🥛",
    layout="wide"
)


# Load the trained YOLO model
# Cache the model so it does not reload every time the page updates
@st.cache_resource
def load_model():
    return YOLO(str(APP_DIR / "best.pt"))


# Load the defect knowledge base and create a retriever
# Cache it to avoid loading it repeatedly
@st.cache_resource
def load_retriever():
    return dfu.DefectRetriever(APP_DIR / "knowledge_base.json")


# Function to read data from a JSON file
def load_json(name):
    p = APP_DIR / name
    return json.load(open(p)) if p.exists() else None


# ------------------------------ SIDEBAR ------------------------------

# Display the application name in the sidebar
st.sidebar.title("🥛 DairyFusion AI")

# Allow the user to select the confidence threshold
conf = st.sidebar.slider(
    "Confidence threshold",
    0.05, 0.95, 0.25, 0.05
)

# Allow the user to select the summary generation method
provider = st.sidebar.selectbox(
    "Summary generator",
    ["template", "gemini", "local"],
    help="template = rule-based (no internet), gemini = Google Gemini API, "
         "local = small offline model (flan-t5)"
)

# Create an empty variable to store the Gemini API key
api_key = ""

# Ask for the API key only when Gemini is selected
if provider == "gemini":
    api_key = st.sidebar.text_input(
        "Gemini API key",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", "AQ.Ab8RN6IqPMqS2nNfk_fWXJGYL6FzrMR8I6k_NZW-nPzU3k4Rsg")
    )


# Create three tabs in the application
tab_inspect, tab_insights, tab_about = st.tabs(
    ["🔍 Inspect a cup", "📊 Insights", "ℹ️ About"]
)


# ------------------------------ INSPECT TAB ------------------------------

with tab_inspect:

    # Display the inspection page heading
    st.header("Yoghurt cup defect inspection")

    # Allow the user to upload an image
    upload = st.file_uploader(
        "Upload a yoghurt cup image",
        type=["jpg", "jpeg", "png"]
    )

    # Continue inspection if an image is uploaded
    if upload is not None:

        # Open the uploaded image and convert it to RGB format
        image = Image.open(upload).convert("RGB")

        # Load the trained model and defect knowledge base
        model, retriever = load_model(), load_retriever()

        # Run the YOLO model to detect defects in the image
        result = model.predict(
            image,
            conf=conf,
            imgsz=640,
            verbose=False
        )[0]

        # Extract the detected objects and their details
        dets = dfu.extract_detections(result, model.names)

        # Convert the predicted image from BGR format to RGB format
        annotated = result.plot()[..., ::-1]

        # Create two columns to display the original and predicted images
        c1, c2 = st.columns(2)

        # Display the uploaded image
        c1.image(
            image,
            caption="Uploaded image",
            width="stretch"
        )

        # Display the image with detected defects
        c2.image(
            annotated,
            caption="Predicted defects",
            width="stretch"
        )

        # Get only the actual defect detections
        defects = dfu.defects_only(dets)

        # Display whether defects were detected
        if defects:
            st.error(f"{len(defects)} defect detection(s) found")
        else:
            st.success("No defect detected above the threshold")

        # Convert the detection results into a DataFrame
        df = pd.DataFrame(dets)

        # Display detection details if results are available
        if not df.empty:

            # Select the required detection columns
            show = df[
                ["class_name", "confidence", "location", "size", "is_defect"]
            ]

            # Display the detection details in a table
            st.dataframe(show, width="stretch")

            # Create two columns for displaying charts
            g1, g2 = st.columns(2)

            # Count the number of detections for each defect class
            counts = show.groupby("class_name").size().reset_index(name="count")

            # Display a bar chart showing detections per class
            g1.plotly_chart(
                px.bar(
                    counts,
                    x="class_name",
                    y="count",
                    title="Detections per class"
                ),
                width="stretch"
            )

            # Display a chart showing confidence scores for each detection
            g2.plotly_chart(
                px.bar(
                    show,
                    x="class_name",
                    y="confidence",
                    color="class_name",
                    title="Confidence per detection",
                    range_y=[0, 1]
                ),
                width="stretch"
            )

        # Retrieve related defect information from the knowledge base
        context = dfu.retrieve_context(retriever, dets)

        # Display the retrieved knowledge in an expandable section
        with st.expander("Retrieved knowledge (RAG context)"):

            # Display the name and description of each retrieved defect
            for c in context:
                st.markdown(
                    f"**{c['entry']['display_name']}** - "
                    f"{c['entry']['description']} "
                    f"*(retrieved by {c['retrieved_by']})*"
                )

        # Generate the inspection summary
        with st.spinner("Generating summary..."):

            summary, used, faith = dfu.generate_summary(
                dets,
                context,
                upload.name,
                provider,
                api_key or None
            )

        # Display the generated inspection summary
        st.subheader("Inspection summary")
        st.write(summary)

        # Display the summary generator and faithfulness check result
        st.caption(
            f"Generated by: {used} | "
            f"Faithfulness check passed: {faith['faithful']}"
        )

        # Create a downloadable inspection report in Markdown format
        report_md = dfu.build_report_markdown(
            upload.name,
            dets,
            summary,
            faith,
            used
        )

        # Create two columns for download options
        d1, d2 = st.columns(2)

        # Allow the user to download the inspection summary
        d1.download_button(
            "⬇️ Download inspection summary (.md)",
            report_md,
            file_name="inspection_summary.md",
            mime="text/markdown"
        )

        # Allow the user to download detection results as a CSV file
        if not df.empty:
            d2.download_button(
                "⬇️ Download detections (.csv)",
                df.to_csv(index=False),
                file_name="detections.csv",
                mime="text/csv"
            )

    # Display a message if no image has been uploaded
    else:
        st.info("Upload an image to start.")


# ------------------------------ INSIGHTS TAB ------------------------------

with tab_insights:

    # Display the dataset and model insights heading
    st.header("Dataset and model insights")

    # Set the path of the class distribution CSV file
    dist = APP_DIR / "class_distribution.csv"

    # Check whether the class distribution file exists
    if dist.exists():

        # Read the class distribution data
        d = pd.read_csv(dist)

        # Display the number of annotations for each class and dataset split
        st.plotly_chart(
            px.bar(
                d,
                x="class_name",
                y="count",
                color="split",
                barmode="group",
                title="Annotations per class and split"
            ),
            width="stretch"
        )

    # Load the model evaluation metrics from the JSON file
    metrics = load_json("metrics.json")

    # Display the evaluation results if available
    if metrics:

        # Convert the per-class metrics into a DataFrame
        m = pd.DataFrame(metrics["per_class"])

        # Get the overall model performance metrics
        o = metrics["overall"]

        # Create four columns to display evaluation scores
        k1, k2, k3, k4 = st.columns(4)

        # Display precision, recall, and mAP scores
        k1.metric("Precision", f"{o['precision']:.3f}")
        k2.metric("Recall", f"{o['recall']:.3f}")
        k3.metric("mAP@0.5", f"{o['mAP50']:.3f}")
        k4.metric("mAP@0.5:0.95", f"{o['mAP50-95']:.3f}")

        # Display a bar chart showing mAP@0.5 for each class
        st.plotly_chart(
            px.bar(
                m,
                x="class",
                y="mAP50",
                title="mAP@0.5 per class",
                range_y=[0, 1]
            ),
            width="stretch"
        )

        # Display the detailed evaluation metrics in a table
        st.dataframe(m, width="stretch")

    # Check whether the confusion matrix image is available
    cm = APP_DIR / "confusion_matrix.png"

    if cm.exists():

        # Display the confusion matrix
        st.image(
            str(cm),
            caption="Confusion matrix",
            width="stretch"
        )

    # Display a message if the required dataset files are missing
    if not dist.exists() and not metrics:
        st.info(
            "Run the notebook's export step to create metrics.json "
            "and class_distribution.csv."
        )


# ------------------------------ ABOUT TAB ------------------------------

with tab_about:

    # Display information about the DairyFusion AI project
    st.markdown("""
**DairyFusion AI** detects defects in yoghurt cup images with **YOLO11**, retrieves matching
knowledge with **semantic search (FAISS + sentence embeddings)** and writes an inspection summary
(**RAG**). Summaries are checked so they only mention defects that were really detected.
This is a learning project - confirm important decisions with a human inspector.
""")
