
import json
import hashlib
import logging
import time

import pandas as pd
import streamlit as st

from model_service import LipSpeakAppService


logger = logging.getLogger(__name__)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LipSpeak AI",
    page_icon="🎬",
    layout="wide"
)

SUPPORTED_FORMATS = [
    "mp4", "mpg", "mpeg", "avi", "mov", "m4v"
]

MAX_BATCH_FILES = 25
MAX_BATCH_SIZE = 100 * 1024 * 1024

# ==========================================
# APPLICATION STYLING
# ==========================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
    }

    .hero {
        background: linear-gradient(
            120deg,
            #0f172a,
            #1e3a8a
        );
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        font-size: 42px;
        margin-bottom: 5px;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 17px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #64748b55;
        border-radius: 12px;
        padding: 15px;
    }

    div.stButton > button {
        width: 100%;
        min-height: 48px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    """
    <div class="hero">
        <h1>LipSpeak AI</h1>
        <p>Intelligent Visual Speech Recognition</p>
        <p>
            Deep Learning · Computer Vision ·
            Databricks MLOps
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# LOAD MODEL ONCE
# ==========================================

@st.cache_resource(show_spinner=False)
def load_model_service():
    return LipSpeakAppService()


with st.spinner("Loading LipSpeak V3 model..."):

    try:
        service = load_model_service()
        model_info = service.get_model_info()

    except Exception:
        logger.exception("Model initialization failed")

        st.error(
            "Model initialization failed. "
            "Please check Databricks App logs."
        )

        st.stop()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("LipSpeak AI")

    st.success("Model Ready")

    st.divider()

    st.subheader("Model Information")

    st.write("**Model:** LipSpeakNet V3")

    st.write(
        "**Version:**",
        model_info["model_version"]
    )

    st.write("**Device:** CPU")

    st.write(
        "**Checkpoint Epoch:**",
        model_info["checkpoint_epoch"]
    )

    st.write("**Parameters:** 1,460,399")

    st.write("**Vocabulary:** 51 words")

    st.success("Frozen checkpoint verified")

    st.divider()

    st.subheader("Architecture")

    st.markdown(
        """
        - 3D CNN
        - Bidirectional LSTM
        - Temporal Attention
        - Multi-Task Learning
        - Hybrid CTC Decoder
        """
    )

    st.divider()

    st.subheader("Application Features")

    st.markdown(
        """
        - Single video inference
        - Batch video inference
        - Prediction analytics
        - Latency monitoring
        - CSV and JSON exports
        """
    )

    st.divider()

    st.caption("Powered by Databricks Apps")

# ==========================================
# PERFORMANCE METRICS
# ==========================================

st.subheader("Model Performance")

st.caption(
    "Historical held-out GRID test evaluation "
    "on 1,000 videos from one unseen speaker."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Word Accuracy", "88.65%")
c2.metric("Word Error Rate", "11.35%")
c3.metric("Character Error Rate", "5.77%")
c4.metric("Sentence Accuracy", "49.50%")

st.divider()

# ==========================================
# APPLICATION TABS
# ==========================================

prediction_tab, batch_tab, analytics_tab, about_tab = st.tabs(
    [
        "Speech Recognition",
        "Batch Inference",
        "Model Analytics",
        "About Project"
    ]
)

# ==========================================
# SINGLE VIDEO INFERENCE
# ==========================================

with prediction_tab:

    st.subheader("Upload a Silent Video")

    st.info(
        "Upload a GRID-style video approximately "
        "3 seconds long with one clearly visible "
        "frontal face."
    )

    uploaded_file = st.file_uploader(
        "Choose a video",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=False,
        key="single_video_uploader",
        help="Maximum upload size: 50 MB"
    )

    if uploaded_file is not None:

        video_bytes = uploaded_file.getvalue()

        video_key = (
            uploaded_file.name,
            hashlib.sha256(video_bytes).hexdigest()
        )

        if st.session_state.get("video_key") != video_key:

            st.session_state.pop(
                "prediction_result",
                None
            )

            st.session_state["video_key"] = video_key

        left, right = st.columns(2)

        with left:

            st.markdown("#### Video Information")

            if uploaded_file.name.lower().endswith(".mp4"):

                st.video(
                    video_bytes,
                    format="video/mp4"
                )

            else:

                st.caption(
                    "Browser preview is unavailable "
                    "for this format. Prediction "
                    "is still supported."
                )

            st.write(
                "**Filename:**",
                uploaded_file.name
            )

            st.write(
                "**File Size:**",
                f"{len(video_bytes) / 1024**2:.2f} MB"
            )

        with right:

            st.markdown("#### Generate Transcript")

            st.write(
                "Analyse visual mouth movements "
                "and generate a predicted sentence."
            )

            if st.button(
                "Generate Transcript",
                type="primary",
                use_container_width=True,
                key="single_predict_button"
            ):

                st.session_state.pop(
                    "prediction_result",
                    None
                )

                with st.spinner(
                    "Analysing lip movements..."
                ):

                    try:

                        result = service.predict(
                            video_bytes,
                            uploaded_file.name
                        )

                        st.session_state[
                            "prediction_result"
                        ] = result

                    except ValueError as exc:

                        st.error(str(exc))

                    except Exception:

                        logger.exception(
                            "Single prediction failed"
                        )

                        st.error(
                            "Prediction failed. "
                            "Check the application logs."
                        )

        result = st.session_state.get(
            "prediction_result"
        )

        if result is not None:

            st.divider()

            st.subheader("Predicted Transcript")

            st.success(result["transcript"])

            a, b, c, d = st.columns(4)

            a.metric(
                "Word Count",
                result["word_count"]
            )

            b.metric(
                "Lip Detection",
                f"{result['preprocessing']['detection_rate']:.1%}"
            )

            c.metric(
                "Grammar",
                "Valid"
                if result["grammar_valid"]
                else "Invalid"
            )

            d.metric(
                "Processing Time",
                f"{result['timing_ms']['end_to_end']:.0f} ms"
            )

            st.markdown(
                "#### Individual Word Predictions"
            )

            rows = []

            for word in result["word_predictions"]:

                rows.append({
                    "Position":
                        word["position"],

                    "Predicted Word":
                        word["predicted_word"],

                    "Head Probability (%)":
                        round(
                            word[
                                "selected_word_head_probability"
                            ] * 100,
                            2
                        ),

                    "Head Agreement":
                        word["hybrid_head_agreement"]
                })

            word_df = pd.DataFrame(rows)

            st.dataframe(
                word_df,
                hide_index=True,
                use_container_width=True
            )

            st.bar_chart(
                word_df.set_index("Position")[
                    "Head Probability (%)"
                ]
            )

            st.caption(
                "Head probabilities are uncalibrated "
                "model scores, not guaranteed "
                "prediction confidence."
            )

            with st.expander(
                "Alternative Decoder Predictions"
            ):

                st.json(
                    result["alternative_predictions"]
                )

            with st.expander(
                "Preprocessing Information"
            ):

                st.json(result["preprocessing"])
                st.json(result["video"])

            with st.expander("Processing Latency"):

                st.json(result["timing_ms"])

            with st.expander("Prediction Warnings"):

                for warning in result["warnings"]:
                    st.warning(warning)

            st.download_button(
                label="Download Prediction JSON",
                data=json.dumps(result, indent=2),
                file_name="lipspeak_prediction.json",
                mime="application/json",
                key="download_single_json"
            )

    else:

        st.session_state.pop(
            "prediction_result",
            None
        )

        st.session_state.pop(
            "video_key",
            None
        )

        st.caption("Upload a video to begin.")

# ==========================================
# BATCH VIDEO INFERENCE
# ==========================================

with batch_tab:

    st.subheader("Batch Video Inference")

    st.info(
        "Upload multiple GRID-style videos and "
        "generate predictions automatically. "
        "Each video is processed individually."
    )

    batch_files = st.file_uploader(
        "Choose multiple videos",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=True,
        key="batch_video_uploader",
        help=(
            "Maximum 25 videos, 50 MB per video "
            "and 100 MB combined per batch."
        )
    )

    if batch_files:

        total_files = len(batch_files)

        total_bytes = sum(
            file.size for file in batch_files
        )

        a, b = st.columns(2)

        a.metric(
            "Selected Videos",
            total_files
        )

        b.metric(
            "Combined Upload Size",
            f"{total_bytes / 1024**2:.2f} MB"
        )

        oversized_files = [
            file.name
            for file in batch_files
            if file.size > 50 * 1024 * 1024
        ]

        filenames = [
            file.name
            for file in batch_files
        ]

        if total_files > MAX_BATCH_FILES:

            st.session_state.pop(
                "batch_results", None
            )

            st.error(
                f"Maximum {MAX_BATCH_FILES} "
                "videos per batch."
            )

        elif total_bytes > MAX_BATCH_SIZE:

            st.session_state.pop(
                "batch_results", None
            )

            st.error(
                "Combined upload size must "
                "not exceed 100 MB."
            )

        elif oversized_files:

            st.session_state.pop(
                "batch_results", None
            )

            st.error(
                "These files exceed 50 MB: "
                + ", ".join(oversized_files)
            )

        elif len(set(filenames)) != total_files:

            st.session_state.pop(
                "batch_results", None
            )

            st.error(
                "Duplicate filenames detected. "
                "Please use unique filenames."
            )

        else:

            batch_key = tuple(
                (
                    file.name,
                    hashlib.sha256(
                        file.getbuffer()
                    ).hexdigest()
                )
                for file in batch_files
            )

            if st.session_state.get(
                "batch_key"
            ) != batch_key:

                st.session_state.pop(
                    "batch_results",
                    None
                )

                st.session_state.pop(
                    "batch_duration",
                    None
                )

                st.session_state[
                    "batch_key"
                ] = batch_key

            files_df = pd.DataFrame([
                {
                    "Filename": file.name,
                    "Size (MB)": round(
                        file.size / 1024**2,
                        2
                    )
                }
                for file in batch_files
            ])

            with st.expander(
                "Selected Video Files",
                expanded=True
            ):

                st.dataframe(
                    files_df,
                    hide_index=True,
                    use_container_width=True
                )

            if st.button(
                "Run Batch Predictions",
                type="primary",
                use_container_width=True,
                key="run_batch_predictions"
            ):

                st.session_state.pop(
                    "batch_results",
                    None
                )

                results = []

                progress_bar = st.progress(0)

                status_text = st.empty()

                batch_start = time.perf_counter()

                for index, uploaded_video in enumerate(
                    batch_files
                ):

                    status_text.info(
                        f"Processing {index + 1}"
                        f"/{total_files}: "
                        f"{uploaded_video.name}"
                    )

                    record = {
                        "filename":
                            uploaded_video.name,

                        "cloud_prediction": "",

                        "cloud_status": "failed",

                        "cloud_latency_ms": None,

                        "service_latency_ms": None,

                        "preprocessing_ms": None,

                        "inference_ms": None,

                        "grammar_valid": None,

                        "detection_rate": None,

                        "word_count": None,

                        "model_version": None,

                        "checkpoint_epoch": None,

                        "checkpoint_sha256": None,

                        "cloud_error": ""
                    }

                    start = time.perf_counter()

                    try:

                        result = service.predict(
                            uploaded_video.getvalue(),
                            uploaded_video.name
                        )

                        elapsed_ms = (
                            time.perf_counter() - start
                        ) * 1000

                        timing = result["timing_ms"]

                        model = result["model"]

                        record.update({

                            "cloud_prediction":
                                result["transcript"],

                            "cloud_status":
                                "success",

                            "cloud_latency_ms":
                                round(
                                    timing["end_to_end"],
                                    2
                                ),

                            "service_latency_ms":
                                round(elapsed_ms, 2),

                            "preprocessing_ms":
                                timing.get(
                                    "preprocessing_total"
                                ),

                            "inference_ms":
                                timing.get(
                                    "inference_total"
                                ),

                            "grammar_valid":
                                result["grammar_valid"],

                            "detection_rate":
                                result["preprocessing"][
                                    "detection_rate"
                                ],

                            "word_count":
                                result["word_count"],

                            "model_version":
                                model["model_version"],

                            "checkpoint_epoch":
                                model["checkpoint_epoch"],

                            "checkpoint_sha256":
                                model.get(
                                    "checkpoint_sha256"
                                )
                        })

                    except ValueError as exc:

                        record["cloud_error"] = str(exc)

                    except Exception:

                        logger.exception(
                            "Batch prediction failed"
                        )

                        record["cloud_error"] = (
                            "Prediction failed. "
                            "Check application logs."
                        )

                    finally:

                        if record["service_latency_ms"] is None:

                            record["service_latency_ms"] = round(
                                (
                                    time.perf_counter() - start
                                ) * 1000,
                                2
                            )

                    results.append(record)

                    progress_bar.progress(
                        (index + 1) / total_files
                    )

                total_seconds = (
                    time.perf_counter() - batch_start
                )

                st.session_state[
                    "batch_results"
                ] = results

                st.session_state[
                    "batch_duration"
                ] = total_seconds

                status_text.success(
                    f"Processed all {total_files} videos "
                    f"in {total_seconds:.2f} seconds."
                )

            # ==========================================
            # BATCH RESULTS
            # ==========================================

            batch_results = st.session_state.get(
                "batch_results"
            )

            if batch_results is not None:

                results_df = pd.DataFrame(
                    batch_results
                )

                successful = results_df[
                    results_df["cloud_status"] == "success"
                ]

                failed = results_df[
                    results_df["cloud_status"] == "failed"
                ]

                total = len(results_df)

                success_count = len(successful)

                failed_count = len(failed)

                success_rate = (
                    success_count / total * 100
                    if total > 0
                    else 0
                )

                mean_latency = (
                    successful[
                        "cloud_latency_ms"
                    ].mean()
                    if success_count > 0
                    else None
                )

                st.divider()

                st.subheader(
                    "Batch Prediction Results"
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Total Videos",
                    total
                )

                c2.metric(
                    "Successful",
                    success_count
                )

                c3.metric(
                    "Failed",
                    failed_count
                )

                c4.metric(
                    "Success Rate",
                    f"{success_rate:.1f}%"
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Average Pipeline Latency",
                    f"{mean_latency:.2f} ms"
                    if mean_latency is not None
                    else "N/A"
                )

                batch_duration = st.session_state.get(
                    "batch_duration",
                    0
                )

                b.metric(
                    "Total Batch Time",
                    f"{batch_duration:.2f} s"
                )

                grammar_rate = (
                    successful[
                        "grammar_valid"
                    ].mean() * 100
                    if success_count > 0
                    else None
                )

                c.metric(
                    "Valid Grammar Rate",
                    f"{grammar_rate:.1f}%"
                    if grammar_rate is not None
                    else "N/A"
                )

                st.caption(
                    "Success rate measures completed "
                    "predictions, not transcription accuracy."
                )

                st.dataframe(
                    results_df[
                        [
                            "filename",
                            "cloud_prediction",
                            "cloud_status",
                            "cloud_latency_ms",
                            "grammar_valid",
                            "detection_rate",
                            "cloud_error"
                        ]
                    ],
                    hide_index=True,
                    use_container_width=True
                )

                # ======================================
                # LATENCY ANALYTICS
                # ======================================

                if not successful.empty:

                    st.divider()

                    st.subheader(
                        "Batch Latency Analytics"
                    )

                    latency = successful[
                        "cloud_latency_ms"
                    ]

                    l1, l2, l3, l4 = st.columns(4)

                    l1.metric(
                        "Minimum",
                        f"{latency.min():.2f} ms"
                    )

                    l2.metric(
                        "Median",
                        f"{latency.median():.2f} ms"
                    )

                    l3.metric(
                        "P95",
                        f"{latency.quantile(0.95):.2f} ms"
                    )

                    l4.metric(
                        "Maximum",
                        f"{latency.max():.2f} ms"
                    )

                    st.bar_chart(
                        successful.set_index(
                            "filename"
                        )["cloud_latency_ms"]
                    )

                    st.caption(
                        "Pipeline latency includes video "
                        "preprocessing, model inference "
                        "and decoding. It excludes browser "
                        "upload and network transfer."
                    )

                    st.subheader(
                        "Lip Detection Performance"
                    )

                    detection_df = successful[
                        ["filename", "detection_rate"]
                    ].copy()

                    detection_df[
                        "Detection Rate (%)"
                    ] = (
                        detection_df["detection_rate"] * 100
                    )

                    st.bar_chart(
                        detection_df.set_index(
                            "filename"
                        )["Detection Rate (%)"]
                    )

                # ======================================
                # FAILED VIDEOS
                # ======================================

                if not failed.empty:

                    st.warning(
                        f"{failed_count} video(s) failed. "
                        "Other videos were processed normally."
                    )

                    with st.expander(
                        "Failed Video Details"
                    ):

                        st.dataframe(
                            failed[
                                [
                                    "filename",
                                    "cloud_error"
                                ]
                            ],
                            hide_index=True,
                            use_container_width=True
                        )

                # ======================================
                # EXPORT RESULTS
                # ======================================

                st.divider()

                st.subheader(
                    "Download Batch Results"
                )

                st.write(
                    "Export all predictions, latency "
                    "measurements and model information."
                )

                # Protect spreadsheet exports from
                # formula-like filenames or text.

                def safe_csv_value(value):

                    if isinstance(value, str):

                        if value.lstrip().startswith(
                            ("=", "+", "-", "@", "\t", "\r")
                        ):

                            return "'" + value

                    return value

                csv_df = results_df.copy()

                for column in csv_df.select_dtypes(
                    include=["object", "string"]
                ).columns:

                    csv_df[column] = csv_df[
                        column
                    ].map(safe_csv_value)

                export_left, export_right = st.columns(2)

                with export_left:

                    st.download_button(
                        label="Download Batch Results CSV",
                        data=csv_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="lipspeak_batch_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key="download_batch_csv"
                    )

                with export_right:

                    st.download_button(
                        label="Download Batch Results JSON",
                        data=json.dumps(
                            batch_results,
                            indent=4
                        ),
                        file_name="lipspeak_batch_results.json",
                        mime="application/json",
                        use_container_width=True,
                        key="download_batch_json"
                    )

                with st.expander(
                    "Complete Batch Results"
                ):

                    st.dataframe(
                        results_df,
                        hide_index=True,
                        use_container_width=True
                    )

    else:

        st.session_state.pop(
            "batch_results",
            None
        )

        st.session_state.pop(
            "batch_key",
            None
        )

        st.session_state.pop(
            "batch_duration",
            None
        )

        st.caption(
            "Upload multiple videos to begin "
            "batch inference."
        )

# ==========================================
# MODEL ANALYTICS
# ==========================================

with analytics_tab:

    st.subheader("Model Evolution")

    st.caption(
        "Historical validation results. "
        "Lower WER and CER are better."
    )

    comparison = pd.DataFrame({

        "Model": [
            "V1 Baseline",
            "V2 Expanded",
            "V3 Multi-Task"
        ],

        "WER (%)": [
            34.05,
            12.92,
            12.53
        ],

        "CER (%)": [
            25.17,
            7.65,
            7.88
        ],

        "Sentence Accuracy (%)": [
            7.30,
            42.60,
            44.60
        ]
    })

    left, right = st.columns(2)

    with left:

        st.markdown("#### Word Error Rate")

        st.bar_chart(
            comparison.set_index(
                "Model"
            )["WER (%)"]
        )

    with right:

        st.markdown("#### Sentence Accuracy")

        st.bar_chart(
            comparison.set_index(
                "Model"
            )["Sentence Accuracy (%)"]
        )

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.metric(
        "Relative Validation WER Reduction",
        "63.19%"
    )

    st.divider()

    st.subheader("Dataset Information")

    a, b, c = st.columns(3)

    a.metric(
        "Training Videos",
        "19,980"
    )

    b.metric(
        "Validation Videos",
        "1,000"
    )

    c.metric(
        "Test Videos",
        "1,000"
    )

    st.caption(
        "20 training speakers, one validation "
        "speaker and one held-out test speaker."
    )

    st.divider()

    st.subheader(
        "Held-Out Test Decoder Comparison"
    )

    decoder_comparison = pd.DataFrame({

        "Decoder": [
            "Greedy CTC",
            "Grammar Beam",
            "Position Only",
            "Hybrid CTC + Position"
        ],

        "WER (%)": [
            13.43,
            12.12,
            11.58,
            11.35
        ]
    })

    st.bar_chart(
        decoder_comparison.set_index(
            "Decoder"
        )["WER (%)"]
    )

    st.dataframe(
        decoder_comparison,
        hide_index=True,
        use_container_width=True
    )

# ==========================================
# ABOUT PROJECT
# ==========================================

with about_tab:

    st.subheader("About LipSpeak AI")

    st.markdown(
        """
        LipSpeak AI is an end-to-end visual speech
        recognition system that predicts spoken
        sentences using visual mouth movements.

        ### Deep Learning Pipeline

        1. Video validation
        2. MediaPipe facial landmark detection
        3. Mouth ROI extraction
        4. 3D CNN feature extraction
        5. Bidirectional LSTM
        6. Position-aware temporal attention
        7. Multi-task learning
        8. Hybrid CTC decoding

        ### Databricks MLOps

        - MLflow experiment tracking
        - Unity Catalog model registration
        - Champion model alias
        - Bronze, Silver and Gold architecture
        - Data quality monitoring
        - Databricks workflow automation
        - Databricks Apps

        ### Application Features

        - Single video speech recognition
        - Multiple video uploads
        - Sequential batch inference
        - Individual video error handling
        - Processing progress tracking
        - Pipeline latency analytics
        - Facial landmark detection monitoring
        - CSV and JSON result exports

        ### Limitations

        This model supports the restricted
        51-word GRID Corpus vocabulary and
        six-word sentence grammar.

        It is not an unrestricted conversational
        lip-reading system and should not be used
        for safety-critical transcription.

        Batch processing success does not imply
        transcription accuracy. Accuracy requires
        comparison against reference transcripts.
        """
    )

    with st.expander("Model Configuration"):

        st.json(model_info)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "LipSpeak AI | PyTorch | OpenCV | "
    "MediaPipe | Streamlit | Databricks"
)
