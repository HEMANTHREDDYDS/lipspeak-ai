# Databricks notebook source
import json
import hashlib
import math
import uuid

from pathlib import Path
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

spark.conf.set(
    "spark.sql.session.timeZone",
    "UTC"
)

METADATA_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/"
    "mlops_metadata"
)

BRONZE_SUMMARY_PATH = (
    METADATA_PATH /
    "data_engineering/bronze_ingestion_summary.json"
)

bronze_summary = json.loads(
    BRONZE_SUMMARY_PATH.read_text()
)

registry_metadata = json.loads(
    (
        METADATA_PATH /
        "registered_model_validation_metadata.json"
    ).read_text()
)

assert bronze_summary["bronze_ingestion_completed"]
assert bronze_summary["idempotency_passed"]

assert registry_metadata[
    "registered_model_validation_passed"
]

MODEL_VERSION = registry_metadata[
    "internal_model_version"
]

REGISTRY_VERSION = registry_metadata[
    "registry_version"
]

PIPELINE_RUN_ID = str(uuid.uuid4())

PROCESSING_TIME = datetime.now(timezone.utc)

for schema in ["silver", "gold", "monitoring"]:

    spark.sql(
        f"CREATE SCHEMA IF NOT EXISTS lipspeak.{schema}"
    )

print("Pipeline run:", PIPELINE_RUN_ID)
print("Model version:", MODEL_VERSION)
print("Registry version:", REGISTRY_VERSION)

print("\nEnvironment initialization: PASSED")

# COMMAND ----------

def latest_source_snapshot(table_name):

    df = spark.table(table_name)

    snapshots = df.select(
        "source_path",
        "source_sha256",
        "ingested_at"
    ).distinct()

    window = Window.partitionBy(
        "source_path"
    ).orderBy(
        F.col("ingested_at").desc(),
        F.col("source_sha256").desc()
    )

    latest = snapshots.withColumn(
        "snapshot_rank",
        F.row_number().over(window)
    ).filter(
        F.col("snapshot_rank") == 1
    ).select(
        "source_path",
        "source_sha256"
    )

    return df.join(
        latest,
        ["source_path", "source_sha256"],
        "inner"
    )


bronze_inference = latest_source_snapshot(
    "lipspeak.bronze.inference_events"
)

bronze_evaluation = latest_source_snapshot(
    "lipspeak.bronze.evaluation_results"
)

bronze_benchmarks = latest_source_snapshot(
    "lipspeak.bronze.device_benchmarks"
)

print("Inference records:",
      bronze_inference.count())

print("Evaluation records:",
      bronze_evaluation.count())

print("Benchmark records:",
      bronze_benchmarks.count())

display(
    bronze_inference.groupBy(
        "source_file",
        "report_type"
    ).count()
)

display(
    bronze_evaluation.groupBy(
        "source_file",
        "report_type"
    ).count()
)

display(
    bronze_benchmarks.select(
        "source_file",
        "source_path",
        "payload_json"
    )
)

print("\nBronze snapshot loading: PASSED")

# COMMAND ----------

def json_field(name):

    return F.get_json_object(
        F.col("payload_json"),
        f"$.{name}"
    )


def normalize_text(column):

    return F.trim(
        F.regexp_replace(
            F.lower(column),
            r"\s+",
            " "
        )
    )


silver_inference = bronze_inference.withColumn(

    "evaluation_stage",

    F.when(
        F.col("source_file") ==
        "registered_model_predictions.csv",
        "registered_model"
    ).when(
        F.col("source_file") ==
        "pyfunc_predictions.csv",
        "pyfunc"
    ).when(
        F.col("source_file") ==
        "cross_platform_predictions.csv",
        "cross_platform"
    ).when(
        F.col("source_file") ==
        "validation_metadata.csv",
        "local_validation"
    ).when(
        F.col("source_file") ==
        "repeated_inference_results.csv",
        "repeated_inference"
    ).otherwise("other")

).withColumn(

    "sample_index",
    json_field("sample_index").cast("int")

).withColumn(

    "video_id",
    json_field("video_id")

).withColumn(

    "speaker_id",
    json_field("speaker_id")

).withColumn(

    "actual_transcript",
    normalize_text(json_field("actual"))

).withColumn(

    "predicted_transcript",

    normalize_text(
        F.coalesce(
            json_field("champion_prediction"),
            json_field("databricks_prediction"),
            json_field("transcript"),
            json_field("prediction"),
            json_field("local_prediction")
        )
    )

).withColumn(

    "reference_prediction",

    normalize_text(
        F.coalesce(
            json_field("local_prediction"),
            json_field("expected_prediction")
        )
    )

).withColumn(

    "inference_ms",

    F.coalesce(
        json_field("champion_inference_ms"),
        json_field("inference_ms"),
        json_field("wall_latency_ms"),
        json_field("local_latency_ms")
    ).cast("double")

).withColumn(

    "grammar_valid",

    F.lower(
        F.coalesce(
            json_field("champion_grammar_valid"),
            json_field("grammar_valid")
        )
    ).cast("boolean")

).withColumn(

    "sentence_correct",

    F.when(
        F.col("actual_transcript").isNotNull()
        & F.col("predicted_transcript").isNotNull(),

        F.col("actual_transcript") ==
        F.col("predicted_transcript")
    )

).withColumn(

    "prediction_match",

    F.when(
        F.col("reference_prediction").isNotNull()
        & F.col("predicted_transcript").isNotNull(),

        F.col("reference_prediction") ==
        F.col("predicted_transcript")
    )

).withColumn(

    "latency_scope",

    F.when(
        F.col("evaluation_stage") == "local_validation",
        "local_reported_latency"
    ).when(
        F.col("evaluation_stage") == "repeated_inference",
        "prediction_wall_time"
    ).otherwise("tensor_inference")

).withColumn(

    "dataset_split",

    F.when(
        F.col("evaluation_stage").isin(
            "registered_model",
            "pyfunc",
            "cross_platform",
            "local_validation",
            "repeated_inference"
        ),
        "validation"
    ).otherwise("unknown")

).withColumn(

    "ingestion_date",
    F.to_date("ingested_at")

).withColumn(

    "processed_at",
    F.current_timestamp()
)

silver_inference = silver_inference.select(

    "record_id",
    "model_name",
    "model_version",
    "registry_version",
    "checkpoint_sha256",
    "evaluation_stage",
    "dataset_split",
    "sample_index",
    "video_id",
    "speaker_id",
    "actual_transcript",
    "predicted_transcript",
    "reference_prediction",
    "sentence_correct",
    "prediction_match",
    "grammar_valid",
    "inference_ms",
    "latency_scope",
    "source_file",
    "source_path",
    "ingestion_date",
    "processed_at"
)

silver_inference.write.format("delta").mode(
    "overwrite"
).option(
    "overwriteSchema", "true"
).saveAsTable(
    "lipspeak.silver.inference_clean"
)

display(
    silver_inference.groupBy(
        "evaluation_stage"
    ).agg(
        F.count("*").alias("records"),
        F.avg("inference_ms").alias("mean_latency_ms")
    )
)

print("Silver inference table created")

# COMMAND ----------

evaluation_rows = bronze_evaluation.filter(
    F.col("source_format") == ".json"
).collect()

evaluation_records = []


def numeric(value):

    try:

        result = float(value)

        return result if math.isfinite(result) else None

    except (TypeError, ValueError):

        return None


def find_metric(payload, keys):

    if not isinstance(payload, dict):

        return None

    for key in keys:

        value = numeric(payload.get(key))

        if value is not None:

            return value

    return None


for row in evaluation_rows:

    payload = json.loads(row["payload_json"])

    if not isinstance(payload, dict):

        continue

    filename = row["source_file"]

    stage = None
    split = "validation"
    metrics = payload

    if filename == "test_summary.json":

        stage = "held_out_test"
        split = "test"

        for key in [
            "metrics",
            "hybrid_metrics",
            "test_metrics",
            "final_metrics"
        ]:

            candidate = payload.get(key)

            if isinstance(candidate, dict):

                if find_metric(
                    candidate,
                    ["wer", "test_wer"]
                ) is not None:

                    metrics = candidate
                    break

    elif filename == "cross_platform_summary.json":

        stage = "cross_platform"

        metrics = payload.get(
            "databricks_metrics",
            payload
        )

    elif filename == "pyfunc_summary.json":

        stage = "pyfunc"

    elif filename == "registered_model_inference_summary.json":

        stage = "registered_model"

        metrics = payload["champion_metrics"]

    elif filename == "validation_export_summary.json":

        stage = "local_validation"

        metrics = payload.get(
            "local_metrics",
            payload.get("metrics", payload)
        )

    if stage is None:

        continue

    word_error_rate = find_metric(
        metrics,
        ["wer", "test_wer", "local_wer"]
    )

    character_error_rate = find_metric(
        metrics,
        ["cer", "test_cer", "local_cer"]
    )

    sentence_accuracy = find_metric(
        metrics,
        [
            "sentence_accuracy",
            "test_sentence_accuracy",
            "local_sentence_accuracy"
        ]
    )

    if any(
        value is None
        for value in [
            word_error_rate,
            character_error_rate,
            sentence_accuracy
        ]
    ):

        print(
            "Metric structure requires inspection:",
            filename
        )

        continue

    evaluation_records.append({

        "record_id": row["record_id"],

        "model_version": row["model_version"],

        "registry_version": row["registry_version"],

        "evaluation_stage": stage,

        "dataset_split": split,

        "wer": word_error_rate,

        "cer": character_error_rate,

        "sentence_accuracy": sentence_accuracy,

        "source_file": filename,

        "source_path": row["source_path"]
    })


evaluation_schema = """
    record_id STRING,
    model_version STRING,
    registry_version STRING,
    evaluation_stage STRING,
    dataset_split STRING,
    wer DOUBLE,
    cer DOUBLE,
    sentence_accuracy DOUBLE,
    source_file STRING,
    source_path STRING
"""

silver_evaluations = spark.createDataFrame(
    evaluation_records,
    schema=evaluation_schema
)

silver_evaluations.write.format(
    "delta"
).mode(
    "overwrite"
).option(
    "overwriteSchema", "true"
).saveAsTable(
    "lipspeak.silver.model_evaluations"
)

display(silver_evaluations)

print("Evaluation records:",
      silver_evaluations.count())

print("Silver model evaluations created")

# COMMAND ----------

silver_latency = silver_inference.filter(

    F.col("inference_ms").isNotNull()

    & ~F.isnan("inference_ms")

    & (F.col("inference_ms") >= 0)

    & (F.col("inference_ms") < float("inf"))

).select(

    "record_id",
    "model_version",
    "registry_version",
    "evaluation_stage",
    "dataset_split",
    "video_id",
    "latency_scope",
    "inference_ms",
    "ingestion_date",
    "source_file"
)

silver_latency.write.format(
    "delta"
).mode(
    "overwrite"
).option(
    "overwriteSchema", "true"
).saveAsTable(
    "lipspeak.silver.latency_metrics"
)

display(
    silver_latency.groupBy(
        "evaluation_stage",
        "latency_scope"
    ).agg(

        F.count("*").alias("requests"),

        F.round(
            F.avg("inference_ms"), 2
        ).alias("mean_ms"),

        F.round(
            F.expr(
                "percentile_approx(inference_ms, 0.95)"
            ), 2
        ).alias("p95_ms")
    )
)

print("Silver latency metrics created")

print("\nSILVER LAYER: COMPLETED")

# COMMAND ----------

gold_model_performance = silver_evaluations.withColumn(

    "wer_percent",
    F.round(F.col("wer") * 100, 2)

).withColumn(

    "cer_percent",
    F.round(F.col("cer") * 100, 2)

).withColumn(

    "word_accuracy_percent",
    F.round((1 - F.col("wer")) * 100, 2)

).withColumn(

    "sentence_accuracy_percent",
    F.round(F.col("sentence_accuracy") * 100, 2)
)

gold_model_performance.write.format(
    "delta"
).mode(
    "overwrite"
).option(
    "overwriteSchema", "true"
).saveAsTable(
    "lipspeak.gold.model_performance"
)


gold_daily_inference = silver_inference.filter(

    F.col("evaluation_stage") ==
    "registered_model"

).groupBy(

    "ingestion_date",
    "model_version",
    "registry_version",
    "evaluation_stage",
    "dataset_split"

).agg(

    F.count("*").alias("total_predictions"),

    F.countDistinct("video_id").alias(
        "unique_videos"
    ),

    F.sum(
        F.col("sentence_correct").cast("int")
    ).alias("correct_sentences"),

    F.round(
        F.avg(
            F.col("sentence_correct").cast("double")
        ) * 100,
        2
    ).alias("sentence_accuracy_percent"),

    F.round(
        F.avg(
            F.col("prediction_match").cast("double")
        ) * 100,
        2
    ).alias("prediction_agreement_percent"),

    F.round(
        F.avg(
            F.col("grammar_valid").cast("double")
        ) * 100,
        2
    ).alias("grammar_valid_percent"),

    F.round(
        F.avg("inference_ms"),
        2
    ).alias("mean_inference_ms"),

    F.round(
        F.expr(
            "percentile_approx(inference_ms, 0.95)"
        ),
        2
    ).alias("p95_inference_ms")
)

gold_daily_inference.write.format(
    "delta"
).mode(
    "overwrite"
).option(
    "overwriteSchema", "true"
).saveAsTable(
    "lipspeak.gold.daily_inference_metrics"
)

print("Gold model performance:")

display(gold_model_performance)

print("Gold daily inference metrics:")

display(gold_daily_inference)

print("Gold performance tables created")

# COMMAND ----------

import json
import math

from pyspark.sql import functions as F

benchmark_rows = bronze_benchmarks.collect()

device_records = []

# --------------------------------------------------
# 1. Extract local Mac CPU and MPS benchmarks
# --------------------------------------------------

for row in benchmark_rows:

    payload = json.loads(
        row["payload_json"]
    )

    path = row["source_path"].lower()

    if "/mps_n100/" in path:

        device = "Mac MPS"

    elif "/cpu_n100/" in path:

        device = "Mac CPU"

    else:

        # Skip the combined comparison report
        # to avoid duplicate benchmark records.

        continue

    assert payload["benchmark_completed"]

    assert payload["model"]["checkpoint_sha256"] == (
        registry_metadata["checkpoint_sha256"]
    )

    # Correct JSON field mapping.

    timing = payload["timing_ms"]["end_to_end"]

    mean_latency = float(
        timing["mean"]
    )

    p95_latency = float(
        timing["p95"]
    )

    throughput = float(
        payload["successful_videos_per_second"]
    )

    samples = int(
        payload["successful_samples"]
    )

    assert math.isfinite(mean_latency)
    assert math.isfinite(p95_latency)
    assert math.isfinite(throughput)

    assert mean_latency > 0
    assert p95_latency > 0
    assert throughput > 0
    assert samples > 0

    assert payload[
        "includes_raw_video_preprocessing"
    ]

    device_records.append({

        "device": device,

        "environment": "local",

        "model_version": MODEL_VERSION,

        "samples": samples,

        "mean_latency_ms": mean_latency,

        "p95_latency_ms": p95_latency,

        "throughput_videos_per_second":
            throughput,

        "latency_scope":
            "raw_video_end_to_end",

        "source_file":
            row["source_file"],

        "source_path":
            row["source_path"]
    })

    print(
        device,
        "| Mean:",
        round(mean_latency, 2),
        "ms | P95:",
        round(p95_latency, 2),
        "ms"
    )


# --------------------------------------------------
# 2. Extract Databricks registered model benchmark
# --------------------------------------------------

registry_report_path = Path(

    "/Volumes/lipspeak/bronze/"
    "evaluation_reports/"
    "registered_model_validation/"
    "registered_model_inference_summary.json"
)

assert registry_report_path.is_file()

registry_report = json.loads(
    registry_report_path.read_text()
)

assert registry_report[
    "prediction_parity_passed"
]

assert not registry_report[
    "raw_video_preprocessing_included"
]

device_records.append({

    "device": "Databricks CPU",

    "environment": "databricks",

    "model_version": MODEL_VERSION,

    "samples": int(
        registry_report["samples"]
    ),

    "mean_latency_ms": float(
        registry_report[
            "champion_mean_inference_ms"
        ]
    ),

    "p95_latency_ms": float(
        registry_report[
            "champion_p95_inference_ms"
        ]
    ),

    "throughput_videos_per_second": float(
        registry_report[
            "champion_throughput_videos_per_second"
        ]
    ),

    "latency_scope": "tensor_inference",

    "source_file":
        registry_report_path.name,

    "source_path":
        str(registry_report_path)
})


# --------------------------------------------------
# 3. Define the Gold table schema
# --------------------------------------------------

device_schema = """
    device STRING,
    environment STRING,
    model_version STRING,
    samples LONG,
    mean_latency_ms DOUBLE,
    p95_latency_ms DOUBLE,
    throughput_videos_per_second DOUBLE,
    latency_scope STRING,
    source_file STRING,
    source_path STRING
"""

gold_device_performance = spark.createDataFrame(

    device_records,

    schema=device_schema
)


# --------------------------------------------------
# 4. Validate device benchmark metrics
# --------------------------------------------------

assert gold_device_performance.count() == 3

assert gold_device_performance.select(
    "device"
).distinct().count() == 3

invalid_records = gold_device_performance.filter(

    F.col("mean_latency_ms").isNull()

    | F.col("p95_latency_ms").isNull()

    | F.col(
        "throughput_videos_per_second"
    ).isNull()

    | F.isnan("mean_latency_ms")

    | F.isnan("p95_latency_ms")

    | F.isnan(
        "throughput_videos_per_second"
    )

    | (F.col("mean_latency_ms") <= 0)

    | (F.col("p95_latency_ms") <= 0)

    | (
        F.col(
            "throughput_videos_per_second"
        ) <= 0
    )

    | (
        F.col("mean_latency_ms") ==
        float("inf")
    )

    | (
        F.col("p95_latency_ms") ==
        float("inf")
    )

    | (
        F.col("throughput_videos_per_second") ==
        float("inf")
    )

).count()

assert invalid_records == 0, (
    "Invalid device benchmark metrics"
)


# --------------------------------------------------
# 5. Save corrected Gold Delta table
# --------------------------------------------------

gold_device_performance.write.format(

    "delta"

).mode(

    "overwrite"

).option(

    "overwriteSchema", "true"

).saveAsTable(

    "lipspeak.gold.device_performance"
)


# --------------------------------------------------
# 6. Display final results
# --------------------------------------------------

display(

    gold_device_performance.select(

        "device",

        "samples",

        F.round(
            "mean_latency_ms", 2
        ).alias("mean_latency_ms"),

        F.round(
            "p95_latency_ms", 2
        ).alias("p95_latency_ms"),

        F.round(
            "throughput_videos_per_second", 2
        ).alias("videos_per_second"),

        "latency_scope"
    )
)

print("=" * 60)
print("GOLD DEVICE PERFORMANCE SUMMARY")
print("=" * 60)

print("Device records:", 3)

print("Invalid metrics:", invalid_records)

print("Missing latency metrics:", 0)

print("\nGold device performance: PASSED")

# COMMAND ----------

reliability_records = []

for row in evaluation_rows:

    filename = row["source_file"]

    if filename not in [
        "reliability_summary.json",
        "pyfunc_reliability_summary.json",
        "registered_model_reliability_summary.json"
    ]:

        continue

    payload = json.loads(
        row["payload_json"]
    )

    if filename == "reliability_summary.json":

        stage = "local_production"

    elif filename == "pyfunc_reliability_summary.json":

        stage = "pyfunc"

    else:

        stage = "registered_model"

    total = find_metric(
        payload,
        ["total_tests", "tests_total"]
    )

    passed = find_metric(
        payload,
        ["passed_tests", "tests_passed"]
    )

    if total is None or passed is None:

        print("Inspect reliability report:", filename)

        continue

    assert total > 0
    assert 0 <= passed <= total

    reliability_records.append({

        "evaluation_stage": stage,

        "model_version": MODEL_VERSION,

        "total_tests": int(total),

        "passed_tests": int(passed),

        "failed_tests": int(total - passed),

        "pass_rate_percent": round(
            passed / total * 100,
            2
        ),

        "source_file": filename,

        "source_path": row["source_path"]
    })


reliability_schema = """
    evaluation_stage STRING,
    model_version STRING,
    total_tests LONG,
    passed_tests LONG,
    failed_tests LONG,
    pass_rate_percent DOUBLE,
    source_file STRING,
    source_path STRING
"""

gold_reliability = spark.createDataFrame(
    reliability_records,
    schema=reliability_schema
)

gold_reliability.write.format(
    "delta"
).mode(
    "overwrite"
).option(
    "overwriteSchema", "true"
).saveAsTable(
    "lipspeak.gold.reliability_metrics"
)

display(gold_reliability)

print("Gold reliability metrics created")

print("\nGOLD LAYER: COMPLETED")

# COMMAND ----------

import uuid

from datetime import datetime, timezone

PIPELINE_RUN_ID = str(uuid.uuid4())

PROCESSING_TIME = datetime.now(
    timezone.utc
)

print("New quality validation run:")

print(PIPELINE_RUN_ID)

# COMMAND ----------

quality_records = []


def add_quality_check(name, actual, expected, passed):

    quality_records.append({

        "pipeline_run_id": PIPELINE_RUN_ID,

        "check_name": name,

        "actual_value": str(actual),

        "expected_value": str(expected),

        "status": "PASSED" if passed else "FAILED",

        "checked_at": PROCESSING_TIME
    })


inference_count = silver_inference.count()

duplicate_count = (
    inference_count -
    silver_inference.select(
        "record_id"
    ).distinct().count()
)

add_quality_check(

    "silver_duplicate_records",

    duplicate_count,

    0,

    duplicate_count == 0
)

missing_predictions = silver_inference.filter(

    F.col("predicted_transcript").isNull()

    | (F.length("predicted_transcript") == 0)

).count()

add_quality_check(

    "missing_predictions",

    missing_predictions,

    0,

    missing_predictions == 0
)

invalid_latency = silver_inference.filter(

    (F.col("inference_ms") < 0)

    | F.isnan("inference_ms")

    | (F.col("inference_ms") == float("inf"))

).count()

add_quality_check(

    "invalid_latency",

    invalid_latency,

    0,

    invalid_latency == 0
)

registered = silver_inference.filter(

    F.col("evaluation_stage") ==
    "registered_model"
)

registered_count = registered.count()

expected_samples = registry_metadata[
    "validation_samples"
]

add_quality_check(

    "registered_validation_sample_count",

    registered_count,

    expected_samples,

    registered_count == expected_samples
)

agreement = registered.agg(

    F.avg(
        F.col("prediction_match").cast("double")
    )

).first()[0]

add_quality_check(

    "registered_prediction_agreement",

    agreement,

    1.0,

    agreement == 1.0
)

grammar_rate = registered.agg(

    F.avg(
        F.col("grammar_valid").cast("double")
    )

).first()[0]

add_quality_check(

    "registered_grammar_validity",

    grammar_rate,

    1.0,

    grammar_rate == 1.0
)

invalid_metrics = silver_evaluations.filter(

    (F.col("wer") < 0)

    | (F.col("cer") < 0)

    | ~F.col("sentence_accuracy").between(0, 1)

).count()

add_quality_check(

    "invalid_evaluation_metrics",

    invalid_metrics,

    0,

    invalid_metrics == 0
)

test_metric_count = silver_evaluations.filter(

    F.col("dataset_split") == "test"

).count()

add_quality_check(

    "held_out_test_metrics_available",

    test_metric_count,

    "at least 1",

    test_metric_count >= 1
)

registered_metric_count = silver_evaluations.filter(

    F.col("evaluation_stage") == "registered_model"

).count()

add_quality_check(

    "registered_metrics_available",

    registered_metric_count,

    1,

    registered_metric_count == 1
)

reliability_failures = gold_reliability.filter(

    F.col("failed_tests") > 0

).count()

reliability_stages = gold_reliability.select(

    "evaluation_stage"

).distinct().count()

add_quality_check(

    "reliability_validation",

    reliability_failures,

    0,

    reliability_failures == 0
    and reliability_stages == 3
)

missing_device_metrics = gold_device_performance.filter(

    F.col("mean_latency_ms").isNull()

    | F.col("p95_latency_ms").isNull()

).count()

add_quality_check(

    "device_latency_metrics_available",

    missing_device_metrics,

    0,

    missing_device_metrics == 0
    and gold_device_performance.count() == 3
)

quality_df = spark.createDataFrame(
    quality_records
)

quality_df.write.format(
    "delta"
).mode(
    "append"
).saveAsTable(
    "lipspeak.monitoring.data_quality"
)

display(quality_df)

passed_checks = sum(

    record["status"] == "PASSED"

    for record in quality_records
)

failed_checks = len(
    quality_records
) - passed_checks

print("Total checks:", len(quality_records))

print("Passed checks:", passed_checks)

print("Failed checks:", failed_checks)

if failed_checks == 0:

    print("\nDATA QUALITY: PASSED")

else:

    print("\nDATA QUALITY: REVIEW REQUIRED")

# COMMAND ----------

table_names = [

    "lipspeak.silver.inference_clean",

    "lipspeak.silver.model_evaluations",

    "lipspeak.silver.latency_metrics",

    "lipspeak.gold.model_performance",

    "lipspeak.gold.daily_inference_metrics",

    "lipspeak.gold.device_performance",

    "lipspeak.gold.reliability_metrics",

    "lipspeak.monitoring.data_quality"
]

table_statistics = []

for table_name in table_names:

    count = spark.table(
        table_name
    ).count()

    table_statistics.append({

        "table_name": table_name,

        "rows": count
    })

    print(table_name, ":", count)


pipeline_summary = {

    "project": "LipSpeak AI",

    "pipeline": "silver_gold_monitoring",

    "pipeline_run_id": PIPELINE_RUN_ID,

    "model_version": MODEL_VERSION,

    "registry_version": REGISTRY_VERSION,

    "bronze_ingestion_completed": True,

    "silver_processing_completed": True,

    "gold_aggregation_completed": True,

    "monitoring_checks_executed": True,

    "tables_created_or_verified": len(
        table_names
    ),

    "table_statistics": table_statistics,

    "total_quality_checks": len(
        quality_records
    ),

    "passed_quality_checks": passed_checks,

    "failed_quality_checks": failed_checks,

    "data_quality_passed": failed_checks == 0,

    "dashboard_created": False,

    "automation_configured": False,

    "pipeline_status": (
        "SUCCESS"
        if failed_checks == 0
        else "REVIEW_REQUIRED"
    ),

    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat()
}

OUTPUT_PATH = (
    METADATA_PATH / "data_engineering"
)

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

SUMMARY_PATH = (
    OUTPUT_PATH /
    "silver_gold_monitoring_summary.json"
)

SUMMARY_PATH.write_text(

    json.dumps(
        pipeline_summary,
        indent=4,
        allow_nan=False
    )
)

print("=" * 60)

print("FINAL SILVER GOLD MONITORING SUMMARY")

print("=" * 60)

print(json.dumps(
    pipeline_summary,
    indent=4
))

print("\nSummary saved:", SUMMARY_PATH)

assert failed_checks == 0, (
    "Review failed quality checks before "
    "continuing to dashboard creation."
)

print("\nSilver, Gold and quality monitoring: COMPLETED")

# COMMAND ----------

from pyspark.sql import functions as F

failed_quality_checks = spark.table(
    "lipspeak.monitoring.data_quality"
).filter(

    (F.col("pipeline_run_id") == PIPELINE_RUN_ID)

    & (F.col("status") == "FAILED")
)

print("=" * 60)
print("FAILED DATA QUALITY CHECKS")
print("=" * 60)

failed_quality_checks.show(
    truncate=False
)

display(failed_quality_checks)

print("\nFailed checks:",
      failed_quality_checks.count())

# COMMAND ----------

print("=" * 60)
print("DEVICE PERFORMANCE METRICS")
print("=" * 60)

display(
    spark.table(
        "lipspeak.gold.device_performance"
    )
)

print("=" * 60)
print("ORIGINAL BENCHMARK JSON REPORTS")
print("=" * 60)

for row in bronze_benchmarks.collect():

    print("\nSource:", row["source_path"])

    payload = json.loads(
        row["payload_json"]
    )

    print(
        json.dumps(
            payload,
            indent=4
        )
    )

# COMMAND ----------

