# Databricks notebook source
import json
import hashlib
import csv
import uuid

from pathlib import Path
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql import types as T

from delta.tables import DeltaTable

CATALOG = "lipspeak"

BRONZE_SCHEMA = "lipspeak.bronze"

PACKAGE_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/lipspeak_v3"
)

REPORT_PATH = Path(
    "/Volumes/lipspeak/bronze/evaluation_reports"
)

METADATA_PATH = Path(
    "/Volumes/lipspeak/ml/model_artifacts/mlops_metadata"
)

INFERENCE_PATH = Path(
    "/Volumes/lipspeak/bronze/inference_files"
)

for path in [
    PACKAGE_PATH,
    REPORT_PATH,
    METADATA_PATH,
    INFERENCE_PATH
]:

    assert path.exists(), f"Missing path: {path}"

spark.conf.set(
    "spark.sql.session.timeZone",
    "UTC"
)

spark.sql(
    "CREATE SCHEMA IF NOT EXISTS lipspeak.bronze"
)

spark.sql(
    "CREATE SCHEMA IF NOT EXISTS lipspeak.silver"
)

spark.sql(
    "CREATE SCHEMA IF NOT EXISTS lipspeak.gold"
)

spark.sql(
    "CREATE SCHEMA IF NOT EXISTS lipspeak.monitoring"
)

INGESTION_RUN_ID = str(uuid.uuid4())

INGESTION_TIME = datetime.now(
    timezone.utc
)

print("=" * 60)
print("LIPSPEAK AI - BRONZE INGESTION")
print("=" * 60)

print("Catalog:", CATALOG)
print("Schema:", BRONZE_SCHEMA)
print("Run ID:", INGESTION_RUN_ID)
print("Ingestion time:", INGESTION_TIME)

print("\nBronze environment: PASSED")

# COMMAND ----------

REGISTRY_METADATA_FILE = (
    METADATA_PATH /
    "registered_model_validation_metadata.json"
)

assert REGISTRY_METADATA_FILE.is_file()

registry_metadata = json.loads(
    REGISTRY_METADATA_FILE.read_text()
)

assert registry_metadata[
    "registered_model_validation_passed"
]

assert registry_metadata[
    "local_champion_agreement"
] == 1.0

MODEL_NAME = registry_metadata[
    "registered_model_name"
]

MODEL_VERSION = registry_metadata[
    "internal_model_version"
]

REGISTRY_VERSION = registry_metadata[
    "registry_version"
]

CHECKPOINT_HASH = registry_metadata[
    "checkpoint_sha256"
]

print("Registered model:", MODEL_NAME)

print("Model version:", MODEL_VERSION)

print("Registry version:", REGISTRY_VERSION)

print("Checkpoint SHA-256:", CHECKPOINT_HASH)

print("\nModel metadata verification: PASSED")

# COMMAND ----------

source_roots = {

    "deployment_reports":
        PACKAGE_PATH / "reports",

    "evaluation_reports":
        REPORT_PATH,

    "mlops_metadata":
        METADATA_PATH,

    "inference_files":
        INFERENCE_PATH
}

inventory_records = []

for source_group, root in source_roots.items():

    if not root.exists():

        print("Missing directory:", root)

        continue

    for file_path in sorted(root.rglob("*")):

        if not file_path.is_file():

            continue

        if file_path.suffix.lower() not in {
            ".json",
            ".csv"
        }:

            continue

        inventory_records.append({

            "source_group": source_group,

            "file_name": file_path.name,

            "file_format":
                file_path.suffix.lower(),

            "file_path": str(file_path),

            "size_bytes":
                file_path.stat().st_size
        })

assert inventory_records, (
    "No source reports discovered"
)

inventory_df = spark.createDataFrame(
    inventory_records
)

display(
    inventory_df.orderBy(
        "source_group",
        "file_name"
    )
)

print("Total source files:", len(inventory_records))

print("\nSource discovery: PASSED")

# COMMAND ----------

BRONZE_TABLES = [

    "lipspeak.bronze.inference_events",

    "lipspeak.bronze.evaluation_results",

    "lipspeak.bronze.device_benchmarks"
]

for table_name in BRONZE_TABLES:

    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {table_name} (

            record_id STRING,

            source_group STRING,

            source_file STRING,

            source_path STRING,

            source_format STRING,

            source_sha256 STRING,

            source_row_number BIGINT,

            report_type STRING,

            model_name STRING,

            model_version STRING,

            registry_version STRING,

            checkpoint_sha256 STRING,

            payload_json STRING,

            ingestion_run_id STRING,

            ingested_at TIMESTAMP

        )
        USING DELTA
    """)

    print("Table ready:", table_name)


spark.sql("""
    CREATE TABLE IF NOT EXISTS
    lipspeak.bronze.ingestion_audit (

        ingestion_run_id STRING,

        table_name STRING,

        source_records BIGINT,

        rows_before BIGINT,

        rows_after BIGINT,

        rows_inserted BIGINT,

        status STRING,

        ingested_at TIMESTAMP

    )
    USING DELTA
""")

display(
    spark.sql(
        "SHOW TABLES IN lipspeak.bronze"
    )
)

print("\nBronze Delta table creation: PASSED")

# COMMAND ----------

bronze_record_schema = T.StructType([

    T.StructField(
        "record_id", T.StringType(), False
    ),

    T.StructField(
        "source_group", T.StringType(), False
    ),

    T.StructField(
        "source_file", T.StringType(), False
    ),

    T.StructField(
        "source_path", T.StringType(), False
    ),

    T.StructField(
        "source_format", T.StringType(), False
    ),

    T.StructField(
        "source_sha256", T.StringType(), False
    ),

    T.StructField(
        "source_row_number", T.LongType(), False
    ),

    T.StructField(
        "report_type", T.StringType(), False
    ),

    T.StructField(
        "model_name", T.StringType(), False
    ),

    T.StructField(
        "model_version", T.StringType(), False
    ),

    T.StructField(
        "registry_version", T.StringType(), False
    ),

    T.StructField(
        "checkpoint_sha256", T.StringType(), False
    ),

    T.StructField(
        "payload_json", T.StringType(), False
    ),

    T.StructField(
        "ingestion_run_id", T.StringType(), False
    ),

    T.StructField(
        "ingested_at", T.TimestampType(), False
    )
])

print(bronze_record_schema.simpleString())

print("\nBronze schema definition: PASSED")

# COMMAND ----------

def classify_source(file_path):

    name = file_path.name.lower()

    path = str(file_path).lower()

    if "benchmark" in path:

        return (
            "device_benchmarks",
            file_path.stem
        )

    if file_path.suffix.lower() == ".csv":

        if (
            "prediction" in name
            or name == "validation_metadata.csv"
            or name == "repeated_inference_results.csv"
        ):

            return (
                "inference_events",
                file_path.stem
            )

    return (
        "evaluation_results",
        file_path.stem
    )


classified_sources = []

for item in inventory_records:

    target_table, report_type = classify_source(
        Path(item["file_path"])
    )

    classified_sources.append({

        **item,

        "target_table": target_table,

        "report_type": report_type
    })

classification_df = spark.createDataFrame(
    classified_sources
)

display(

    classification_df.select(

        "source_group",

        "file_name",

        "target_table",

        "report_type"

    ).orderBy(

        "target_table",

        "file_name"
    )
)

display(

    classification_df.groupBy(
        "target_table"
    ).count()
)

print("\nSource classification: PASSED")

# COMMAND ----------

def calculate_sha256(file_path):

    digest = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""

        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_source_records(file_path):

    suffix = file_path.suffix.lower()

    if suffix == ".json":

        payload = json.loads(
            file_path.read_text(
                encoding="utf-8"
            )
        )

        # Preserve the complete JSON report.

        return [payload]

    if suffix == ".csv":

        with open(

            file_path,

            "r",

            encoding="utf-8-sig",

            newline=""

        ) as file:

            return list(
                csv.DictReader(file)
            )

    raise ValueError(
        f"Unsupported source: {file_path}"
    )


def build_bronze_records(source):

    file_path = Path(
        source["file_path"]
    )

    source_hash = calculate_sha256(
        file_path
    )

    raw_records = read_source_records(
        file_path
    )

    output_records = []

    for row_number, payload in enumerate(
        raw_records,
        start=1
    ):

        identity = (

            f"{file_path}|"

            f"{source_hash}|"

            f"{row_number}"
        )

        record_id = hashlib.sha256(

            identity.encode("utf-8")

        ).hexdigest()

        output_records.append({

            "record_id": record_id,

            "source_group":
                source["source_group"],

            "source_file":
                file_path.name,

            "source_path":
                str(file_path),

            "source_format":
                file_path.suffix.lower(),

            "source_sha256":
                source_hash,

            "source_row_number":
                row_number,

            "report_type":
                source["report_type"],

            "model_name":
                MODEL_NAME,

            "model_version":
                MODEL_VERSION,

            "registry_version":
                REGISTRY_VERSION,

            "checkpoint_sha256":
                CHECKPOINT_HASH,

            "payload_json":
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    allow_nan=False
                ),

            "ingestion_run_id":
                INGESTION_RUN_ID,

            "ingested_at":
                INGESTION_TIME
        })

    return output_records


print("SHA-256 function: READY")

print("JSON and CSV reader: READY")

print("Bronze record builder: READY")

# COMMAND ----------

bronze_records = {

    "inference_events": [],

    "evaluation_results": [],

    "device_benchmarks": []
}

source_statistics = []

for source in classified_sources:

    records = build_bronze_records(
        source
    )

    target_table = source[
        "target_table"
    ]

    bronze_records[
        target_table
    ].extend(records)

    source_statistics.append({

        "source_file":
            source["file_name"],

        "source_path":
            source["file_path"],

        "target_table":
            target_table,

        "record_count":
            len(records)
    })

    print(

        source["file_name"],

        "->",

        target_table,

        ":",

        len(records),

        "records"
    )

source_statistics_df = spark.createDataFrame(
    source_statistics
)

display(source_statistics_df)

print("=" * 60)
print("BRONZE INGESTION PREVIEW")
print("=" * 60)

for table_name, records in bronze_records.items():

    print(
        table_name,
        ":",
        len(records)
    )

total_records = sum(

    len(records)

    for records in bronze_records.values()
)

assert total_records > 0

print("Total raw records:", total_records)

print("\nBronze record preparation: PASSED")

# COMMAND ----------

bronze_dataframes = {}

for table_name, records in bronze_records.items():

    df = spark.createDataFrame(

        records,

        schema=bronze_record_schema
    )

    row_count = df.count()

    duplicate_count = (

        df.groupBy("record_id")

        .count()

        .filter(F.col("count") > 1)

        .count()
    )

    null_count = df.filter(

        F.col("record_id").isNull()

        | F.col("payload_json").isNull()

        | F.col("source_path").isNull()

        | F.col("source_sha256").isNull()

    ).count()

    assert duplicate_count == 0, (

        f"Duplicate records in {table_name}"
    )

    assert null_count == 0, (

        f"Missing required values in {table_name}"
    )

    bronze_dataframes[table_name] = df

    print("=" * 50)

    print("Table:", table_name)

    print("Rows:", row_count)

    print("Duplicate records:", duplicate_count)

    print("Invalid required fields:", null_count)

print("\nBronze data quality validation: PASSED")

# COMMAND ----------

def merge_bronze_table(
    source_df,
    target_table
):

    rows_before = spark.table(
        target_table
    ).count()

    source_count = source_df.count()

    if source_count > 0:

        delta_table = DeltaTable.forName(

            spark,

            target_table
        )

        (

            delta_table.alias("target")

            .merge(

                source_df.alias("source"),

                "target.record_id = source.record_id"
            )

            .whenNotMatchedInsertAll()

            .execute()
        )

    rows_after = spark.table(
        target_table
    ).count()

    return {

        "ingestion_run_id":
            INGESTION_RUN_ID,

        "table_name":
            target_table,

        "source_records":
            source_count,

        "rows_before":
            rows_before,

        "rows_after":
            rows_after,

        "rows_inserted":
            rows_after - rows_before,

        "status":
            "SUCCESS",

        "ingested_at":
            INGESTION_TIME
    }


print("Incremental Delta MERGE function: READY")

# COMMAND ----------

ingestion_results = []

for table_name, source_df in bronze_dataframes.items():

    full_table_name = (

        f"lipspeak.bronze.{table_name}"
    )

    result = merge_bronze_table(

        source_df,

        full_table_name
    )

    ingestion_results.append(
        result
    )

    print("=" * 50)

    print("Table:", full_table_name)

    print("Source records:",
          result["source_records"])

    print("Rows before:",
          result["rows_before"])

    print("Rows inserted:",
          result["rows_inserted"])

    print("Rows after:",
          result["rows_after"])

    print("Status:", result["status"])

ingestion_results_df = spark.createDataFrame(
    ingestion_results
)

display(ingestion_results_df)

print("\nBronze ingestion: PASSED")

# COMMAND ----------

audit_table = DeltaTable.forName(

    spark,

    "lipspeak.bronze.ingestion_audit"
)

(

    audit_table.alias("target")

    .merge(

        ingestion_results_df.alias("source"),

        """
        target.ingestion_run_id =
        source.ingestion_run_id

        AND

        target.table_name =
        source.table_name
        """
    )

    .whenNotMatchedInsertAll()

    .execute()
)

display(

    spark.table(
        "lipspeak.bronze.ingestion_audit"
    )

    .orderBy(
        F.col("ingested_at").desc()
    )
)

print("\nIngestion audit logging: PASSED")

# COMMAND ----------

table_summary = []

for table_name in BRONZE_TABLES:

    df = spark.table(
        table_name
    )

    total_rows = df.count()

    unique_records = df.select(
        "record_id"
    ).distinct().count()

    duplicate_records = (
        total_rows - unique_records
    )

    assert duplicate_records == 0

    table_summary.append({

        "table_name": table_name,

        "total_rows": total_rows,

        "unique_records": unique_records,

        "duplicate_records":
            duplicate_records,

        "source_files":

            df.select(
                "source_path"
            ).distinct().count()
    })

    print("=" * 50)

    print("Table:", table_name)

    print("Rows:", total_rows)

    print("Duplicates:", duplicate_records)

    display(

        df.select(

            "source_file",

            "report_type",

            "model_version",

            "ingested_at",

            "payload_json"

        ).limit(5)
    )

table_summary_df = spark.createDataFrame(
    table_summary
)

display(table_summary_df)

print("\nBronze table verification: PASSED")

# COMMAND ----------

idempotency_results = []

for table_name, source_df in bronze_dataframes.items():

    full_table_name = (

        f"lipspeak.bronze.{table_name}"
    )

    result = merge_bronze_table(

        source_df,

        full_table_name
    )

    assert result["rows_inserted"] == 0, (

        f"Idempotency failed: {full_table_name}"
    )

    idempotency_results.append({

        "table_name":
            full_table_name,

        "rows_before":
            result["rows_before"],

        "rows_after":
            result["rows_after"],

        "new_rows_inserted":
            result["rows_inserted"],

        "idempotency_passed":
            True
    })

idempotency_df = spark.createDataFrame(
    idempotency_results
)

display(idempotency_df)

print("\nAll Bronze tables are idempotent")

print("Duplicate ingestion test: PASSED")

# COMMAND ----------

bronze_summary = {

    "project":
        "LipSpeak AI",

    "pipeline":
        "bronze_ingestion",

    "ingestion_run_id":
        INGESTION_RUN_ID,

    "registered_model_name":
        MODEL_NAME,

    "model_version":
        MODEL_VERSION,

    "registry_version":
        REGISTRY_VERSION,

    "checkpoint_sha256":
        CHECKPOINT_HASH,

    "source_files_discovered":
        len(inventory_records),

    "total_source_records":
        total_records,

    "tables_created_or_verified":
        len(BRONZE_TABLES) + 1,

    "table_statistics":
        table_summary,

    "rows_inserted_this_run":
        sum(
            result["rows_inserted"]
            for result in ingestion_results
        ),

    "idempotency_tests":
        idempotency_results,

    "duplicate_records_detected":
        sum(
            row["duplicate_records"]
            for row in table_summary
        ),

    "bronze_ingestion_completed":
        True,

    "idempotency_passed":
        True,

    "silver_processing_completed":
        False,

    "gold_aggregation_completed":
        False,

    "created_at_utc":

        datetime.now(
            timezone.utc
        ).isoformat()
}

OUTPUT_DIRECTORY = (

    METADATA_PATH /

    "data_engineering"
)

OUTPUT_DIRECTORY.mkdir(

    parents=True,

    exist_ok=True
)

SUMMARY_FILE = (

    OUTPUT_DIRECTORY /

    "bronze_ingestion_summary.json"
)

SUMMARY_FILE.write_text(

    json.dumps(

        bronze_summary,

        indent=4,

        allow_nan=False
    )
)

print("=" * 60)
print("FINAL BRONZE INGESTION SUMMARY")
print("=" * 60)

print(

    json.dumps(

        bronze_summary,

        indent=4
    )
)

print("\nSummary saved:", SUMMARY_FILE)

print("\nPhase 14.13.1: COMPLETED")

# COMMAND ----------

def is_valid_source_file(file_path):

    path = Path(file_path)

    if not path.is_file():
        return False

    if path.suffix.lower() not in {
        ".json", ".csv"
    }:
        return False

    # Exclude pipeline-generated metadata
    if "data_engineering" in path.parts:
        return False

    return True

# COMMAND ----------

