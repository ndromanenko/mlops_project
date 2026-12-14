CREATE DATABASE IF NOT EXISTS support;

CREATE TABLE IF NOT EXISTS support.predictions_queue
(
    ticket_id     String,
    subject       Nullable(String),
    body          String,
    language      String,
    queue         String,
    confidence    Float32,
    routed_to     String,
    model_version String,
    source        String,
    latency_ms    Float32,
    created_at    DateTime64(6, 'UTC')
)
ENGINE = Kafka
SETTINGS kafka_broker_list = 'kafka:9092',
         kafka_topic_list = 'predictions',
         kafka_group_name = 'clickhouse-predictions',
         kafka_format = 'JSONEachRow',
         kafka_skip_broken_messages = 100,
         input_format_skip_unknown_fields = 1;

CREATE TABLE IF NOT EXISTS support.predictions
(
    ticket_id     String,
    queue         LowCardinality(String),
    confidence    Float32,
    routed_to     LowCardinality(String),
    is_auto       UInt8 MATERIALIZED routed_to != 'manual_review',
    model_version LowCardinality(String),
    language      LowCardinality(String),
    source        LowCardinality(String),
    latency_ms    Float32,
    created_at    DateTime64(6, 'UTC')
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(created_at)
ORDER BY (created_at, ticket_id);

CREATE MATERIALIZED VIEW IF NOT EXISTS support.predictions_mv TO support.predictions AS
SELECT ticket_id, queue, confidence, routed_to, model_version, language, source, latency_ms, created_at
FROM support.predictions_queue;

CREATE TABLE IF NOT EXISTS support.tickets
(
    ticket_id  String,
    subject    Nullable(String),
    body       String,
    language   LowCardinality(String),
    source     LowCardinality(String),
    created_at DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree
ORDER BY ticket_id;

CREATE MATERIALIZED VIEW IF NOT EXISTS support.tickets_mv TO support.tickets AS
SELECT ticket_id, subject, body, language, source, created_at
FROM support.predictions_queue;

CREATE TABLE IF NOT EXISTS support.feedback_queue
(
    ticket_id  String,
    true_queue String,
    labeled_at DateTime64(6, 'UTC')
)
ENGINE = Kafka
SETTINGS kafka_broker_list = 'kafka:9092',
         kafka_topic_list = 'feedback',
         kafka_group_name = 'clickhouse-feedback',
         kafka_format = 'JSONEachRow',
         kafka_skip_broken_messages = 100,
         input_format_skip_unknown_fields = 1;

CREATE TABLE IF NOT EXISTS support.feedback
(
    ticket_id  String,
    true_queue LowCardinality(String),
    labeled_at DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(labeled_at)
ORDER BY ticket_id;

CREATE MATERIALIZED VIEW IF NOT EXISTS support.feedback_mv TO support.feedback AS
SELECT ticket_id, true_queue, labeled_at
FROM support.feedback_queue;

CREATE VIEW IF NOT EXISTS support.labeled_predictions AS
SELECT
    p.ticket_id      AS ticket_id,
    p.queue          AS queue,
    f.last_queue     AS true_queue,
    p.queue = f.last_queue AS correct,
    p.confidence     AS confidence,
    p.routed_to      AS routed_to,
    p.is_auto        AS is_auto,
    p.model_version  AS model_version,
    p.language       AS language,
    p.created_at     AS created_at,
    f.last_labeled_at AS labeled_at
FROM support.predictions AS p
INNER JOIN (SELECT ticket_id, argMax(true_queue, labeled_at) AS last_queue, max(labeled_at) AS last_labeled_at
            FROM support.feedback GROUP BY ticket_id) AS f
    ON p.ticket_id = f.ticket_id;

CREATE TABLE IF NOT EXISTS support.retrain_checks
(
    ts               DateTime64(3, 'UTC') DEFAULT now64(3),
    champion_version String,
    retrain          UInt8,
    reasons          Array(String),
    new_labels       UInt32,
    window_size      UInt32,
    online_macro_f1  Nullable(Float32),
    online_accuracy  Nullable(Float32),
    manual_share     Nullable(Float32),
    psi              Nullable(Float32),
    oov_share        Nullable(Float32),
    new_language_share Nullable(Float32),
    model_age_hours  Float32
)
ENGINE = MergeTree
ORDER BY ts;

CREATE TABLE IF NOT EXISTS support.model_registry_log
(
    ts                  DateTime64(3, 'UTC') DEFAULT now64(3),
    model_name          String,
    version             String,
    run_id              String,
    decision            LowCardinality(String),
    reason              String,
    train_rows          UInt32,
    candidate_macro_f1  Float32,
    candidate_accuracy  Float32,
    candidate_auto_accuracy Float32,
    candidate_coverage  Float32,
    champion_version    String,
    champion_macro_f1   Nullable(Float32)
)
ENGINE = MergeTree
ORDER BY ts;
