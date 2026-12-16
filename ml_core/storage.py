import clickhouse_connect

from ml_core import settings


def get_client():
    return clickhouse_connect.get_client(
        host=settings.CLICKHOUSE_HOST,
        port=settings.CLICKHOUSE_PORT,
        username=settings.CLICKHOUSE_USER,
        password=settings.CLICKHOUSE_PASSWORD,
        database=settings.CLICKHOUSE_DB,
    )


def fetch_labeled_tickets(ch, limit):
    return ch.query_df(f"""
        SELECT t.ticket_id AS ticket_id, t.subject AS subject, t.body AS body,
               t.language AS language, f.last_queue AS queue, t.created_at AS created_at
        FROM tickets AS t FINAL
        INNER JOIN (SELECT ticket_id, argMax(true_queue, labeled_at) AS last_queue, max(labeled_at) AS last_labeled_at
                    FROM feedback GROUP BY ticket_id) AS f ON t.ticket_id = f.ticket_id
        ORDER BY f.last_labeled_at DESC, t.ticket_id
        LIMIT {int(limit)}
    """)


def count_labels_since(ch, since):
    if since is None:
        return ch.command("SELECT uniqExact(ticket_id) FROM feedback")
    return ch.command(f"SELECT uniqExact(ticket_id) FROM feedback WHERE labeled_at > toDateTime64({since.timestamp()}, 6, 'UTC')")


def fetch_recent_predictions(ch, model_version, limit):
    return ch.query_df(f"""
        SELECT p.queue AS queue, p.routed_to AS routed_to, p.language AS language,
               t.subject AS subject, t.body AS body
        FROM (SELECT * FROM predictions WHERE model_version = '{model_version}'
              ORDER BY created_at DESC LIMIT {int(limit)}) AS p
        LEFT JOIN (SELECT ticket_id, subject, body FROM tickets FINAL) AS t ON p.ticket_id = t.ticket_id
    """)


def fetch_recent_labeled(ch, model_version, limit):
    return ch.query_df(f"""
        SELECT queue, true_queue FROM labeled_predictions
        WHERE model_version = '{model_version}'
        ORDER BY labeled_at DESC LIMIT {int(limit)}
    """)


def log_retrain_check(ch, champion_version, retrain, reasons, stats):
    ch.insert(
        "retrain_checks",
        [[champion_version, int(retrain), reasons, stats["new_labels"], stats["window_size"],
          stats["online_macro_f1"], stats["online_accuracy"], stats["manual_share"], stats["psi"],
          stats["oov_share"], stats["new_language_share"], stats["model_age_hours"]]],
        column_names=["champion_version", "retrain", "reasons", "new_labels", "window_size",
                      "online_macro_f1", "online_accuracy", "manual_share", "psi", "oov_share",
                      "new_language_share", "model_age_hours"],
    )


def log_registry_decision(ch, result):
    cand = result["candidate_metrics"]
    champ = result["champion_metrics"]
    reason = f"{result['model']}: {result['reason']}"
    ch.insert(
        "model_registry_log",
        [[settings.MODEL_NAME, result["version"], result["run_id"], result["decision"], reason,
          result["train_rows"], cand["macro_f1"], cand["accuracy"], cand["auto_accuracy"], cand["coverage"],
          result["champion_version"] or "", champ["macro_f1"] if champ else None]],
        column_names=["model_name", "version", "run_id", "decision", "reason", "train_rows",
                      "candidate_macro_f1", "candidate_accuracy", "candidate_auto_accuracy",
                      "candidate_coverage", "champion_version", "champion_macro_f1"],
    )
