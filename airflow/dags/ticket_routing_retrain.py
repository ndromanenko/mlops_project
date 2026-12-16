from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="ticket_routing_retrain",
    schedule="*/2 * * * *",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    tags=["ticket-routing"],
):
    BashOperator(
        task_id="check_train_and_publish",
        bash_command="/opt/venv/bin/python -m scripts.run_retrain_cycle",
        cwd="/app",
        execution_timeout=timedelta(minutes=15),
        do_xcom_push=False,
        skip_on_exit_code=None,
    )
