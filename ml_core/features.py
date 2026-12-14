import re

import pandas as pd

QUEUE_GROUPS = {
    "Technical Support": "Technical",
    "IT Support": "Technical",
    "Product Support": "Technical",
    "Service Outages and Maintenance": "Technical",
    "Customer Service": "Customer Service",
    "General Inquiry": "Customer Service",
    "Billing and Payments": "Billing",
    "Returns and Exchanges": "Returns",
    "Sales and Pre-Sales": "Sales",
    "Human Resources": "HR",
}
CLASSES = sorted(set(QUEUE_GROUPS.values()))


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\S+@\S+", " email ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_text(subject, body):
    parts = [p for p in (subject, body) if isinstance(p, str)]
    return clean_text(" ".join(parts))


def texts_from_frame(df: pd.DataFrame):
    return [build_text(s, b) for s, b in zip(df["subject"], df["body"])]
