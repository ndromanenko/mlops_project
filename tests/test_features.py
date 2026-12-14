import pandas as pd

from ml_core.features import CLASSES, QUEUE_GROUPS, build_text, clean_text, texts_from_frame


def test_clean_text_masks_noise():
    text = clean_text("Hello <name>, mail me at a.b@corp.com or see https://x.io/123 order 98765")
    assert "email" in text and "url" in text
    assert "<name>" not in text and "98765" not in text
    assert text == text.lower()


def test_build_text_handles_missing_subject():
    assert build_text(None, "Body") == "body"
    assert build_text(float("nan"), "Body") == "body"
    assert build_text("Subj", "Body") == "subj body"


def test_texts_from_frame():
    df = pd.DataFrame({"subject": ["A", None], "body": ["x", "y"]})
    assert texts_from_frame(df) == ["a x", "y"]


def test_queue_groups_cover_six_departments():
    assert len(QUEUE_GROUPS) == 10
    assert CLASSES == ["Billing", "Customer Service", "HR", "Returns", "Sales", "Technical"]
