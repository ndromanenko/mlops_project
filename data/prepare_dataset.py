from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml_core.features import QUEUE_GROUPS

DATA_DIR = Path(__file__).resolve().parent
RAW_URL = ("https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/resolve/main/"
           "aa_dataset-tickets-multi-lang-5-2-50-version.csv")

raw = pd.read_csv(RAW_URL).dropna(subset=["body"])
df = pd.DataFrame({
    "ticket_id": [f"t{i:06d}" for i in range(len(raw))],
    "subject": raw["subject"].values,
    "body": raw["body"].values,
    "language": raw["language"].values,
    "queue": raw["queue"].map(QUEUE_GROUPS).values,
})

rest, test = train_test_split(df, test_size=0.15, stratify=df["queue"], random_state=42)

english = rest[rest["language"] == "en"]
seed, _ = train_test_split(english, train_size=int(len(rest) * 0.3), stratify=english["queue"], random_state=42)

# фаза 1: первые 3000 тикетов только на английском, фаза 2: английский и немецкий вперемешку
stream = rest.drop(seed.index)
en = stream[stream["language"] == "en"].sample(frac=1, random_state=42)
phase1 = en.iloc[:3000].assign(phase=1)
phase2 = pd.concat([en.iloc[3000:], stream[stream["language"] == "de"]]).sample(frac=1, random_state=42).assign(phase=2)
stream = pd.concat([phase1, phase2])

for name, part in [("seed", seed), ("stream", stream), ("test", test)]:
    part.reset_index(drop=True).to_parquet(DATA_DIR / f"{name}.parquet", index=False)
    print(name, len(part), part["language"].value_counts().to_dict())
