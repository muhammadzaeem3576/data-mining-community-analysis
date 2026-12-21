"""
Collect public reply posts from the Julia Discourse Community.

Dataset: Julia Discourse Community Discussion Dataset
         Reply Posts from 1 January to 30 June 2023
Student: Muhammad Zaeem (SP25-BDS-030), DSC306 Data Mining Lab

Source: https://discourse.julialang.org (public Discourse JSON API)
No login or private data is used. Requests are rate-limited and cached
to disk so the collection can be resumed.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BASE = "https://discourse.julialang.org"
START = pd.Timestamp("2023-01-01", tz="UTC")
END = pd.Timestamp("2023-07-01", tz="UTC")  # exclusive
# Post-ID window that safely covers the date range (verified by probing
# /posts.json: id 439999 was 2022-12-26, id 479999 was 2023-07-03).
ID_LOW = 440_500
ID_HIGH = 480_000
CHUNK = 2_500
WORKERS = 3
DELAY = 0.4  # seconds between requests per worker

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "julia_discourse_raw_posts.jsonl"
CATEGORIES = DATA / "julia_discourse_categories.json"
CLEAN_CSV = DATA / "julia_discourse_cleaned.csv"
SUMMARY = ROOT / "output" / "dataset_validation.json"

HEADERS = {
    "User-Agent": "COMSATS-DSC306-student-project/1.0 "
                  "(academic dataset collection; Muhammad Zaeem SP25-BDS-030)"
}
KEEP_FIELDS = [
    "id", "username", "created_at", "raw", "post_number",
    "reply_to_post_number", "topic_id", "topic_title", "category_id",
    "post_type", "hidden", "deleted_at", "user_deleted", "score",
    "reply_count", "reads", "like_count",
]


def get_json(session: requests.Session, path: str, params: dict | None = None):
    for attempt in range(6):
        r = session.get(BASE + path, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            wait = float(r.headers.get("Retry-After", 2 ** attempt * 2))
            time.sleep(min(wait, 60))
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed after retries: {path} {params}")


def collect_chunk(low: int, high: int) -> list[dict]:
    """Collect posts with low < id < high, paging downwards by post id."""
    session = requests.Session()
    session.headers.update(HEADERS)
    posts: dict[int, dict] = {}
    before = high
    while before > low:
        data = get_json(session, "/posts.json", {"before": before})
        page = data.get("latest_posts", [])
        if not page:
            break
        for p in page:
            if low < p["id"] < high:
                posts[p["id"]] = {k: p.get(k) for k in KEEP_FIELDS}
        before = min(p["id"] for p in page)
        time.sleep(DELAY)
    return list(posts.values())


def collect() -> pd.DataFrame:
    DATA.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    cats = get_json(session, "/categories.json", {"include_subcategories": "true"})
    CATEGORIES.write_text(json.dumps(cats, indent=2))

    if RAW.exists():
        rows = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
        print(f"Using cached raw posts: {len(rows)}")
        return pd.DataFrame(rows)

    chunks = [(lo, min(lo + CHUNK, ID_HIGH)) for lo in range(ID_LOW, ID_HIGH, CHUNK)]
    all_posts: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(collect_chunk, lo, hi): (lo, hi) for lo, hi in chunks}
        for fut in as_completed(futures):
            lo, hi = futures[fut]
            posts = fut.result()
            for p in posts:
                all_posts[p["id"]] = p
            print(f"chunk {lo}-{hi}: {len(posts)} posts "
                  f"(total so far {len(all_posts)})", flush=True)

    rows = sorted(all_posts.values(), key=lambda p: p["id"])
    with RAW.open("w") as f:
        for p in rows:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} raw posts to {RAW}")
    return pd.DataFrame(rows)


def category_map() -> dict[int, str]:
    cats = json.loads(CATEGORIES.read_text())["category_list"]["categories"]
    mapping: dict[int, str] = {}
    for c in cats:
        mapping[c["id"]] = c["name"]
        for sub in c.get("subcategory_list") or []:
            mapping[sub["id"]] = sub["name"]
    return mapping


def clean_text(raw: str) -> str:
    text = raw or ""
    text = re.sub(r"\[quote[^\]]*\].*?\[/quote\]", " ", text, flags=re.S | re.I)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)          # code blocks
    text = re.sub(r"`[^`]*`", " ", text)                        # inline code
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)           # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)        # links -> text
    text = re.sub(r"https?://\S+", " ", text)                    # bare URLs
    text = re.sub(r"<[^>]+>", " ", text)                         # HTML tags
    text = re.sub(r"@\w+", " ", text)                            # mentions
    text = re.sub(r"[:;][\-]?[)D(Pp/\\]", " ", text)            # emoticons
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict = {}
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    stats["raw_posts_collected"] = int(len(df))

    in_range = df[(df["created_at"] >= START) & (df["created_at"] < END)].copy()
    stats["posts_in_date_range"] = int(len(in_range))
    stats["users_in_date_range"] = int(in_range["username"].nunique())

    # (topic_id, post_number) -> author, for resolving linked users.
    author_of = {
        (int(r.topic_id), int(r.post_number)): r.username
        for r in in_range.itertuples()
    }

    replies = in_range[in_range["post_number"] > 1].copy()
    stats["reply_posts"] = int(len(replies))

    def linked_user(row) -> str | None:
        target = row["reply_to_post_number"]
        if pd.notna(target):
            return author_of.get((int(row["topic_id"]), int(target)))
        # General topic reply -> topic creator (post_number 1).
        return author_of.get((int(row["topic_id"]), 1))

    replies["linked_user"] = replies.apply(linked_user, axis=1)
    stats["replies_with_linked_user"] = int(replies["linked_user"].notna().sum())

    replies = replies[
        replies["linked_user"].notna()
        & (replies["linked_user"] != replies["username"])          # no self-replies
        & (replies["post_type"] == 1)                              # regular posts
        & (~replies["hidden"].fillna(False))
        & (replies["deleted_at"].isna())
        & (~replies["username"].str.lower().isin(["system", "discobot"]))
    ].copy()
    stats["after_link_and_system_filters"] = int(len(replies))

    replies["text"] = replies["raw"].fillna("").map(clean_text)
    replies["word_count"] = replies["text"].str.split().str.len()
    replies = replies[replies["word_count"] >= 5].copy()
    stats["after_min_5_words"] = int(len(replies))

    # Active-core authors: at least 3 kept replies in the period, so that
    # dominant-topic-per-user in Task 5 is meaningful.
    counts = replies["username"].value_counts()
    active = counts[counts >= 3].index
    clean = replies[replies["username"].isin(active)].copy()
    stats["active_core_authors_min_3_replies"] = int(len(active))

    cmap = category_map()
    clean["category"] = clean["category_id"].map(cmap).fillna("Unknown")
    clean = clean.rename(columns={
        "id": "message_id",
        "username": "author",
        "created_at": "timestamp",
        "topic_title": "topic",
    })
    clean = clean[[
        "message_id", "author", "linked_user", "timestamp", "category",
        "topic_id", "topic", "post_number", "reply_to_post_number",
        "text", "word_count", "score", "reply_count", "reads",
    ]].sort_values("timestamp").reset_index(drop=True)

    stats["clean_messages"] = int(len(clean))
    stats["clean_authors"] = int(clean["author"].nunique())
    stats["clean_linked_users"] = int(clean["linked_user"].nunique())
    stats["clean_distinct_users_total"] = int(
        pd.concat([clean["author"], clean["linked_user"]]).nunique())
    stats["clean_topics"] = int(clean["topic_id"].nunique())
    stats["date_min"] = str(clean["timestamp"].min())
    stats["date_max"] = str(clean["timestamp"].max())
    stats["categories"] = clean["category"].value_counts().to_dict()
    stats["top_authors"] = clean["author"].value_counts().head(15).to_dict()
    stats["median_words"] = float(clean["word_count"].median())
    stats["mean_words"] = float(clean["word_count"].mean())
    stats["missing_values"] = clean.isna().sum().to_dict()
    stats["duplicate_message_ids"] = int(clean["message_id"].duplicated().sum())
    stats["self_replies"] = int((clean["author"] == clean["linked_user"]).sum())
    return clean, stats


def main() -> None:
    raw = collect()
    clean, stats = build_clean(raw)
    clean.to_csv(CLEAN_CSV, index=False)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
    print(f"\nCleaned dataset: {CLEAN_CSV} ({len(clean)} rows)")


if __name__ == "__main__":
    main()
