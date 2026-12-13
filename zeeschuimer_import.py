#!/usr/bin/env python3
"""
Zeeschuimer / 4CAT importer for the lab-grown meat comment study.

Replaces step 1 (collect) of labmeat_pipeline.py. BOTH FILES NEED TO BE IN THE SAME FOLDER.
CHANGE LATER

  inspect     show what is inside your export(s) and which fields are detected
              (prints field NAMES only, never comment text or usernames)
  candidates  build a pool of candidate videos + a review sheet for manual coding
  finalize    keep the videos you marked as rants, write data/videos.csv and
              data/comments_raw.csv (hashed IDs, NO usernames)

After `finalize`, run:
  python labmeat_pipeline.py preprocess
  python labmeat_pipeline.py stratify
  python labmeat_pipeline.py classify

Supported inputs (put them in ./exports):
  * Zeeschuimer raw .ndjson / .json   (posts and comments can be in one file)
  * 4CAT / Zeehaven .csv              (name comment files with "comment" in the filename)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from labmeat_pipeline import DATA, F_RAW, F_VIDEOS, VIDEO_SYSTEM, anon_id, llm_json

F_POOL = DATA / "comments_pool.csv"
F_REVIEW = DATA / "video_review.csv"
MAX_DURATION_S = 120

# Candidate field locations (dotted paths). First match wins. Zeeschuimer's TikTok
# data comes in two shapes (web page vs. API), so both are listed.
VIDEO_FIELDS = {
    "id": ["id", "aweme_id", "item_id", "video_id", "post_id"],
    "desc": ["desc", "description", "caption", "body"],
    "duration": ["video.duration", "duration", "video_duration"],
    "views": ["stats.playCount", "statistics.play_count", "play_count", "playCount", "views"],
    "likes": ["stats.diggCount", "statistics.digg_count", "like_count", "likes"],
    "comments": ["stats.commentCount", "statistics.comment_count", "comment_count"],
    "shares": ["stats.shareCount", "statistics.share_count", "share_count"],
    "created": ["createTime", "create_time", "timestamp"],
    "lang": ["textLanguage", "desc_language", "language"],
}
COMMENT_FIELDS = {
    "id": ["cid", "id", "comment_id"],
    "video_id": ["aweme_id", "video_id", "item_id", "post_id", "thread_id"],
    "text": ["text", "body", "comment", "comment_text"],
    "likes": ["digg_count", "diggCount", "like_count", "likes"],
    "reply_to": ["reply_id", "reply_comment_id", "parent_comment_id"],
    "created": ["create_time", "createTime", "timestamp"],
}


# --------------------------------------------------------------------------- #
# Reading exports
# --------------------------------------------------------------------------- #
def dig_path(d, path):
    if path in d:                      # flat CSV column that happens to contain a dot
        return path, d[path]
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None, None
    return path, cur


def find(d, spec, key, overrides):
    """Return (matched_path, value) for a logical field."""
    paths = [overrides[key]] if key in overrides else spec[key]
    for p in paths:
        path, val = dig_path(d, p)
        if val not in (None, ""):
            return path, val
    return None, None


def get(d, spec, key, overrides):
    return find(d, spec, key, overrides)[1]


def iter_items(path: Path):
    """Yield (kind, data) where kind is 'post' or 'comment'. No user fields are read later."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        kind = "comment" if "comment" in path.stem.lower() else "post"
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for row in df.to_dict("records"):
            yield kind, row
    elif suffix in (".ndjson", ".jsonl", ".json"):
        text = path.read_text(encoding="utf-8")
        if text.lstrip().startswith("["):
            objs = json.loads(text)
        else:
            objs = []
            for line in text.splitlines():
                line = line.strip()
                if line:
                    try:
                        objs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        for obj in objs:
            if not isinstance(obj, dict):
                continue
            platform = str(obj.get("source_platform", "")).lower()
            if platform and "tiktok" not in platform:
                continue
            data = obj["data"] if isinstance(obj.get("data"), dict) else obj
            is_comment = "comment" in platform or ("cid" in data and "text" in data)
            yield ("comment" if is_comment else "post"), data


def export_files(folder: str):
    files = sorted(p for p in Path(folder).rglob("*")
                   if p.suffix.lower() in (".ndjson", ".jsonl", ".json", ".csv"))
    if not files:
        raise SystemExit(f"No .ndjson/.json/.csv files found in '{folder}/'.")
    return files


def parse_map(pairs):
    v, c = {}, {}
    for p in pairs or []:
        k, col = p.split("=", 1)
        scope, field = k.split(".", 1)
        (v if scope == "video" else c)[field] = col
    return v, c


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def duration_seconds(data, raw):
    v = num(raw)
    if v is None:
        return None
    aweme_style = "create_time" in data and "createTime" not in data
    if v > 3600 or (aweme_style and v >= 1000):   # milliseconds
        return v / 1000
    return v


def looks_non_english(text: str) -> bool:
    """Lenient: only reject when detection is confident and text is long enough."""
    import re
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0
    t = re.sub(r"[#@]\w+|https?://\S+", "", text).strip()
    if len(t) < 25:
        return False
    try:
        top = detect_langs(t)[0]
        return top.lang != "en" and top.prob > 0.9
    except Exception:
        return False


def keep_comment(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True                                   # emoji-only; dropped later if irrelevant
    if sum(c.isascii() for c in letters) / len(letters) < 0.8:
        return False                                  # mostly non-Latin script
    return not looks_non_english(text)


def structure(obj, depth=0, max_depth=3, indent=""):
    """Print keys and value TYPES only (no values -> no personal data on screen)."""
    if isinstance(obj, dict) and depth <= max_depth:
        for k, v in obj.items():
            print(f"{indent}{k}: {type(v).__name__}")
            structure(v, depth + 1, max_depth, indent + "  ")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_inspect(a):
    vo, co = parse_map(a.map)
    for path in export_files(a.exports):
        counts, first = {"post": 0, "comment": 0}, {}
        for kind, data in iter_items(path):
            counts[kind] += 1
            first.setdefault(kind, data)
        print(f"\n=== {path.name}: {counts['post']} posts, {counts['comment']} comments")
        for kind, spec, ov in (("post", VIDEO_FIELDS, vo), ("comment", COMMENT_FIELDS, co)):
            if kind not in first:
                continue
            print(f"\n-- structure of first {kind} (names/types only)")
            structure(first[kind])
            print(f"-- detected {kind} fields")
            for key in spec:
                p, v = find(first[kind], spec, key, ov)
                print(f"   {key:10s} <- {p if p else 'NOT FOUND'}")
    print("\nIf something important says NOT FOUND, use e.g.  --map comment.text=body")


def cmd_candidates(a):
    vo, co = parse_map(a.map)
    videos, comments, seen = {}, [], set()

    for path in export_files(a.exports):
        for kind, data in iter_items(path):
            if kind == "post":
                vid = get(data, VIDEO_FIELDS, "id", vo)
                if vid is None or str(vid) in videos:
                    continue
                vid = str(vid)
                videos[vid] = {
                    "rank_capture": len(videos),
                    "desc": str(get(data, VIDEO_FIELDS, "desc", vo) or ""),
                    "duration_s": duration_seconds(data, get(data, VIDEO_FIELDS, "duration", vo)),
                    "views": num(get(data, VIDEO_FIELDS, "views", vo), 0),
                    "likes": num(get(data, VIDEO_FIELDS, "likes", vo), 0),
                    "comments_displayed": num(get(data, VIDEO_FIELDS, "comments", vo), 0),
                    "shares": num(get(data, VIDEO_FIELDS, "shares", vo), 0),
                    "created": get(data, VIDEO_FIELDS, "created", vo),
                    "lang": str(get(data, VIDEO_FIELDS, "lang", vo) or ""),
                }
            else:
                vid = get(data, COMMENT_FIELDS, "video_id", co)
                text = get(data, COMMENT_FIELDS, "text", co)
                if vid is None or not text:
                    continue
                cid = get(data, COMMENT_FIELDS, "id", co) or f"{vid}:{text}"
                if (vid, cid) in seen:
                    continue
                seen.add((vid, cid))
                reply = get(data, COMMENT_FIELDS, "reply_to", co)
                comments.append({
                    "vid": str(vid), "cid": str(cid), "text": str(text),
                    "like_count": num(get(data, COMMENT_FIELDS, "likes", co), 0),
                    "is_reply": reply not in (None, "", "0", 0),
                    "create_time": get(data, COMMENT_FIELDS, "created", co),
                })

    print(f"Read {len(videos)} unique videos and {len(comments)} unique comments")
    if not videos:                                    # comments only: no metadata to filter on
        print("WARNING: no video metadata found; videos can't be filtered by length/language.")
        for i, v in enumerate(dict.fromkeys(c["vid"] for c in comments)):
            videos[v] = {"rank_capture": i, "desc": "", "duration_s": None, "views": 0,
                         "likes": 0, "comments_displayed": 0, "shares": 0,
                         "created": None, "lang": ""}

    # ---- comment filtering (English) ----
    comments = [c for c in comments if keep_comment(c["text"])]
    n_by_video = pd.Series([c["vid"] for c in comments]).value_counts().to_dict()

    # ---- video filtering ----
    kept = {}
    drop = {"too_long": 0, "non_english": 0, "no_comments": 0}
    for vid, v in videos.items():
        if v["duration_s"] is not None and v["duration_s"] >= MAX_DURATION_S:
            drop["too_long"] += 1; continue
        if v["lang"]:
            if not v["lang"].lower().startswith("en"):
                drop["non_english"] += 1; continue
        elif looks_non_english(v["desc"]):
            drop["non_english"] += 1; continue
        if n_by_video.get(vid, 0) == 0:
            drop["no_comments"] += 1; continue
        kept[vid] = v
    print(f"After filters: {len(kept)} videos kept; dropped {drop}")

    order = sorted(kept.items(),
                   key=(lambda kv: -kv[1]["views"]) if a.rank == "views"
                   else (lambda kv: kv[1]["rank_capture"]))
    order = order[: a.pool]

    rows = []
    for i, (vid, v) in enumerate(order, 1):
        suggestion = ""
        if a.llm_suggest and v["desc"]:
            try:
                suggestion = llm_json(VIDEO_SYSTEM, v["desc"][:2000]).get("personal_opinion")
            except RuntimeError:
                suggestion = ""
        rows.append({
            "rank": i,
            "video_key": anon_id("video", vid),
            "url": f"https://www.tiktok.com/@/video/{vid}",
            "caption": v["desc"][:300],
            "duration_s": v["duration_s"], "views": v["views"], "likes": v["likes"],
            "shares": v["shares"], "comments_displayed": v["comments_displayed"],
            "n_comments_captured": n_by_video.get(vid, 0), "created": v["created"],
            "llm_suggestion": suggestion,
            "is_rant": "",                       # <- YOU fill this in (1 = yes, 0 = no)
        })
    pd.DataFrame(rows).to_csv(F_REVIEW, index=False)

    keep_ids = {anon_id("video", vid): vid for vid, _ in order}
    pool = [{
        "comment_key": anon_id("comment", c["cid"]),
        "video_key": anon_id("video", c["vid"]),
        "text": c["text"], "like_count": c["like_count"],
        "is_reply": c["is_reply"], "create_time": c["create_time"],
    } for c in comments if anon_id("video", c["vid"]) in keep_ids]
    pd.DataFrame(pool).to_csv(F_POOL, index=False)

    print(f"\nWrote {F_REVIEW}  ({len(rows)} candidate videos) and {F_POOL} ({len(pool)} comments)")
    print("NEXT: open video_review.csv, watch each video, put 1 (rant/personal opinion) "
          "or 0 in the is_rant column, save, then run `finalize`.")


def cmd_finalize(a):
    rev = pd.read_csv(F_REVIEW, dtype=str).fillna("")
    yes = rev["is_rant"].str.strip().str.lower().isin(["1", "y", "yes", "true", "x"])
    chosen = rev[yes].copy()
    chosen["rank"] = chosen["rank"].astype(int)
    chosen = chosen.sort_values("rank").head(a.n)
    if len(chosen) < a.n:
        print(f"NOTE: only {len(chosen)} videos marked is_rant=1 (target {a.n}). "
              f"Capture more videos or mark more rows.")

    pool = pd.read_csv(F_POOL)
    comments = pool[pool["video_key"].isin(chosen["video_key"])]

    chosen.drop(columns=["url", "caption", "llm_suggestion"]).to_csv(F_VIDEOS, index=False)
    comments.to_csv(F_RAW, index=False)
    print(f"Final: {len(chosen)} videos -> {F_VIDEOS}; {len(comments)} comments -> {F_RAW}")
    print("NEXT: python labmeat_pipeline.py preprocess && stratify && classify")
    print("THEN: delete ./exports and data/video_review.csv (they contain usernames/URLs/captions).")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inspect", "candidates"):
        s = sub.add_parser(name)
        s.add_argument("--exports", default="exports", help="folder with your export files")
        s.add_argument("--map", action="append",
                       help="override a field, e.g. --map comment.text=body (repeatable)")
        if name == "candidates":
            s.add_argument("--pool", type=int, default=250,
                           help="how many candidate videos to put in the review sheet")
            s.add_argument("--rank", choices=["capture", "views"], default="capture",
                           help="order candidates by capture order (search ranking) or views")
            s.add_argument("--llm-suggest", action="store_true",
                           help="prefill a rant/opinion suggestion from captions (weak; optional)")
    f = sub.add_parser("finalize")
    f.add_argument("--n", type=int, default=100)

    a = ap.parse_args()
    {"inspect": cmd_inspect, "candidates": cmd_candidates, "finalize": cmd_finalize}[a.cmd](a)


if __name__ == "__main__":
    main()
