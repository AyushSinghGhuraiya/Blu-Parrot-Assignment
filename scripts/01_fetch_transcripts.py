#!/usr/bin/env python3
"""
fetch_transcripts.py
====================
Fetch YouTube transcripts for an entire playlist and save them locally.

Usage:
    python data/fetch_transcripts.py <playlist_url> <folder_name>

Examples:
    python data/fetch_transcripts.py \
        "https://www.youtube.com/watch?v=pSVk-5WemQ0&list=PLKnIA16_RmvaTbihpo4MtzVm4XOQa0ER0" \
        langchain

    python data/fetch_transcripts.py \
        "https://www.youtube.com/watch?v=yC36gN-rqjo&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL" \
        langgraph

Output:
    data/<folder_name>/<video_id>.json   — one file per video

Each file contains:
    {
      "video_id":       "pSVk-5WemQ0",
      "title":          "GenAI Roadmap for Beginners | CampusX",
      "url":            "https://www.youtube.com/watch?v=pSVk-5WemQ0",
      "duration_min":   50,
      "channel":        "CampusX",
      "transcript_lang": "hi",
      "transcript":     "हाय गाइस माय नेम इज नितेश..."
    }

Notes:
    - Already-downloaded videos are skipped automatically (safe to re-run).
    - Transcripts are stored as-is (raw language, usually Hindi for CampusX).
    - Translation, chunking, and embedding happen in later pipeline steps.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

# ── Constants ─────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data"   # project root / data/

# yt-dlp may live in the base conda env rather than the active one — search common locations
import shutil as _shutil
_SEARCH_PATHS = [
    "/opt/anaconda3/bin/yt-dlp",
    "/opt/homebrew/bin/yt-dlp",
    "/usr/local/bin/yt-dlp",
]
YTDLP_PATH = (
    _shutil.which("yt-dlp")
    or next((p for p in _SEARCH_PATHS if Path(p).exists()), None)
    or "yt-dlp"
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_playlist_videos(playlist_url: str) -> list[dict]:
    """
    Use yt-dlp to fetch playlist metadata without downloading any video.
    Returns a list of dicts with video_id, title, url, duration_min, channel.
    """
    print(f"Fetching playlist metadata via yt-dlp…")

    result = subprocess.run(
        [str(YTDLP_PATH), "--flat-playlist", "--dump-json", playlist_url],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"  yt-dlp error: {result.stderr[:300]}")
        return []

    videos = []
    for line in result.stdout.strip().splitlines():
        raw     = json.loads(line)
        title   = raw.get("title", "")
        channel = title.split("|")[-1].strip() if "|" in title else "Unknown"

        videos.append({
            "video_id":    raw["id"],
            "title":       title,
            "url":         raw.get("webpage_url", f"https://www.youtube.com/watch?v={raw['id']}"),
            "duration_min": round((raw.get("duration") or 0) / 60),
            "channel":     channel,
        })

    print(f"Found {len(videos)} video(s) in playlist.\n")
    return videos


def fetch_transcript(video_id: str) -> tuple[str | None, str | None]:
    """
    Fetch the transcript for a single video.

    Tries English first; falls back to the first available language.
    Returns (transcript_text, language_code) or (None, None) on failure.
    """
    api = YouTubeTranscriptApi()
    try:
        try:
            fetched = api.fetch(video_id, languages=["en"])
            lang    = "en"
        except NoTranscriptFound:
            transcript_list = api.list(video_id)
            first           = next(iter(transcript_list))
            fetched         = first.fetch()
            lang            = first.language_code

        text = " ".join(s.text for s in fetched.snippets)
        return text, lang

    except (TranscriptsDisabled, VideoUnavailable):
        return None, None
    except Exception as exc:
        print(f"    ⚠  {exc.__class__.__name__}: {str(exc)[:120]}")
        return None, None


# ── Main ──────────────────────────────────────────────────────────────────────

def main(playlist_url: str, folder_name: str) -> None:
    out_dir = DATA_DIR / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Get video list ────────────────────────────────────────────────────────
    videos = get_playlist_videos(playlist_url)
    if not videos:
        print("No videos found. Check the playlist URL.")
        return

    saved   = skipped = 0
    pending = []   # videos that still need a transcript (rate-limited / unavailable)

    for i, video in enumerate(videos, 1):
        vid_id   = video["video_id"]
        title    = video["title"][:60]
        out_file = out_dir / f"{vid_id}.json"

        # ── Skip already-downloaded ───────────────────────────────────────────
        if out_file.exists():
            print(f"[{i:2}/{len(videos)}] {vid_id}  ⏭  already saved — skip")
            skipped += 1
            continue

        print(f"[{i:2}/{len(videos)}] {vid_id}  {title} …", end=" ", flush=True)

        transcript, lang = fetch_transcript(vid_id)

        if transcript is None:
            print("✗  no transcript — added to pending list")
            pending.append(video)   # keep metadata so we can retry cleanly
        else:
            video["transcript_lang"] = lang
            video["transcript"]      = transcript
            out_file.write_text(json.dumps(video, ensure_ascii=False, indent=2))
            print(f"✓  {len(transcript.split()):,} words  [{lang}]")
            saved += 1

        time.sleep(1)   # be polite to YouTube — avoid rate limiting

    # ── Save pending list ─────────────────────────────────────────────────────
    pending_file = out_dir / "_pending.json"
    if pending:
        pending_file.write_text(json.dumps(pending, ensure_ascii=False, indent=2))
    elif pending_file.exists():
        pending_file.unlink()   # all done — clean up old pending file

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 52}")
    print(f"  Saved   : {saved}   →  {out_dir}/")
    print(f"  Skipped : {skipped}  (already on disk)")
    print(f"  Pending : {len(pending)}  (rate-limited — retry later)")
    print(f"{'─' * 52}")

    if pending:
        print(f"\n  Pending list saved to: {pending_file.name}")
        print("  Re-run the same command later — saved videos are skipped")
        print("  automatically so you only fetch what's missing.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python data/fetch_transcripts.py <playlist_url> <folder_name>")
        print("")
        print("Example:")
        print('  python data/fetch_transcripts.py "https://youtube.com/playlist?list=..." langchain')
        sys.exit(1)

    main(playlist_url=sys.argv[1], folder_name=sys.argv[2])
