#!/usr/bin/env python3
"""
02_build_rag.py
===============
Step 2 of the YouTube RAG pipeline  —  run this ONCE after data/fetch_transcripts.py.

Two-phase design (keeps your system from overloading):

  PHASE A  — translate only  (no ML models, just Google Translate API calls)
    Reads   data/langchain/*.json  +  data/langgraph/*.json
    Saves   data/langchain_en/*.json  +  data/langgraph_en/*.json
    Safe to re-run: already-translated files are skipped automatically.

  PHASE B  — chunk + embed + store  (loads LaBSE once, then processes all files)
    Reads   data/langchain_en/*.json  +  data/langgraph_en/*.json
    Stores  youtube/chroma_db  (ChromaDB, LaBSE embeddings)
    Safe to re-run: videos already in ChromaDB are skipped automatically.

Run both phases:
    conda activate bluParrot
    python youtube/02_build_rag.py

Run only one phase:
    python youtube/02_build_rag.py --phase a
    python youtube/02_build_rag.py --phase b
"""

import json
import os
import sys
import time
import warnings
import logging
from pathlib import Path

# ── Silence noisy third-party output ──────────────────────────────────────────
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# ─── Paths ────────────────────────────────────────────────────────────────────

THIS_DIR        = Path(__file__).parent          # scripts/
ROOT_DIR        = THIS_DIR.parent                # project root
DATA_DIR        = ROOT_DIR / "data"
CHROMA_DIR      = str(ROOT_DIR / "vdb" / "chroma")
EMBED_MODEL_DIR = str(ROOT_DIR / "vdb" / "models")

# ─── Config ───────────────────────────────────────────────────────────────────

EMBED_MODEL     = "sentence-transformers/LaBSE"
COLLECTION_NAME = "campusx_youtube"

# GoogleTranslator web API works reliably up to ~2000 chars per call
TRANSLATE_CHUNK_SIZE = 2000

# Hindi source folders  →  English output folders  →  playlist label
PLAYLIST_CONFIG = [
    (DATA_DIR / "langchain",    DATA_DIR / "langchain_en",    "langchain"),
    (DATA_DIR / "langgraph",    DATA_DIR / "langgraph_en",    "langgraph"),
]


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE A — TRANSLATION  (Hindi → English)
# ═══════════════════════════════════════════════════════════════════════════════

def translate_to_english(text: str) -> str:
    """
    Translate a full Hindi transcript to English.

    GoogleTranslator has a ~4500-char limit per call, so the text is split
    into word-boundary segments, each translated separately, then joined.
    Falls back to the original Hindi segment if a call fails.
    """
    from deep_translator import GoogleTranslator

    if not text.strip():
        return text

    # ── Build segments within the character limit ─────────────────────────────
    words, segments, current, length = text.split(" "), [], [], 0
    for word in words:
        if length + len(word) + 1 > TRANSLATE_CHUNK_SIZE and current:
            segments.append(" ".join(current))
            current, length = [word], len(word)
        else:
            current.append(word)
            length += len(word) + 1
    if current:
        segments.append(" ".join(current))

    # ── Translate each segment ────────────────────────────────────────────────
    translator = GoogleTranslator(source="hi", target="en")
    translated, failed = [], 0

    for segment in segments:
        try:
            result = translator.translate(segment)
            translated.append(result or segment)
            time.sleep(1)                   # 1-second delay — be polite to the API
        except Exception:
            translated.append(segment)     # keep Hindi on failure
            failed += 1

    if failed:
        print(f"    ⚠  {failed}/{len(segments)} segments kept in Hindi (translate failed)")

    return " ".join(translated)


def run_phase_a() -> None:
    """
    Translate all Hindi transcript JSONs to English.
    Saves one JSON per video into the *_en folders.
    Already-translated files are skipped automatically.
    """
    print("━" * 55)
    print("PHASE A — Translating Hindi → English")
    print("━" * 55)

    total_done    = 0
    total_skipped = 0

    for src_dir, out_dir, playlist in PLAYLIST_CONFIG:
        print(f"\n── {playlist.upper()} ───")

        if not src_dir.exists():
            print(f"  Source folder not found: {src_dir}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        src_files = sorted(src_dir.glob("*.json"))
        src_files = [f for f in src_files if f.name != "_pending.json"]

        if not src_files:
            print("  No transcript files found.")
            continue

        for src_file in src_files:
            out_file = out_dir / src_file.name

            if out_file.exists():
                print(f"  [skip]      {src_file.stem}  (already translated)")
                total_skipped += 1
                continue

            with open(src_file, "r", encoding="utf-8") as f:
                video = json.load(f)

            title = video["title"][:55]
            print(f"  [translate] {src_file.stem}  {title} …", end=" ", flush=True)

            english_text = translate_to_english(video["transcript"])
            print("done")

            # Save with same structure but English transcript
            out_data = {**video, "transcript": english_text, "transcript_lang": "en"}
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(out_data, f, ensure_ascii=False, indent=2)

            total_done += 1

    print(f"\n{'─' * 55}")
    print(f"  Translated : {total_done} video(s)")
    print(f"  Skipped    : {total_skipped} already done")
    print(f"{'─' * 55}")
    print("Phase A complete. English transcripts saved to data/*_en/\n")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE B — CHUNK + EMBED + STORE
# ═══════════════════════════════════════════════════════════════════════════════

def build_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    os.environ["HF_HOME"] = EMBED_MODEL_DIR
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def build_vector_store(embeddings):
    from langchain_chroma import Chroma
    return Chroma(
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )


def split(text: str) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def split2docs(chunks: list[str], metadata: dict) -> list:
    from langchain_core.documents import Document
    return [Document(page_content=chunk, metadata=metadata) for chunk in chunks]


def video_already_ingested(vector_store, video_id: str) -> bool:
    result = vector_store.get(where={"video_id": video_id}, limit=1)
    return len(result["ids"]) > 0


def process_transcript(path: Path, vector_store, playlist: str) -> bool:
    with open(path, "r", encoding="utf-8") as f:
        video = json.load(f)

    video_id = video["video_id"]
    title    = video["title"][:55]

    if video_already_ingested(vector_store, video_id):
        print(f"  [skip]   {video_id}  {title}")
        return False

    metadata = {
        "video_id":        video["video_id"],
        "title":           video["title"],
        "url":             video["url"],
        "duration_min":    video["duration_min"],
        "channel":         video["channel"],
        "transcript_lang": video.get("transcript_lang", "en"),
        "playlist":        playlist,
    }

    chunks = split(video["transcript"])
    docs   = split2docs(chunks, metadata)
    vector_store.add_documents(docs)

    print(f"  [stored] {video_id}  {title}  ({len(chunks)} chunks)")
    return True


def run_phase_b() -> None:
    print("━" * 55)
    print("PHASE B — Chunking + Embedding + Storing in ChromaDB")
    print("━" * 55)

    print(f"\nLoading embedding model: {EMBED_MODEL}")
    embeddings   = build_embeddings()
    vector_store = build_vector_store(embeddings)
    print(f"ChromaDB → {CHROMA_DIR}  (collection: {COLLECTION_NAME!r})\n")

    total_added   = 0
    total_skipped = 0

    for _, out_dir, playlist in PLAYLIST_CONFIG:
        print(f"── {playlist.upper()} ───")

        if not out_dir.exists():
            print(f"  Translated folder not found: {out_dir}")
            print(f"  Run Phase A first.\n")
            continue

        en_files = sorted(out_dir.glob("*.json"))
        en_files = [f for f in en_files if f.name != "_pending.json"]

        if not en_files:
            print("  No translated files found — run Phase A first.")
            continue

        for file in en_files:
            was_added = process_transcript(file, vector_store, playlist)
            if was_added:
                total_added += 1
            else:
                total_skipped += 1

        print()

    total_docs = vector_store._collection.count()
    print(f"{'─' * 55}")
    print(f"  Added   : {total_added} new video(s)")
    print(f"  Skipped : {total_skipped} already-ingested video(s)")
    print(f"  Total   : {total_docs} chunks in ChromaDB")
    print(f"{'─' * 55}")
    print("\nPhase B complete. ChromaDB is ready for pipeline.py to use.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    phase = None
    if "--phase" in sys.argv:
        idx = sys.argv.index("--phase")
        if idx + 1 < len(sys.argv):
            phase = sys.argv[idx + 1].lower()

    if phase == "a":
        run_phase_a()
    elif phase == "b":
        run_phase_b()
    else:
        run_phase_a()
        run_phase_b()


if __name__ == "__main__":
    main()
