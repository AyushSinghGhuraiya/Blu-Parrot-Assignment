"""
frontend/api_client.py
======================
Thin HTTP client — the only file that knows the FastAPI URL.
All other frontend files import from here, so changing the URL is a one-line fix.
"""

import requests

API_BASE = "http://localhost:8000"
TIMEOUT  = 120   # seconds — pipeline can take up to 30s on first run


def query(question: str, user_id: str, thread_id: str) -> dict:
    """
    POST /query to the FastAPI backend.

    Returns:
        {
            "answer":          str,
            "selected_source": str,   # 'youtube' | 'wiki' | 'hybrid' | 'fallback'
            "user_id":         str,
            "thread_id":       str,
        }

    Raises:
        ConnectionError  — if the FastAPI server is not running
        requests.HTTPError — for 4xx / 5xx responses
    """
    try:
        resp = requests.post(
            f"{API_BASE}/query",
            json={"query": question, "user_id": user_id, "thread_id": thread_id},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()

    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Cannot reach the backend. Make sure the FastAPI server is running:\n"
            "  conda activate bluParrot\n"
            "  uvicorn api:app --port 8000"
        )
