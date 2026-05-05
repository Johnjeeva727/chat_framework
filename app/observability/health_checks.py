# app/observability/health_checks.py placeholder
import requests

def check_chromadb():
    try:
        response = requests.get("http://chromadb:8000/api/v2/heartbeat", timeout=2)
        if response.status_code == 200:
            return {"status": "ok"}
        return {"status": "error", "error": "bad response"}
    except Exception as e:
        return {"status": "error", "error": str(e)}# app/observability/health_checks.py placeholder
