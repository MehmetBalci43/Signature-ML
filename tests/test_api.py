"""FastAPI backend birim testleri (M6)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app


def test_api_health_and_demo_catalog() -> None:
    if not Path("runs/m3_resnet18/best.pt").exists():
        pytest.skip("runs/m3_resnet18/best.pt bulunamadı.")

    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"

    cat = client.get("/api/demo/catalog")
    assert cat.status_code == 200
    datasets = cat.json()["datasets"]
    assert len(datasets) >= 1

    # Tek bir demo doğrulama isteği uçtan uca çalışmalı
    first_ds = datasets[0]
    first_writer = first_ds["writers"][0]["writer_id"]
    ver = client.post(
        "/api/demo/verify",
        json={
            "dataset": first_ds["id"],
            "writer_id": first_writer,
            "k_refs": 3,
            "test_kind": "forgery",
            "test_index": 0,
        },
    )
    assert ver.status_code == 200
    vbody = ver.json()
    assert vbody["decision"] in ("ACCEPT", "REVIEW", "REJECT")
    assert vbody["images"]["overlay_png"].startswith("data:image/png;base64,")
    assert vbody["images"]["alignment_overlay_png"].startswith("data:image/png;base64,")
