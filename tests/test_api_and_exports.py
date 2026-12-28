"""End-to-end FastAPI endpoint and cross-platform exporter verification tests."""

from __future__ import annotations

import io
import json

from fastapi.testclient import TestClient
from scipy.io import wavfile

from headphone_fixer.server import app


def test_full_api_workflow_and_exports():
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/devices").status_code == 200
    refs = client.get("/api/references").json()
    assert "harman_ie_2019v2" in refs["curves"]

    # Load synthetic demo & calibrate
    assert client.post("/api/session/demo").status_code == 200
    cal = client.post("/api/calibrate")
    assert cal.status_code == 200
    data = cal.json()
    assert data["reference_frame"] == "iec_60318_4_711"
    assert len(data["filters"]) >= 3

    # Verify all 5 export formats
    apo = client.get("/api/export/apo")
    assert apo.status_code == 200
    assert "Preamp:" in apo.text and "Filter 1: ON" in apo.text

    ee = client.get("/api/export/easyeffects")
    assert ee.status_code == 200
    ee_json = json.loads(ee.text)
    assert "equalizer#0" in ee_json["output"]

    cdsp = client.get("/api/export/camilladsp")
    assert cdsp.status_code == 200
    assert "type: Biquad" in cdsp.text

    fir = client.get("/api/export/fir")
    assert fir.status_code == 200
    fs, wav_arr = wavfile.read(io.BytesIO(fir.content))
    assert fs == 48000 and wav_arr.shape == (4096, 2)

    csv_resp = client.get("/api/export/csv")
    assert csv_resp.status_code == 200
    assert "fused_sigma_db" in csv_resp.text

    # Verify all 3 Perceptual Anchor Reference EQs
    for dev in ("blessing2", "q701", "he400se"):
        r_apo = client.get(f"/api/anchor-eq/{dev}?fmt=apo")
        r_ee = client.get(f"/api/anchor-eq/{dev}?fmt=easyeffects")
        assert r_apo.status_code == 200 and "Preamp:" in r_apo.text
        assert r_ee.status_code == 200 and "equalizer#0" in json.loads(r_ee.text)["output"]

    # Verify REW .txt import works
    rew_sample = "* REW Export\n20.0 0.0\n50.0 1.2\n100.0 2.0\n200.0 1.5\n500.0 0.0\n1000.0 0.0\n2000.0 3.0\n4000.0 5.0\n8000.0 2.0\n16000.0 -4.0\n"
    imp = client.post(
        "/api/sweeps/import",
        data={"role": "dut_l", "label": "rew_test"},
        files={"file": ("rew_test.txt", rew_sample.encode("utf-8"), "text/plain")},
    )
    assert imp.status_code == 200
    assert imp.json()["label"] == "rew_test"
