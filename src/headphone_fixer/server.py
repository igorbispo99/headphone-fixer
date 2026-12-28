"""FastAPI backend for Headphone Fixer local web application."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .dsp import CANONICAL_FREQS, interp_log_freq
from .io_formats import (
    BUNDLED_CURVES,
    SESSIONS_DIR,
    export_camilladsp_yaml,
    export_csv_table,
    export_easyeffects_json,
    export_equalizer_apo,
    export_min_phase_fir_wav_bytes,
    parse_fr_text,
)
from .models import (
    EpistemicParameters,
    MeasurementRole,
    OptimizerConfig,
    PsychoacousticTrial,
    SessionState,
    SineSweepPeakMarker,
    SweepRecord,
)
from .pipeline import ANCHOR_DEVICE_MAP, build_synthetic_demo_session, generate_anchor_eq, run_calibration
from .sweep import capture_live_sweep, list_audio_devices

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Headphone Fixer — Acoustic Substitution & Regularized EQ")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory active session (persisted to data/sessions/<name>.json on save)
_ACTIVE_SESSION: SessionState = SessionState()


class LiveSweepRequest(BaseModel):
    role: MeasurementRole
    label: str
    input_device: Optional[str] = None
    output_device: Optional[str] = None
    input_channel: int = -1
    output_channel: Literal["L", "R", "BOTH"] = "BOTH"
    amplitude: float = 0.10
    duration: float = 4.0


class SessionSettingsUpdate(BaseModel):
    session_name: Optional[str] = None
    reference_id: Optional[str] = None
    target_id: Optional[str] = None
    optimizer_config: Optional[OptimizerConfig] = None
    epistemic_params: Optional[EpistemicParameters] = None


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/devices")
def api_devices() -> dict:
    return list_audio_devices()


@app.get("/api/references")
def api_references() -> dict:
    return {"curves": BUNDLED_CURVES, "anchor_devices": list(ANCHOR_DEVICE_MAP.keys())}


@app.get("/api/session")
def api_get_session() -> SessionState:
    return _ACTIVE_SESSION


@app.patch("/api/session/settings")
def api_update_settings(patch: SessionSettingsUpdate) -> SessionState:
    if patch.session_name is not None:
        _ACTIVE_SESSION.session_name = patch.session_name
    if patch.reference_id is not None:
        _ACTIVE_SESSION.reference_id = patch.reference_id
    if patch.target_id is not None:
        _ACTIVE_SESSION.target_id = patch.target_id
    if patch.optimizer_config is not None:
        _ACTIVE_SESSION.optimizer_config = patch.optimizer_config
    if patch.epistemic_params is not None:
        _ACTIVE_SESSION.epistemic_params = patch.epistemic_params
    return _ACTIVE_SESSION


@app.post("/api/session/reset")
def api_reset_session() -> SessionState:
    global _ACTIVE_SESSION
    _ACTIVE_SESSION = SessionState()
    return _ACTIVE_SESSION


@app.post("/api/session/demo")
def api_load_demo() -> SessionState:
    global _ACTIVE_SESSION
    demo, _ = build_synthetic_demo_session()
    _ACTIVE_SESSION = demo
    return _ACTIVE_SESSION


@app.post("/api/session/save")
def api_save_session() -> dict:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in _ACTIVE_SESSION.session_name) or "session"
    out_path = SESSIONS_DIR / f"{safe_name}.json"
    out_path.write_text(_ACTIVE_SESSION.model_dump_json(indent=2), encoding="utf-8")
    return {"saved_to": str(out_path), "name": safe_name}


@app.get("/api/sessions")
def api_list_sessions() -> dict:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in SESSIONS_DIR.glob("*.json"))
    return {"sessions": names}


@app.post("/api/sessions/{name}/load")
def api_load_saved_session(name: str) -> SessionState:
    global _ACTIVE_SESSION
    path = SESSIONS_DIR / f"{name}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Session '{name}' not found.")
    _ACTIVE_SESSION = SessionState.model_validate_json(path.read_text(encoding="utf-8"))
    return _ACTIVE_SESSION


@app.post("/api/sweeps/capture")
def api_capture_sweep(req: LiveSweepRequest) -> SweepRecord:
    try:
        rec = capture_live_sweep(
            role=req.role,
            label=req.label,
            input_device=req.input_device,
            output_device=req.output_device,
            input_channel=req.input_channel,
            output_channel=req.output_channel,
            amplitude=req.amplitude,
            duration=req.duration,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    _ACTIVE_SESSION.sweeps.append(rec)
    return rec


@app.post("/api/sweeps/import")
async def api_import_sweep(
    role: MeasurementRole = Form(...),
    label: str = Form(""),
    file: UploadFile = File(...),
) -> SweepRecord:
    raw = (await file.read()).decode("utf-8", errors="ignore")
    try:
        freqs, db = parse_fr_text(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    interp = interp_log_freq(freqs, db, CANONICAL_FREQS)
    rec = SweepRecord(
        id=str(uuid.uuid4())[:8],
        role=role,
        label=label or (file.filename or "Imported Sweep"),
        frequencies=CANONICAL_FREQS.tolist(),
        magnitude_db=interp.tolist(),
    )
    _ACTIVE_SESSION.sweeps.append(rec)
    return rec


@app.delete("/api/sweeps/{sweep_id}")
def api_delete_sweep(sweep_id: str) -> dict:
    before = len(_ACTIVE_SESSION.sweeps)
    _ACTIVE_SESSION.sweeps = [s for s in _ACTIVE_SESSION.sweeps if s.id != sweep_id]
    if len(_ACTIVE_SESSION.sweeps) == before:
        raise HTTPException(status_code=404, detail="Sweep not found.")
    return {"deleted": sweep_id}


@app.post("/api/psychoacoustic/trials")
def api_add_trial(trial: PsychoacousticTrial) -> PsychoacousticTrial:
    if not trial.id:
        trial.id = str(uuid.uuid4())[:8]
    _ACTIVE_SESSION.psychoacoustic_trials.append(trial)
    return trial


@app.delete("/api/psychoacoustic/trials/{trial_id}")
def api_delete_trial(trial_id: str) -> dict:
    _ACTIVE_SESSION.psychoacoustic_trials = [
        t for t in _ACTIVE_SESSION.psychoacoustic_trials if t.id != trial_id
    ]
    return {"deleted": trial_id}


@app.post("/api/psychoacoustic/peaks")
def api_add_peak(peak: SineSweepPeakMarker) -> list[SineSweepPeakMarker]:
    _ACTIVE_SESSION.sine_peak_markers.append(peak)
    return _ACTIVE_SESSION.sine_peak_markers


@app.delete("/api/psychoacoustic/peaks/{index}")
def api_delete_peak(index: int) -> list[SineSweepPeakMarker]:
    if 0 <= index < len(_ACTIVE_SESSION.sine_peak_markers):
        _ACTIVE_SESSION.sine_peak_markers.pop(index)
    return _ACTIVE_SESSION.sine_peak_markers


@app.post("/api/calibrate")
def api_calibrate():
    try:
        return run_calibration(_ACTIVE_SESSION)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/export/{fmt}")
def api_export(fmt: Literal["apo", "easyeffects", "camilladsp", "fir", "csv"]):
    try:
        result = run_calibration(_ACTIVE_SESSION)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    base = _ACTIVE_SESSION.session_name or "variations_ciem"
    if fmt == "apo":
        return PlainTextResponse(
            export_equalizer_apo(result, title=base),
            headers={"Content-Disposition": f'attachment; filename="{base}_equalizer_apo.txt"'},
        )
    if fmt == "easyeffects":
        return Response(
            content=export_easyeffects_json(result),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{base}_easyeffects.json"'},
        )
    if fmt == "camilladsp":
        return PlainTextResponse(
            export_camilladsp_yaml(result),
            headers={"Content-Disposition": f'attachment; filename="{base}_camilladsp.yml"'},
        )
    if fmt == "fir":
        wav_bytes = export_min_phase_fir_wav_bytes(result)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"Content-Disposition": f'attachment; filename="{base}_minphase_48k.wav"'},
        )
    return PlainTextResponse(
        export_csv_table(result),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{base}_calibration_data.csv"'},
    )


@app.get("/api/anchor-eq/{device_key}")
def api_anchor_eq(device_key: str, fmt: Literal["apo", "easyeffects"] = "apo"):
    try:
        title, result = generate_anchor_eq(device_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if fmt == "easyeffects":
        return Response(
            content=export_easyeffects_json(result),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="anchor_{device_key}_easyeffects.json"'},
        )
    return PlainTextResponse(
        export_equalizer_apo(result, title=title),
        headers={"Content-Disposition": f'attachment; filename="anchor_{device_key}_equalizer_apo.txt"'},
    )
