"""Command-line interface for Headphone Fixer."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from .io_formats import export_easyeffects_json, export_equalizer_apo
from .pipeline import ANCHOR_DEVICE_MAP, build_synthetic_demo_session, generate_anchor_eq, run_calibration
from .sweep import list_audio_devices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="headphone-fixer",
        description="Acoustic substitution, psychoacoustic matching, and regularized EQ for custom IEMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch the local interactive web application.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)

    sub.add_parser("devices", help="List detected input/output audio devices.")

    sub.add_parser("demo", help="Run a synthetic CIEM reshell calibration benchmark and print PEQ.")

    p_anchor = sub.add_parser(
        "anchor-eq",
        help="Generate Perceptual Anchor EQ for Blessing 2, AKG Q701, or HiFiMAN HE400SE.",
    )
    p_anchor.add_argument("device", choices=list(ANCHOR_DEVICE_MAP.keys()))
    p_anchor.add_argument("--format", choices=["apo", "easyeffects"], default="apo")

    args = parser.parse_args(argv)

    if args.command == "serve":
        print(f"Starting Headphone Fixer UI at http://{args.host}:{args.port}")
        uvicorn.run("headphone_fixer.server:app", host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "devices":
        info = list_audio_devices()
        print(f"Backend: {info['backend']} (available={info['available']})")
        if info.get("note"):
            print(f"Note: {info['note']}")
        print("\nInputs (Microphone / UMC202HD):")
        for d in info["inputs"]:
            mark = " *" if d.get("is_default") else ""
            print(f"  [{d['id']}] {d['name']} ({d['channels']} ch, {d['sample_rate']} Hz){mark}")
        print("\nOutputs (Low-Z DAC / Dongle):")
        for d in info["outputs"]:
            mark = " *" if d.get("is_default") else ""
            print(f"  [{d['id']}] {d['name']} ({d['channels']} ch, {d['sample_rate']} Hz){mark}")
        return 0

    if args.command == "demo":
        session, _ = build_synthetic_demo_session()
        result = run_calibration(session)
        print(export_equalizer_apo(result, title="Synthetic Variations CIEM Demo"))
        print(f"Max slope: {result.max_slope_db_per_oct:.1f} dB/oct")
        print(f"Leaks rejected: {result.diagnostics.leak_rejected_count}")
        print(f"L/R max mismatch: {result.diagnostics.lr_max_diff_db_50_8k} dB")
        print(f"Depth break freq: {result.diagnostics.depth_break_freq_hz} Hz")
        print(f"Overlap max |z|: {result.overlap_max_abs_z}")
        return 0

    if args.command == "anchor-eq":
        title, res = generate_anchor_eq(args.device)
        if args.format == "easyeffects":
            print(export_easyeffects_json(res))
        else:
            print(export_equalizer_apo(res, title=title))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
