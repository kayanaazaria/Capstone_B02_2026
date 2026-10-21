"""Evaluasi model all_rooms di SEMUA session continuous.

Untuk tiap session continuous (punya events.csv + satu CSV CSI):
  1. replay via live_continuous.run (model all_rooms seed 12345)
  2. score via live_continuous.score_events
Lalu kumpulkan jadi satu tabel: recall event, FA/jam, quality-blocked, dsb.

Jalankan dari ROOT repo:
    python ml_model/eval_continuous_allrooms.py
"""
import json
import subprocess
import sys
from pathlib import Path

import argparse

_parser = argparse.ArgumentParser(description="Evaluasi model di semua session continuous")
_parser.add_argument("--model", default="live_continuous/artifacts/all_rooms_noaug/seed_12345")
_parser.add_argument("--tag", default="allrooms_seed12345")
_args = _parser.parse_args()

MODEL = _args.model
TAG = _args.tag
ROOT = Path(".")
DATA = ROOT / "data_sessions"


def find_csi(session_dir: Path) -> Path | None:
    """CSV CSI = file *.csv yang namanya mengandung csi_live / realtime_record,
    bukan events / predictions / event_report."""
    cands = []
    for p in session_dir.glob("*.csv"):
        n = p.name.lower()
        if n.startswith("events") or "pred" in n or "event_report" in n:
            continue
        if "csi_live" in n or "realtime_record" in n or n == "csi.csv":
            cands.append(p)
    return cands[0] if cands else None


def run(cmd: list[str]) -> tuple[int, str]:
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)


def main() -> None:
    # Semua session continuous yang punya events.csv.
    sessions = sorted(
        e.parent for e in DATA.rglob("events.csv")
        if "continuous" in str(e.parent).lower()
    )
    print(f"Ditemukan {len(sessions)} session continuous dengan events.csv\n")

    rows = []
    for sdir in sessions:
        rel = sdir.relative_to(ROOT).as_posix()
        csi = find_csi(sdir)
        if csi is None:
            print(f"[SKIP] {rel}: tidak ada file CSI")
            rows.append({"session": rel, "status": "no_csi"})
            continue

        n_fall = sum(
            1 for ln in (sdir / "events.csv").read_text(encoding="utf-8").splitlines()
            if "fall" in ln.lower()
        )
        pred = sdir / f"pred_{TAG}.csv"
        rep = sdir / f"event_report_{TAG}.json"

        print(f"[RUN ] {rel}  (csi={csi.name}, fall_events={n_fall})")
        rc, out = run([sys.executable, "-m", "live_continuous.run",
                       "--replay", str(csi), "--model", MODEL,
                       "--output", str(pred)])
        if rc != 0:
            print(f"       replay GAGAL: {out.strip().splitlines()[-1] if out.strip() else rc}")
            rows.append({"session": rel, "status": "replay_failed"})
            continue

        rc, out = run([sys.executable, "-m", "live_continuous.score_events",
                       "--predictions", str(pred),
                       "--events", str(sdir / "events.csv"),
                       "--output", str(rep)])
        if rc != 0:
            print(f"       score GAGAL: {out.strip()[-200:]}")
            rows.append({"session": rel, "status": "score_failed"})
            continue

        r = json.loads(rep.read_text(encoding="utf-8"))
        rows.append({
            "session": rel,
            "status": "ok",
            "fall_events": r.get("fall_events"),
            "detected": r.get("detected_fall_events", r.get("event_recall")),
            "event_recall": r.get("event_recall"),
            "false_alarms": r.get("false_alarms"),
            "fa_per_hour": r.get("false_alarms_per_nonfall_hour"),
            "nonfall_hours": r.get("nonfall_hours"),
            "quality_blocked": r.get("quality_blocked_windows"),
            "scored_windows": r.get("scored_windows"),
        })

    # ---- tabel ringkas ----
    print("\n" + "=" * 100)
    print("RINGKASAN model all_rooms seed 12345 di session continuous")
    print("=" * 100)
    hdr = f"{'session':52s} {'fall':>4s} {'det':>4s} {'recall':>7s} {'FA':>4s} {'FA/jam':>8s} {'qblock':>7s}"
    print(hdr)
    tot_fall = tot_det = tot_fa = 0
    tot_nonfall_hours = 0.0
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    for r in ok_rows:
        rec = r["event_recall"]
        fah = r["fa_per_hour"]
        name = r["session"].replace("data_sessions/", "")
        print(f"{name[:52]:52s} {r['fall_events']:>4} {r['detected']:>4} "
              f"{(f'{rec:.2f}' if rec is not None else '-'):>7s} {r['false_alarms']:>4} "
              f"{(f'{fah:.0f}' if fah is not None else '-'):>8s} {r['quality_blocked']:>7}")
        tot_fall += r["fall_events"] or 0
        tot_det += r["detected"] or 0
        tot_fa += r["false_alarms"] or 0
        tot_nonfall_hours += r["nonfall_hours"] or 0.0

    print("-" * 100)
    agg_recall = tot_det / tot_fall if tot_fall else float("nan")
    agg_fa = tot_fa / tot_nonfall_hours if tot_nonfall_hours else float("nan")
    print(f"{'TOTAL':52s} {tot_fall:>4} {tot_det:>4} {agg_recall:>7.2f} {tot_fa:>4} "
          f"{agg_fa:>8.0f}")
    print(f"\nTotal jam non-fall teramati: {tot_nonfall_hours:.3f} jam "
          f"({tot_nonfall_hours*3600:.0f} detik)")
    print("Catatan: FA/jam agregat tetap sensitif terhadap durasi pendek & quality gate.")

    # simpan agregat
    out_json = ROOT / "ml_model" / "external_evaluations" / f"continuous_{TAG}_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "model": MODEL,
        "sessions": rows,
        "aggregate": {
            "fall_events": tot_fall, "detected": tot_det,
            "event_recall": agg_recall, "false_alarms": tot_fa,
            "nonfall_hours": tot_nonfall_hours, "fa_per_hour": agg_fa,
        },
    }, indent=2), encoding="utf-8")
    print(f"\nTersimpan: {out_json}")


if __name__ == "__main__":
    main()
