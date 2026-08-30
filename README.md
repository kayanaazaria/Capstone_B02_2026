# WiFi CSI Elderly Fall Detection — Capstone B-02

Device-free elderly fall detection using WiFi Channel State Information (CSI), extracted from a pair of NanoESP32-C6 modules (TX/RX) via ESP-IDF + esp-csi, preprocessed and classified in real time on an Orange Pi Zero LTS (512MB) using a 1D-CNN + single-layer GRU model.

- **Team:** Capstone B-02 (4 members)
- **Timeline:** Aug 26 – Oct 23, 2026 (system feature-freeze), 14-day buffer, **Expo: Nov 6–7, 2026**
- **Success metric:** Sensitivity/Recall as primary metric, FNR ≤ 30% (benchmarked against FallDeFi)

## Team roles

| Member | Role | Owns |
|---|---|---|
| **P1** | OPi setup & runtime, feature selection (3 methods) | `opi_deployment/`, `firmware/`, `preprocessing/feature_selection/p1_methods/` |
| **P2** | Data extraction, Preprocessing pipeline lead, feature selection (3 methods) | `csi_extraction/`, `preprocessing/` (overall), `preprocessing/feature_selection/p2_methods/` |
| **P3** | ML model (1D-CNN + GRU), public-dataset prototyping | `ml_model/` |
| **P4** | Electronics — breadboard, PCB, power switching (AC/battery) | `hardware/` |

See [`docs/interfaces.md`](docs/interfaces.md) for the exact data contracts between each stage — **read this before writing code that produces or consumes another stage's output.**

## Repo structure

```
fall-detection-capstone/
├── README.md                     # project overview, setup instructions, team roles
├── docs/
│   ├── interfaces.md              # <- critical: data contracts between stages (see below)
│   ├── meeting_notes/
│   └── thesis_refs/               # papers/citations shared across team
│
├── firmware/                      # ESP32-C6 TX/RX 
│   ├── esp-csi-tx/
│   ├── esp-csi-rx/
│   └── README.md                  # log level config, silencing interleaved logs, etc.
│
├── opi_deployment/                # OPi runtime (P1)
│   ├── setup/                     # flashing, OS image, dependency install scripts
│   ├── benchmarks/                # runtime/throughput test results, dated logs
│   └── README.md
│
├── csi_extraction/
│   ├── tests/
│   ├── csi_logger_headless.py
│   └── README.md
│
├── preprocessing/                 # pipeline (P2, joined by P1 on feature selection)
│   ├── pipeline/
│   │   ├── v1/
│   │   ├── v1_1/ ... v1_5/
│   │   └── locked/                 # final config once chosen
│   ├── feature_selection/
│   │   ├── common/                 # shared interface all 6 methods must implement
│   │   ├── p1_methods/             # P1's 3 methods
│   │   ├── p2_methods/             # P2's 3 methods
│   │   └── comparison_results/     # logged quick-check scores per method
│   ├── quick_check/                # logistic regression harness
│   └── README.md
│
├── ml_model/                      # model dev (P3, per your reassignment)
│   ├── public_dataset_experiments/ # slicing/windowing tests on public data
│   ├── model/                     # 1D-CNN + GRU architecture
│   ├── training/
│   └── README.md
│
├── hardware/                      # electronics (P4, per your reassignment)
│   ├── breadboard/                 # photos, wiring notes, iteration log
│   ├── pcb/
│   ├── power_switching/            # AC-adapter-to-battery switching notes/schematics
│   └── README.md
│
├── datasets/                      # likely gitignored - links to shared storage — raw CSI data is NOT committed here
├── scripts/                       # shared utilities (e.g. CSV schema validators)
└── .gitignore
```

## Getting started

1. Clone the repo and read `docs/interfaces.md` first — it defines every handoff point between team members.
2. Each subdirectory has its own `README.md` with setup instructions for that stage.
3. Raw datasets are **not** committed to git — see `datasets/README.md` for the shared storage link. Only small representative sample CSVs are committed for local testing.
4. Work on a branch named `p<n>-<short-topic>` (e.g. `p2-preprocessing-v1`), open a PR into `main`, and bring it up at the weekly sync before merging anything that changes a shared interface.

## Key project decisions (reference)

- 56 active subcarriers (amplitude only), from 64 complex subcarrier pairs (20MHz)
- Window: 1.5s, stride: 0.5s, interpolated to 150 samples per window
- Preprocessing order: interpolation → DC removal → Butterworth LPF (order 4, 15–20Hz) → windowing → feature selection/PCA → StandardScaler
- Model input shape: `[150, k]`
- Stateless-per-window GRU + external state machine (not stateful cross-window GRU)
- TFLite int8 quantized for OPi deployment
- IEEE 802.11n (WiFi 4) — WiFi 6 incompatible with ESP-NOW without risky firmware mods

## Status / milestones

- [ ] Aug 31 — Headless CSI logger tested
- [ ] Sep 15 — Extraction reliability + interpolation strategy finalized
- [ ] Sep 26 — Real data collection complete
- [ ] Sep 30 — Preprocessing pipeline locked (v1.x → final config)
- [ ] Oct 3 — Pipeline handed off to P3 for real-data model training
- [ ] Oct 6 — End-to-end latency check on OPi
- [ ] Oct 20 — Full system integration test
- [ ] Oct 23 — Feature freeze
- [ ] Nov 6 — Expo
