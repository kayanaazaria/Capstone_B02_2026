# Testing & Validation Workflow — Extraction → Preprocessing → Feature Selection

The full path from flashing hardware to having a defensible shortlist ready for the real 1D-CNN+GRU model. Follow this in order — each phase exists specifically to catch a class of problem before it's expensive to find.

---

## What changed since the original version of this doc — read this first

Two real pipeline changes happened since this workflow was first written, both driven by the same root cause: **the original functions couldn't run on the OPi's live stream at all**, only offline on a complete pre-recorded trial. Both are now fixed to work identically in training and in eventual live deployment.

| | Before | Now | Why |
|---|---|---|---|
| **Butterworth filter** | `filtfilt` (zero-phase, needs the *entire* signal in both directions) | `sosfilt` (causal, only ever looks backward) | `filtfilt` literally cannot produce output until it has the whole segment — impossible on a live stream that's still arriving |
| **DC removal** | Whole-trial mean subtraction (needs the *entire* trial before computing anything) | Causal EMA high-pass (`τ=3.0s`, warm-started from the first ~0.5s) | Same problem — a live stream doesn't know its own future mean |

**Consequences for your checklist:**
- Any `processed/<version>/` output generated **before** this change is now stale — the actual numeric values changed. Re-run `preprocess_pipeline_v1.py` on anything you plan to trust going forward.
- `DC removal: max residual mean` is **no longer forced to ~0** by construction the way the old mean-subtraction was. Small-but-nonzero (we saw ~2–4 on test data) is now the expected healthy range, not a red flag — see Phase 3's updated checklist below.
- A new failure mode exists that didn't before: a **cold-start ramp artifact** at the start of each trial, if the EMA baseline hadn't converged yet. The warm-start (using each trial's first ~0.5s as the initial baseline) is meant to prevent this — worth specifically checking for on real data, not just trusting it worked because it worked on synthetic data.
- `quick_check.py` was intentionally removed. Preprocessing and feature
  representations are now evaluated directly with the CNN–GRU through
  `preprocessing/run_comparison.py`, using manual `y_binary` labels and
  trial-grouped folds.
- The paired 10/15/20 Hz experiment selected a **10 Hz causal fourth-order
  Butterworth cutoff** on 2026-10-08. New preprocessing and live inference
  must use 10 Hz; the 15 and 20 Hz outputs remain comparison evidence.

---

## Phase 0 — Before touching real hardware

- [ ] Firmware log level for `csi_recv` set to suppress `compensate_gain`/`agc_gain`/`fft_gain` info logs (prevents interleaved-log corruption of `CSI_DATA` lines)
- [ ] Confirm your channel bandwidth (20MHz) still produces exactly **128 raw ints per line → 64 subcarrier pairs**, with null indices at `{0,1,2,3,32,61,62,63}`:
  ```python
  vals = [int(x) for x in bracket.strip('[]').split(',')]
  assert len(vals) == 128
  im, re = vals[0::2], vals[1::2]
  zero_idx = [i for i in range(64) if im[i]==0 and re[i]==0]
  assert zero_idx == [0,1,2,3,32,61,62,63]
  ```
  Run this on one real captured line if firmware config ever changes — a different count/pattern means your parser's assumptions no longer hold.

---

## Phase 1 — Mechanism check, no hardware needed

Validates the *code*, not real signal quality — catches bugs cheaply before they cost you a real collection session.

- [ ] Run `csi_logger_headless.py` in `--replay-file` mode against a synthetic log (or a saved real one) — confirm health-check counters (`ok`/`bad`/`seq_gaps`) match what you expect from the input
- [ ] Confirm clean shutdown both ways: `Ctrl+C` mid-session, and pressing `Q` — check the continuous CSV has all frames flushed (no data lost), and (on non-Windows) your terminal isn't left in cbreak mode afterward
- [ ] Generate a handful of synthetic per-trial CSVs matching the real per-trial schema (`seq, timestamp_us, rssi, sc_000...sc_055`)
- [ ] Run `preprocess_pipeline_v1.py --verbose` against them — confirm no `[ERROR]`s, shape assertion passes, `windows.npz` and `shared_filtered/filtered_windows.npz` both get written
- [ ] Apply manual annotations to produce
  `<out>/manual_labels/filtered_windows.npz`, then run
  `python preprocessing/run_comparison.py --data <out>/manual_labels/filtered_windows.npz --check-only`.
  For a training-path smoke test, use two methods, two folds, one seed, and
  one epoch; the resulting metrics are mechanically useful only.

**Gate:** don't proceed to real data collection until this phase is clean. Any bug here is far cheaper to fix now than after a real session.

---

## Phase 2 — Pilot data collection (~45 trials)

- [ ] Collect **~5 trials per class** across all 9 classes (`walk, bend, squat, sit, static, fall_forward, fall_backward, fall_sideways, fall_sitting`) using the cue-based protocol (fixed "go" at t=1.00s, 4.0s total capture)
- [ ] Use the real logger (`--port`, not replay) — laptop first, unless OPi extraction has already been separately validated

**Purpose:** validate the *whole real chain* end-to-end on real signal — not to produce a trustworthy result yet.

---

## Phase 3 — Pilot: visual + pipeline check

- [ ] Run `preprocess_pipeline_v1.py --verbose` on the pilot dataset
  - [ ] No `[ERROR]`s (or if any, exactly one bad file named — not a cascade)
  - [ ] `interp: identity_err` stays small and stable across trials — **check `fs_hz` first**: if it's near your expected ~90–100Hz, treat `identity_err` warnings as advisory noise-floor chatter, not a hard failure; only a grossly wrong `fs_hz` (off by an order of magnitude) is real evidence of a timestamp/axis bug
  - [ ] `DC removal: max residual mean` is **small, not exactly ~0** — this is expected now (EMA high-pass, not exact mean subtraction). A large or wildly inconsistent value across trials is worth a visual check; a modest nonzero value is not itself a problem
  - [ ] `filter: energy X -> Y` shows Y < X for every trial (no `[WARN]`s about energy increasing) — unaffected by the causal switch, still a valid check
  - [ ] `windowing: N windows` ≈ 11 per trial (given current 4.0s/1.5s/0.25s config)
- [ ] Run `inspect_trial.py` on **at least one trial per class** — panel 3 ("After DC removal") specifically needs a fresh look now:
  - [ ] Interpolated line (panel 2) sits on top of real sample points
  - [ ] Panel 3 oscillates around zero **for the whole trial duration**, not just near the start — a slow drift or slope anywhere is the cold-start artifact the warm-start is meant to prevent; if you see one, `τ_sec` or the warm-start window may need adjusting
  - [ ] A `fall_*` trial's transient is clearly visible in the raw panel and **still visible with comparable magnitude** in panels 3–4 (not smoothed away, not attenuated relative to what you'd expect from the raw peak) — a significantly flattened transient means the EMA's `τ` is too short and is chasing/canceling the fall itself
  - [ ] A `static` trial shows no transient and no drift, for contrast

**Gate:** if either check fails, fix the underlying issue before proceeding — don't let a structurally broken pipeline produce numbers you'll trust later.

---

## Phase 4 — Pilot: CNN–GRU mechanism check

- [ ] Apply manual interval labels to the pilot windows; confirm ambiguous
  windows are excluded and whole trials remain grouped.
- [ ] Run a reduced CNN–GRU smoke comparison, for example:
  `python preprocessing/run_comparison.py --data preprocessing/processed/pilot/manual_labels/filtered_windows.npz --methods all_56_channels pca --folds 2 --training-seeds 42 --epochs 1`.

**Explicitly do NOT treat any number from this phase as a real result.** This phase only proves the *mechanism* works — same reasoning as Phase 1, just now on real (if thin) signal instead of synthetic.

---

## Phase 5 — Real data collection

- [ ] Target **~135–160 trials total**: ~15/subtype × 4 fall types (~60) + ~15–20 × 5 ADL classes (~75–100)
- [ ] If time is short, prioritize the **merged** `fall` count over per-subtype balance — subtype breakdowns are secondary
- [ ] Spread across multiple sessions (per your calendar plan), not one marathon day — reduces risk of a single bad session tanking data quality across all classes
- [ ] Re-run a couple of Phase 3's `inspect_trial.py` spot-checks on the real dataset too — pilot data being clean doesn't guarantee every later session is

---

## Phase 6 — Ablation series (v1.1 → v1.5)

The Hampel experiment is closed and excluded. The Butterworth cutoff sweep is
complete, with 10 Hz selected. Continue later ablations from the 10 Hz
processed input and change only one preprocessing decision at a time.

For each version:

- [ ] Run `preprocess_pipeline_v1.py` with the remaining candidate change → `processed/v1_X/`
- [ ] Apply the same manual fall intervals and 0.5-second overlap rule to
  create `processed/v1_X/manual_labels/filtered_windows.npz`.
- [ ] Compare the candidate with the same CNN–GRU folds and training seeds.
  Keep the 56-channel representation fixed while testing filters so the
  preprocessing change is the only experimental variable.
- [ ] Compare accuracy, fall precision, fall recall, fall F1, confusion
  counts, and variation across folds. A small mean difference relative to
  fold variation is not a clear win.
- [ ] Log every version's result (even losing ones) — this becomes your Ch.4 ablation table

**Candidate for this series, not yet tested:** a causal Butterworth high-pass (via the same `sosfilt` machinery already in use) as an alternative to EMA for DC removal — theoretically sharper cutoff, unproven on real data yet. Worth adding as its own version if time allows, same discipline as any other ablation: test it, don't assume it's better.

**Gate:** if you're behind schedule, stop at whatever version you've reached and lock it — a working, finished pipeline on time beats a marginally-better one that's late (per your original plan's hard-stop rule).

---

## Phase 7 — Feature-selection bake-off, on real data

- [ ] Run
  `python preprocessing/run_comparison.py --data preprocessing/processed/<locked-version>/manual_labels/filtered_windows.npz`.
- [ ] This trains the all-56-channel baseline plus all six methods using the
  CNN–GRU, five paired outer folds, and three seeds by default.
- [ ] Review accuracy, fall precision, fall recall, fall F1, confusion counts,
  fold variation, model parameters, and selector/training time.
- [ ] Shortlist methods only when their CNN–GRU results and deployment costs
  justify replacing all 56 channels.

---

## Phase 8 — Lock the CNN–GRU representation

- [ ] Select the representation from the paired CNN–GRU comparison rather
  than from a proxy classifier.
- [ ] If a reduced method wins, refit its selector and StandardScaler on the
  final allowed training data and save both artifacts with the trained model.
- [ ] Keep a new, untouched final dataset for assessment because existing
  fixed test results already informed configuration choices.
- [ ] Run the sklearn ↔ manual-numpy equivalence check (`docs/interfaces.md` §5) before P1 wires the locked pipeline into OPi inference

---

## Phase 9 — Live/OPi streaming validation (forward-looking, not built yet)

This phase doesn't exist yet as working code — recording it now so the requirements aren't lost by the time P1 starts building it.

- [ ] **Filtering must run continuously across the whole session**, not restart cold every 0.25s window. Offline, each trial is filtered as one continuous 4.0s signal; if the OPi instead re-filters each fresh window buffer from scratch every cycle, you'd get a startup artifact in *every window* that never existed in training — a real train/inference mismatch even with matching filter math.
- [ ] **Windowing must be a separate operation from filtering** — the filter (and its persistent state, `zi`) runs on every incoming sample as it arrives; windowing just reads whatever's currently in the already-filtered ring buffer every stride interval, without touching the filter itself.
- [ ] **The warm-start problem only happens once**, at OPi power-on — not per-window, and arguably not even per-session the way offline per-trial processing simulates it. By the time real inference happens, the filter should have been running continuously for well over `τ_sec` already, so it's naturally in steady state, unlike the offline pipeline's artificial "one trial = one independent cold start" framing.
- [ ] **Throughput vs. decision-latency are different budgets** — confirm per-window preprocessing+inference clears comfortably under the 0.25s stride (the tight constraint); the "3 second to decide" requirement is much looser and should follow naturally if throughput is fine. This is what the Oct 6 latency check is actually validating.
- [ ] Re-run the sklearn ↔ manual-numpy equivalence check (Phase 8) against the **actual streaming implementation**, not just the offline-vs-numpy comparison — a subtly different windowing or filter-state bug could still slip through a check that only compares transform math in isolation.

---

## Quick reference — what each tool is checking for

| Tool | Catches |
|---|---|
| Replay mode / synthetic tests | Code bugs, before any real data is at risk |
| `--verbose` pipeline diagnostics | Structural bugs per-trial (bad interpolation, filter misconfiguration, energy increasing) |
| `inspect_trial.py` | Bugs a *number* wouldn't catch — smoothed-away transients, misaligned interpolation, cold-start drift, visually indistinguishable classes |
| `run_comparison.py --check-only` | Manual-label validity and paired trial-fold construction, without training |
| `run_comparison.py` | Direct CNN–GRU comparison of all 56 channels and the six feature methods using the same folds and seeds |
| Phase 8 | Locking and exporting the winning CNN–GRU representation and its fitted transforms |
| Phase 9 (future) | Whether the live OPi implementation actually matches what was validated offline, not just in theory |
