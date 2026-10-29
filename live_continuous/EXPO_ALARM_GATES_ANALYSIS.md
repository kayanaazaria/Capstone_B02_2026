# Expo alarm-gate analysis

## Bottom line

Do not put the current single-window `probability >= threshold` rule on the
buzzer for the booth.  It is an intentionally simple baseline, not an event
detector.  The fastest credible improvement is to leave the locked V1 signal
preprocessing and trained model untouched, then add and tune a small,
stateful **event gate** around its per-window scores using recorded continuous
sessions.

For the expo, separate these two outputs:

1. **Candidate on the local UI.** Show the time, score trace, and `checking`
   state.  This preserves useful evidence when a person remains still after a
   real fall.
2. **Confirmed fall / buzzer.** Fire only after the candidate passes the
   selected temporal and post-event gates.  Latch this one incident until an
   operator acknowledges it; do not repeatedly buzz while the person is lying
   still.

This makes a few seconds of confirmation latency acceptable and avoids
claiming that a noisy 250-ms-stride score is a fall by itself.

## Evidence from the supplied continuous session

Session: `office_room/2026-10-26_person_fr_continuous_02`, 532.49 seconds,
eight manually marked falls.

| Existing reconstructed rule | Event recall | False alarms | False alarms / non-fall hour |
| --- | ---: | ---: | ---: |
| score >= 0.50, 4-s cooldown, 2-s allowed delay | 1/8 (12.5%) | 62 | 426.1 |
| score >= 0.85, 4-s cooldown, 2-s allowed delay | 1/8 (12.5%) | 47 | 323.0 |

Every window passed the current packet-quality rule (zero blocked windows).
Therefore packet rate/gap gating cannot explain or fix these false alarms in
this recording.  Raising only the threshold helps little and retains the same
one detected event.  The manual annotations also show alarms/high-score
periods around normal walking, bending, squat/stand, and getting up.  Treat
the apparent Fresnel-zone walk-through effect as a repeatable hard-negative
scenario to measure, not yet as a confirmed physical explanation.

The current alarm implementation in `run_live_esp.py` and
`live_continuous/run.py` fires when **one** valid 1.5-s window crosses the
threshold, subject only to a 4-s cooldown.  A cooldown suppresses repeated
notifications *after* a false alarm; it does not decide whether the first
alarm was a fall.

## Recommended fastest path: an event state machine

Use the existing 0.25-s window stream.  Do not change the locked feature
pipeline or retrain before this gate has been measured.

```text
normal
  -> candidate: score evidence persists in a short trailing score window
  -> confirm: post-candidate behaviour is compatible with a fall / immobility
  -> latched incident: UI + one buzzer, until acknowledge/reset
candidate -> normal: evidence expires or is inconsistent
```

The exact numbers below are **candidate configurations to replay**, not
production values to assume.

### Gate A — score persistence (required)

Replace a single threshold crossing with a trailing evidence rule, for example
test each of these:

- `2 of the last 3` scores >= high threshold (0.50 s evidence span);
- `3 of the last 5` scores >= high threshold (1.00 s span);
- mean of the last 3 or 5 scores >= a separately tuned threshold.

Keep a high threshold sweep (for example 0.50 to 0.95) for each rule.  Score
counting is preferable to adding a new learned smoother because it is
transparent, cheap on the Orange Pi, and easy to replay exactly.  It will only
help if walk spikes are shorter/less persistent than falls; the replay must
verify that assumption.

### Gate B — post-event confirmation (the most promising walk rejection)

When Gate A opens a candidate, wait a bounded confirmation period and measure
the next 1–3 seconds of CSI residual motion.  A pragmatic hypothesis is:

`impact-like score burst` **then** `relatively low residual motion / stillness`

is more fall-like than continuous walking through the Fresnel zone.

Implement this only as a separate, hand-engineered gate whose values are tuned
on development recordings.  A simple candidate statistic is the robust median
across channels of absolute first difference (or window variance) after the
candidate, compared with the same statistic during known walking.  Do not
pretend the model probability itself proves stillness.  Require a minimum
post-candidate observation duration; if the person gets up and walks away
immediately, either reject the candidate or label it `unconfirmed` on the UI.

This gate trades immediate notification for an honest 3–6 s response target.
That is a better booth trade than an audible alarm for ordinary walking.  It
also naturally supports the useful case where the person remains still after a
fall.

### Gate C — incident latching, acknowledgement, and re-arm

After confirmation, create one incident and latch it in the UI.  Sound the
buzzer once (or a short bounded pattern), then require an operator
acknowledgement before another incident can buzz.  This is different from the
current 4-s cooldown and prevents the post-fall still period from producing a
series of alarms.

Use a visible `candidate`, `confirmed`, `acknowledged`, and `sensor/quality
blocked` status plus a short score history.  This is appropriate for a
supervised capstone demonstration; it must not be presented as an unattended
emergency response system.

## Critical measurement corrections before tuning

### 1. Do not retain the 2-s detection cap as a model-quality verdict

Your windows are 1.5 seconds long and end every 0.25 seconds.  The score may
be causally available after the manually marked descent ends, and Gate B adds
intentional confirmation time.  For example, the supplied session's
103.38–104.56 s fall is first alarmed at 105.74 s in the 0.85 replay: 2.36 s
after fall start, but still inside the existing `fall end + 2 s` scoring
interval.  This illustrates why a cap measured only from fall start is not an
appropriate event definition for end-of-window inference.

For the expo, pre-register a practical event rule, e.g. "an incident is a hit
if confirmed from fall start through 6 seconds after fall end," and report
latency separately.  Keep the stricter 2-s number as a secondary metric, not
as the only correctness criterion.  Use the same rule for every model/gate
comparison.

### 2. Measure events, not correlated window accuracy

The supplied confusion matrices show many false-positive windows.  With 1.5-s
overlapping windows, those windows are correlated and cannot establish alarm
performance.  For every candidate gate report:

- fall-event recall (each marked fall at most once);
- first confirmed incident latency from fall start and fall end;
- false confirmed incidents per quality-passed non-fall hour;
- walk-specific false incidents and getting-up-specific false incidents;
- number/duration of UI candidates that never confirm;
- separately: quality-blocked time, packet rate, timestamp gaps, and RSSI.

Never silently remove troublesome walk, getting-up, or post-fall recordings.
They are the primary hard negatives for this decision problem.

### 3. Keep acquisition QC separate

The zero blocked windows in this session mean acquisition QC is operating as a
diagnostic rather than a classifier.  Continue to log packet rate, maximum
timestamp gap, sequence gaps, duplicate/non-increasing timestamps, malformed
values, NaN/Inf, and RSSI.  These can block scoring only for objective data
quality reasons; they must not become a way to discard difficult movement.

## Minimal replay plan (one short work cycle)

1. Freeze a small **development** set of continuous sessions, including
   ordinary walk-throughs at the suspected Fresnel sweet spot, getting up,
   falls with 10–20 s of stillness, and each fall direction.  Keep at least one
   later session/person/room untouched as the final expo rehearsal test.
2. Add an offline event-gate replayer that consumes the existing prediction
   CSV; it must not regenerate or alter CSI.  Sweep threshold + `N of M` +
   confirmation-duration/motion thresholds and write one row per
   configuration.
3. Select one configuration on development data using a stated priority:
   first minimize walk false incidents, then maximize fall-event recall under a
   chosen latency limit.  Do not choose it using the held-out rehearsal.
4. Run the frozen configuration on the untouched rehearsal and report the
   event table, per-activity errors, and a full replay timeline.  If walk still
   produces confirmed incidents, constrain the booth movement path/antenna
   placement and explicitly demonstrate within that tested operating zone.
5. Only after this check, add the same deterministic state machine to the
   Orange Pi live runner and UI.  Preserve a CSV log of raw score, gate state,
   motion statistic, quality fields, candidate reason, and confirmation reason
   for every window.

## What not to spend the remaining time on first

- Do not repeatedly retrain or change the locked preprocessing solely because
  a threshold is unstable in continuous use.  The continuous data exposes an
  event-decision mismatch that can be measured and mitigated faster outside
  the CNN-GRU.
- Do not claim 0.85 is a solution: it reduces this session's reconstructed
  false alarms from 62 to 47 but leaves recall at 1/8.
- Do not rely on a longer cooldown.  It hides repeated alerts but still lets
  the first walking spike become an alarm.
- Do not automatically classify unusual CSI energy/amplitude as bad data.
  Natural falls and movement can both be unusual.

## If one small data/model change remains after gates

Collect and label more **continuous hard negatives** in the exact expo setup:
walk slowly/quickly through the sweet spot, approach/leave the fall location,
stand up after lying down, bend, squat, sit/stand, and normal stationary
periods.  Add them only to the training partition and retain trials as groups.
Then retrain/evaluate by trial with all learned transforms fitted on training
data only.  This is a second-phase remedy, not the fastest safe expo fix.
