# Andon

[![CI](https://github.com/abtinmbm/andon/actions/workflows/ci.yml/badge.svg)](https://github.com/abtinmbm/andon/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

**An andon light that listens.** Andon learns what a healthy machine sounds like from recordings of normal running only, then turns a green / yellow / red light when the machine starts to sound wrong. It never needs a recording of a fault to train.

![Andon light replay: a fan runs normally for two minutes, then develops a fault and the light goes from green to red](docs/andon_demo.gif)

*Replay of one fan (machine `id_06`, development test clips, model seed 0, at 8x real time): about two minutes of normal running, then a fault. The yellow light partway through is a real warning that clears by itself without stopping the line. This machine was picked to show how the light works; typical rates are in the tables below.*

[Watch the real fan demo](https://abtinmbm.github.io/projects/andon/): a card over the intake turns the light red and the board stops the fan.

## At a glance

| | Result (evaluation set, scored once, mean ± std over 3 seeds) |
| --- | --- |
| **Detects faulty sound** | **92.13 ± 0.16 %** AUC over six machine types, against 79.70 ± 0.39 % for the DCASE 2020 autoencoder baseline |
| **Runs as a live andon light** | catches 65.57 ± 1.02 % of faults, turns red 10.57 ± 0.24 s after a fault starts, 5.53 ± 1.79 false alarms per hour |
| **Fits a microcontroller** | 98.7 KB as an int8 model, AUC change −0.04 ± 0.02 points; measured on the Pico 2, 10.82 ms of compute per 32 ms of audio, bit-exact with Python |
| **Stops a real fan by itself** | the Pico 2 cut power to the Sunon in **8/8 completed underspeed switches** in the [December 2 filmed run](#december-2-filmed-underspeed-run). The earlier formal run caught 2 of 10 planned underspeed trials. The formal H7 tests also recorded 10/10 stops with an intake card, 10/10 with blade tape (9.137 to 9.138 s from start to power cut), and 2.00 false stops per hour in normal running. [Formal board trials](results/h7_hardware.md) |
| **Reproducible** | two commands re-download the data and checkpoints and re-score the headline [to four decimals](#reproduce-the-headline-number) |

**Stage 1** builds and evaluates the detector on the public [DCASE 2020 Task 2](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds) factory-sound benchmark and plays it back as a live andon light. **Stage 2** runs a per-fan acoustic model on a Raspberry Pi Pico 2 that cuts power to a real fan when it hears a fault. This demonstrates the lean-manufacturing idea of *jidoka*, stopping the line when something goes wrong. [Project plan](PLAN.md)

## How it works

```mermaid
flowchart LR
    A["Machine sound<br/>10 s clips, 16 kHz"] --> B["Log-mel spectrogram<br/>128 bands, a frame every 32 ms"]
    B --> C["Machine-ID CNN<br/>about 98k weights"]
    C --> D["Anomaly score<br/>one 2 s window per second"]
    D --> E["Control limits<br/>mean + 2σ and + 3σ"]
    E --> F{"Andon light"}
    F -->|"score normal"| G["Green: keep running"]
    F -->|"2 windows over warning limit"| H["Yellow: warn"]
    F -->|"3 windows over control limit"| I["Red: stop<br/>(Stage 2: cut the fan)"]
```

1. **Features.** Each clip becomes a log-mel spectrogram: how loud each of 128 frequency bands is, every 32 ms.
2. **Model.** One small CNN per machine type learns to tell that type's individual machines apart (fan `id_00` from fan `id_02`, and so on), from normal recordings only. Training blends pairs of examples (mixup) so the classifier doesn't become overconfident.
3. **Score.** If the CNN can no longer recognise which machine it is hearing, something has changed. The score of a 2 s window is `-log p(correct machine ID)`; a faulty machine sounds unlike its normal self, so its own ID becomes less likely.
4. **Limits, set like an SPC control chart.** For each machine, half of its normal test clips set a warning limit (mean + 2σ of the window scores) and a control limit (mean + 3σ). The other half is the normal running the light is judged on.
5. **The light.** Yellow comes on after 2 windows in a row above the warning limit and goes off after 3 in a row below it, so a score hovering at the limit doesn't flicker. Red needs 3 windows in a row above the control limit and stays on until someone presses reset.

## Results

### Telling faulty sound from normal

![Evaluation AUC per machine type for the autoencoder baseline, the Gaussian mixture and the final CNN](docs/eval_auc.png)

AUC is the chance that a randomly picked faulty clip scores as more abnormal than a randomly picked normal one: 50 % is guessing, 100 % is perfect.

| Evaluation AUC (%) | Autoencoder (DCASE baseline) | Gaussian mixture per machine | **Machine-ID CNN (final)** |
| --- | ---: | ---: | ---: |
| ToyCar | 79.65 ± 1.17 | 92.63 ± 0.80 | 90.29 ± 0.27 |
| ToyConveyor | 88.31 ± 0.38 | 91.64 ± 0.19 | 80.38 ± 2.00 |
| fan | 86.10 ± 0.82 | 95.58 ± 0.22 | 94.47 ± 0.86 |
| pump | 84.51 ± 0.57 | 86.46 ± 0.95 | 94.73 ± 0.85 |
| slider | 81.73 ± 0.41 | 79.34 ± 0.24 | 98.25 ± 0.40 |
| valve | 57.93 ± 0.19 | 54.27 ± 0.26 | 94.64 ± 0.23 |
| **Mean of six types** | 79.70 ± 0.39 | 83.32 ± 0.27 | **92.13 ± 0.16** |

Evaluation set, scored once per model. Mean ± sample std over seeds 0, 1, 2; configs `phase3_baseline_eval`, `phase2_gmm_id` and `phase3_idcnn_mixup`. The chart is drawn from the same log by `andon.chart`. Full dev and eval tables, with pAUC: [results/phase3_comparison.md](results/phase3_comparison.md).

The CNN beats the autoencoder baseline on 5 of the 6 machine types and loses on ToyConveyor. A much simpler model, a Gaussian mixture on each clip's average spectrum, still beats it on ToyCar, ToyConveyor and fan; the CNN's lead comes from valve, slider and pump, where a 2 s window catches what an average spectrum smooths away.

<details>
<summary>Development set results (used for every choice)</summary>

The PyTorch reproduction of the DCASE 2020 autoencoder baseline scores 73.80 ± 0.14 mean dev AUC, against the published 73.51. The per-machine Gaussian mixture scores 83.25 ± 0.22, the plain machine-ID CNN 84.33 ± 0.67 and the final CNN with mixup 86.64 ± 0.57. Tables: [results/phase2_comparison.md](results/phase2_comparison.md), [results/phase3_comparison.md](results/phase3_comparison.md).

</details>

### The andon light on a continuous stream

The simulator streams test audio through the model window by window: 20 s of normal running, then a fault of 3 anomalous clips of the same machine (about 30 s).

| Config `phase5_andon`, mean of six types | Development test | Evaluation (scored once) |
| --- | --- | --- |
| False alarms per hour of normal audio | 4.49 ± 0.56 | 5.53 ± 1.79 |
| Faults caught before they end | 52.96 ± 0.99 % | 65.57 ± 1.02 % |
| Time from fault start to red, faults caught | 12.02 ± 0.32 s | 10.57 ± 0.24 s |

Mean ± std over model seeds 0, 1, 2. Per-type tables: [results/phase5_simulator.md](results/phase5_simulator.md). The limits of the model and of these numbers are in the [model card](docs/model_card.md).

### Small enough for a microcontroller

The Stage 2 budget is at most 256 KB of model and under 20 ms of compute for every 32 ms of audio. Stored as 8-bit integers (int8), the same trained CNN fits in memory with room to spare and scores almost the same:

| Machine-ID CNN | Float32 (PC) | Int8 (microcontroller) |
| --- | ---: | ---: |
| Model size | 383.0 KB | 98.7 KB |
| Estimated compute per 32 ms of audio | | 3.27 ms |
| Development AUC, mean of six types (%) | 86.64 ± 0.57 | 86.64 ± 0.60 |
| Evaluation AUC, mean of six types (%), scored once | 92.13 ± 0.16 | 92.08 ± 0.17 |

Configs `phase3_idcnn_mixup` and `phase4_idcnn_int8`, seeds 0, 1, 2. All three models, before and after int8: [results/phase4_mcu.md](results/phase4_mcu.md).

The compute figure is an estimate. Measured on the Pico 2, the C port gives the same int8 inputs and scores as Python, and one CNN score takes 299.68 ms against the estimated 98.32 ms, so the total is 10.82 ms per 32 ms frame on one core: under the 20 ms budget ([results/h5_bench_pico2.md](results/h5_bench_pico2.md)). The first C kernel was about three times slower and over budget; rewriting the convolution's inner loop brought it under (DECISIONS.md, 2026-11-10).

<details>
<summary>How the int8 model was made and checked</summary>

The int8 model is the trained float model converted without retraining, by a NumPy reference implementation (`andon/quant.py`). On eval it changes AUC by −0.04 ± 0.02 points: a small, consistent drop, smaller than the spread between seeds. Compute is estimated from the count of multiply-adds at 0.5 per clock cycle on the Pico 2's 150 MHz Cortex-M33; a full window score takes 98.32 ms and runs once a second, which is where the per-frame average comes from. The board's measurement is above.

`andon.export_c` writes the int8 model as C headers, with test vectors the C version must match bit for bit up to the last layer's integer sums (the float logits and scores within a small tolerance). CI runs the export on every push with a seeded synthetic model of the same shape.

</details>

### Cutting the fan (Stage 2, H1)

The Pico 2 switches a 5 V fan through a logic-level MOSFET (IRLZ44N, with a 1N4007 flyback diode); its pin only ever drives the MOSFET's gate. A serial `fan off` or a red andon light cuts the fan's power, and on red only the reset button restarts it. Measured on the board with `andon.fan_latency`, every log naming the firmware build it ran:

| Test | `fan off` trials | Gate drive (GP16) low after the command, median / max | PC round trip, median / max |
| --- | ---: | ---: | ---: |
| Full speed ([table](results/h1_fan_latency.md)) | 20 | 29 / 41 µs | 2.01 / 2.76 ms |
| 50 %, after the kick-start ([table](results/h1_fan_latency_50.md)) | 10 | 6 / 16 µs | 2.00 / 2.61 ms |
| 50 %, during the kick-start ([table](results/h1_fan_latency_kick.md)) | 10 | 20 / 39 µs | 2.46 / 3.35 ms |

The target was under 100 ms. Every trial passed, and each `fan off` followed a start that had powered the fan. The round trip runs from the PC writing the command to the Pico's reply arriving, so it includes USB both ways. Pressing the button to red cut the fan within the same millisecond, `fan on` was refused while red, and the reset restarted it ([raw log](results/h1_andon_red.txt)). "Off" means the fan has no power. The blades then coast to a stop over a few seconds. The fan is also off at boot, so a reset or a power blip never restarts the machine by itself.

### Listening to real fans (Stage 2, H3)

Three real 5 V fans (`id_00`, a Sunon; `id_01` and `id_02`, two identical ANVISION fans) were recorded through the board's microphone in three sessions on different days, in one room: two for development (`d1`, `d2`) and one held out (`d3`). Each session has, per fan, 30 min of normal running, a 3 min "control" take of normal running after the fan was taken off its mount and put back, and 3 min of each fault: **underspeed** (the drive switched on 85 % of the time) and **obstruction** (a card strip over part of the intake). The models train on normal audio from the other sessions only. The light's limits are set on the first 10 min of the tested session's normal running, as on the device, and the light is evaluated on the remaining audio.

| Held-out session `d3`, scored once | Gaussian mixture per fan (chosen on dev) | Sound level only (reference) |
| --- | ---: | ---: |
| AUC, every one of the 3 fans x 2 faults | 100.00 ± 0.00 | 100.00 |
| False reds per hour, normal running | 0.00 ± 0.00 | 0.00 |
| False reds per hour, after a remount without recalibrating | 15.53 ± 3.84 | 0.00 |
| Fault takes that turned the light red | 6 of 6 | 6 of 6 |
| Seconds to red, from the first fault clip played after normal running | 4.10 ± 0.00 | 4.10 |

**A plain sound-level meter catches these two faults as well as the model does.** Underspeed makes a fan quieter and the card makes it louder, both by much more than anything in normal running, so on `d3` the meter scores as well as the model, and after a remount it raises fewer false reds. That is reported as it came out. The dev check below shows the model also hears the shape of the sound, not only its loudness. 4.10 s is the light's own fastest red (three windows in a row over the limit), so the time to red measures the light's settings, not the model. It is timed from a splice of normal and fault recordings, not from a real fault starting: the first 30 s of underspeed (the fan still slowing) are not used, and the card is fitted with the fan off. The real switch-to-stop time is measured on the board below. Normal running in `d3` is about an hour over the three fans, so a single false red would read as about one per hour.

**Is the model only a loudness meter? (dev only.)** Two checks, neither touching `d3`:

- *Same volume.* Every test window is shifted to the fan's normal level before scoring, as if played back at the fan's normal volume. The features are in dB, so this removes the volume exactly and leaves only the shape of the spectrum, and the level meter can no longer tell anything apart. The same mixture, trained as before, still scores 100.00 ± 0.00 on every fan-and-fault cell of both dev folds (`h3_gmm_levelmatched`, seeds 0-2). So the faults can be heard without their loudness, and the model hears them that way. This does not show it would catch a fault that is quiet in real life. H7's unseen fault (below) is the test on a fault no model was chosen on.
- *The benchmark.* The same kind of meter, one per machine ID, on the DCASE dev set (`phase2_level_id`): 63.34 ± 0.00 % AUC on average (it has no randomness), against 83.25 ± 0.22 % for the per-ID mixture and 86.64 ± 0.57 % for the CNN. It is near chance on toy cars (50.98 %), toy conveyors (48.66 %) and valves (54.28 %), and does better on fans (77.05 %), pumps (73.74 %) and sliders (75.34 %), likely because some of their faults change the level (not tested).

Tables: [real fans](results/level_check_fans.md), [benchmark](results/level_check_dcase.md).

**On the device (H5).** The same mixture, the one scored on `d3`, runs in C on the Pico 2 in float32. Fed recorded audio of each fan, the board's scores match Python's to 2.51e-06 (relative), and the front end plus one score per window costs 1.684 ms per 32 ms frame, under the 20 ms budget. The three fans' mixtures take 402,480 B of flash ([bench](results/h5_gmm_bench_pico2.md)).

**Stopping the fan by itself (H6).** On the board, the detector fits its limits on each fan's first 10 minutes after a 5 s hold-off, then watches. Switched from 100 % to 85 % by a serial command, the board turned red on its scores and cut the fan's power 11.661 s (id_00), 3.471 s (id_01) and 3.461 s (id_02) later, with no command or button press in between. H6 measured one trial per fan. H7 measured repeated trials on the Sunon. id_00 was slower: its limits were wider (its first minutes of calibration scored high) and it slows gradually after the switch ([trials](results/h6_jidoka.md)).

**Measured on the board (H7).** Everything ran on `id_00` (the Sunon, H6's slowest stopper) with one fresh calibration per session, the 5 s hold-off, and nothing tuned before or after. Each figure is one run, so there is no seed spread; the times are mean ± sd over the trials.

| On the board, `id_00` | Result |
| --- | --- |
| False stops in an hour of normal running | 2 in 1.000 h watched (2.00 per hour) |
| Card over the intake, fitted with the fan off, 10 trials | 10 caught, 0 false stops; 9.137 s from `fan on` to the power cut |
| Tape on one blade (unseen fault), fitted once, 10 restarts | 10 caught (no normal stretch before the trials, so no false-stop count); 9.138 s |
| Underspeed (85 %), 10 planned trials | 2 caught, 1 false stop before the switch; 28.256 ± 27.511 s for the two caught |

The card and tape times include the 5 s hold-off and the kick-start, and every stop came on the third window over the limit, the light's fastest red. Offline, the model ranks every recorded underspeed clip above every normal one. In the original H7 series, most underspeed windows scored below even the warning limit. It was measured on the fan H6 stopped slowest (11.661 s). In H6 the two ANVISION fans stopped 3.471 s and 3.461 s after the same switch, with one trial per fan. [Formal board trials](results/h7_hardware.md) · [Experiment decisions](DECISIONS.md)

### December 2 filmed underspeed run

**The Pico 2 cut power to the Sunon after all eight completed switches from 100% to 85% duty (8/8).** The board tripped at full speed while the run was being ended during trial nine, before any ninth underspeed switch. Trial ten never started.

<details>
<summary>Serial log excerpt for the eight switches</summary>

Selected fields from `h7_video_underspeed.txt`. Each `fan speed 85` acknowledgement is followed by a score-triggered power cut. The gate pin reads low (`pin=0`) and duty drops to zero (`duty=0`).

| Trial | Switch acknowledgement | Detector power cut |
| ---: | --- | --- |
| 1 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |
| 2 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |
| 3 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |
| 4 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |
| 5 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |
| 6 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |
| 7 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |
| 8 | `cmd="fan speed 85" result=ok duty=85` | `pin=0 duty=0 trip=score` |

</details>

The earlier formal H7 series caught **2/10 planned trials**, with seven timeouts after the switch and one stop before the switch. Most of that session's calibration was unattended. Ambient noise could have affected the calibration, and the cause of the difference remains open. [Formal board trials](results/h7_hardware.md)

**A fault no model was chosen on (H7).** Imbalance was retired in H2 and never used for any choice; the only earlier score of a tape fault was the s1 pilot, which used a smaller piece; it led to adding the control takes, but no model or setting was chosen on it. A 5 × 7 mm piece of tape on one blade of `id_00`, then a control take after the tape came off and the fan was lifted and put back, recorded in a separate session (`d4`) and scored once (seeds 0-2). As recorded, the mixture scores 100.00 ± 0.00 AUC, and catches 100.00 ± 0.00 % of the tape's 2 s windows at 1 % false alarms (0.62 ± 0.00 % reached). At the control take's volume, it still separates every 10 s clip (100.00 ± 0.00 AUC), but catches only 1.23 ± 0.00 % of windows, because a few normal windows score higher than nearly all tape windows ([table](results/h7_unseen.md)).

The model was picked on the development sessions by a rule written into the configs before any run: the lowest AUC over the six fan-and-fault cells decides, and a tie within one point goes to the model that is cheapest on the device. A Gaussian mixture on each window's average spectrum and a version corrected for the mount both scored 100.00 there; the plain mixture is cheaper. The Stage 1 CNN scored 0.00 on two cells and was dropped ([dev tables](results/h3_dev.md), [held-out tables](results/h3_eval.md), [DECISIONS](DECISIONS.md)).

### Hardware dashboard replays

These shortened replays show the board's own scores, warning and stop limits, and light during two single-switch demonstrations. [Hardware footage](https://abtinmbm.github.io/projects/andon/)

![Sunon id_00 dashboard replay showing the score after the underspeed switch and the red stop light](docs/andon_dashboard_sunon.gif)

*id_00 (Sunon) — the board detects underspeed and cuts the fan's power.*

![ANVISION A id_01 dashboard replay showing the score after the underspeed switch and the red stop light](docs/andon_dashboard_anvision.gif)

*id_01 (ANVISION A) — the board detects underspeed and cuts the fan's power.*

## How it's evaluated

The numbers above are only worth something if the test was fair, so the project follows fixed rules:

- **Train on normal audio only.** The code fails loudly if an anomalous clip reaches a training set.
- **Choose on dev, report on eval.** Every model and tuning choice was made on the development test set. The evaluation set (other machines of the same types, whose normal training clips the models learn from, as in DCASE 2020) was scored once per final model and reported as it came out. Every scoring command refuses the evaluation set unless the config is marked `final: true`.
- **Three seeds, always.** Every trained model's figure is a mean ± sample std over seeds 0, 1, 2, never a single lucky run. The level meters have no randomness and the board trials are measured runs; both are labelled where they appear.
- **Baseline first.** The DCASE 2020 autoencoder baseline was reproduced (73.80 ± 0.14 dev AUC, published 73.51) before anything was changed.
- **Evaluation results are traceable.** Each logged run uses a YAML config and records one row per machine type and seed. The evaluation tables are generated from that log, and a test checks the README's reported figures against the results. [Configs](configs/) · [Results log](results/results_log.csv) · [Experiment decisions](DECISIONS.md)

## What didn't work

- **The benchmark light misses faults and false-alarms.** In continuous replay it caught 65.57 ? 1.02 % of faults and raised 5.53 ? 1.79 false alarms per hour. ToyConveyor was the weakest held-out CNN result, at 80.38 ? 2.00 % AUC against 88.31 ? 0.38 % for the baseline.
- **The benchmark CNN did not transfer to the real fans.** It reached 0.00 dev AUC on `id_02` obstruction and `id_00` underspeed. The fan detector uses a per-fan Gaussian mixture.
- **Live underspeed stops varied between runs.** The offline recordings start at 85 % duty after settling. The live trials switched duty mid-run. The normal-running soak recorded 2.00 false stops per hour. [Filmed run and formal comparison](#december-2-filmed-underspeed-run) · [Formal board trials](results/h7_hardware.md)
- **The unseen tape fault was harder at matched volume.** Clip AUC stayed 100.00 ? 0.00, while detection fell to 1.23 ? 0.00 % of windows at the 1 % false-alarm target. [Unseen-fault results](results/h7_unseen.md)
- **A remount can trigger false stops.** Moving the fan changes how it sounds. Recalibrate after remounting the fan. [Held-out fan results](results/h3_eval.md)
- **Int8 inputs can clip on faults.** The input range is fitted on normal audio. In the real-fan development set, the underspeed clips accounted for all observed clipping, up to 0.31 ? 0.10 % of the CNN's inputs. [Experiment decisions](DECISIONS.md)

## Reproduce the headline number

Requires [uv](https://docs.astral.sh/uv/) and about 5 GB of free disk (2.3 GB of evaluation audio, 1.2 GB of cached features, and the Python environment). After cloning:

```
uv sync
uv run python -m andon.reproduce
```

This downloads the evaluation test clips and labels from Zenodo (MD5-checked) and the 18 trained CNN checkpoints from this repository's [`checkpoints-v1` release](https://github.com/abtinmbm/andon/releases/tag/checkpoints-v1) (SHA-256-checked), scores the evaluation set, and checks every machine type and seed against its row in the results log. It ends with:

```
Eval AUC, mean of 6 machine types, seeds 0, 1, 2: 92.13 +/- 0.16 % (logged: 92.13 +/- 0.16 %)
Largest difference from the log: 0.0000 (tolerance 0.0005). Reproduced.
```

It adds nothing to the results log: the evaluation set is scored once per model, and this re-checks that run. `--train` retrains missing checkpoints instead of downloading them. That needs the full development and additional training sets (about 15 GB of audio) and many hours on a CPU, and CPU training is not guaranteed to give bit-identical weights on another machine, so a retrained run can land outside the tolerance and report "NOT reproduced".

## Run the dashboards

```sh
uv run --group dashboard streamlit run dashboard/app.py
uv run --group dashboard streamlit run dashboard/live.py
```

The first command replays recorded audio and scores. The second shows the board's scores, limits, and light from a hardware capture. For the experiment sequence and hardware recording setup, see the [project plan](PLAN.md) and [recording protocol](docs/recording_protocol.md).

## Data and licence

DCASE 2020 Task 2 data, built from ToyADMOS and MIMII, licensed CC BY-NC-SA 4.0: the development dataset (https://zenodo.org/records/3678171), the additional training dataset (https://zenodo.org/records/3727685) and the evaluation dataset (https://zenodo.org/records/3841772), with the evaluation ground truth (https://zenodo.org/records/3951620).

Code: MIT. The released checkpoints are trained on that data and are shared under the same CC BY-NC-SA 4.0 licence.
