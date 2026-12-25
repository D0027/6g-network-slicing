# Delta · AI-native 6G network slicing: a latency predictor and a resource allocator
[![Live demo](https://img.shields.io/badge/Live%20demo-open%20the%20app-2ee6c8?style=for-the-badge&logo=streamlit&logoColor=white)](https://6g-network-slicing-027.streamlit.app/)

A 6G cell has one block of spectrum and very different customers: a **remote-surgery** link that breaks if a packet is 10 ms late, an autonomous-driving link on a fast-fading channel, **VR** that needs 20 ms, a swarm of **IoT sensors** that report all at once every 30 seconds, and **video streaming** that can wait a second and a half. *Network slicing* splits the spectrum between them. Split it badly and the surgeon's video freezes. Over-protect the critical slice and the rest starve.

**Delta** is a digital twin of one cell, a model that predicts how late each slice's packets will be for *any* share of the carrier, a forecaster for the next second's traffic, and an exact optimiser that re-splits the spectrum every second. It comes with an animated Streamlit app.

![The carrier is cut into 50 units; each lane is a customer, thickness is its share, red dots missed the SLA](docs/delta-ai.png)

## What it found (30 unseen five-minute scenarios, same traffic for every allocator)

Weighted SLA penalty (lower is better) and the share of packets that missed their SLA per slice:

| Allocator | Penalty | Surgery late | VR late | Streaming late | IoT late | V2X late |
|---|---|---|---|---|---|---|
| Equal split | 2,474 | 23.48% | 62.7% | 1.6% | 0.0% | 11.0% |
| Best static split | 1,211 | 0.95% | 40.3% | 94.7% | 15.2% | 4.8% |
| Strict priority | 973 | 1.98% | 15.0% | 68.6% | 13.0% | 1.5% |
| Analytic M/G/1 + exact optimiser | 640 | 0.00% | 24.1% | 35.5% | 12.7% | 4.1% |
| Learned latency model, last second's load | 404 | 0.16% | 14.2% | 24.8% | 11.2% | 1.7% |
| **AI allocator** (forecast + learned latency + optimiser) | 310 | 0.17% | 12.9% | 19.9% | 1.6% | 1.8% |
| Oracle (sees the true outcome of each split) | 198 | 0.04% | 8.7% | 16.5% | 0.1% | 0.8% |

* **The AI allocator cuts the penalty by 52% against the best classical method** (the M/G/1 formula with the same exact optimiser), by 68% against strict priority, and is better in 28 of 30 scenarios against the classical method. On three fresh sets of scenarios the gain against the best baseline was 19%, 21% and 19%.
* **It needs less spectrum.** It matches what strict priority achieves with the *whole* carrier using 73% of it (27% saved), and 86% against the analytic method (14% saved).
* **The latency model is the main ingredient.** The learned model's error in the share of late packets is 1.4 pp, against 10.6 pp for the formula. Using it alone brings the penalty from 640 to 404; adding the forecaster takes it to 310.
* **The forecaster helps where structure exists.** Compared with repeating the last value: 20% smaller error overall, 32% when load jumps, 90% on the periodic IoT storms. During IoT storms 3.3% of packets are late with the AI allocator, against 29.8% for the analytic method.

![Scoreboard](docs/scoreboard.png)

### Where it is not better (read this before quoting the numbers)

* The oracle still has a 36% lower penalty than the AI allocator, so there is room left.
* On the surgery slice the analytic method is slightly safer (0.00% late against 0.17%): the AI trades a sliver of surgery risk for fewer VR, IoT and streaming misses.
* During VR flash crowds strict priority is better (21.7% late against 26.6%).
* Streaming gives way: about 20% of its packets are late with the AI allocator, because the penalty weights make it the cheapest slice to sacrifice.
* The penalty weights, the SLAs and the tight carrier (85%) are assumptions. They change the exact numbers; in a smaller trial run with different weights the ranking was the same.

![Where the AI allocator slips: it gives streaming almost nothing and its penalty is higher than the analytic method's](docs/delta-where-ai-slips.png)

## The app

```
pip install -r requirements.txt
streamlit run app.py
```

| Tab | What is in it |
|---|---|
| The delta | The animated cell: the carrier cut into 50 units, five lanes whose thickness is the share each customer gets, packets flowing and turning red when late. Compare two allocators on the same traffic, scrub five minutes, jump to a moment (IoT storm, VR flash crowd, surgery session start, where the AI slips). |
| Scoreboard | Penalty, per-slice misses, paired confidence intervals, stress tests, three unseen scenario sets |
| Latency lab | The latency predictor against the M/G/1 formula and other models, and a browser for true vs learned vs formula curves |
| Workbench | **Live twin.** Build one second of traffic, split the carrier yourself, and compare with equal, the rule of thumb and the best possible split |
| Storms | The forecaster, and who prepares for IoT storms, VR flash crowds and surgery sessions |
| Spectrum | Penalty against available spectrum, and what the saving is worth in megahertz |
| How it works | Pipeline, assumptions and limitations |

![Workbench](docs/workbench.png)

## How it works

1. **A digital twin of one cell.** 1 ms steps inside 1 s decision windows. Per slice: video frames at 30 and 90 fps with random phase, 4 Mbit chunks, 1 kHz haptics, Poisson sensor reports with synchronised storms, AR(1) fading, HARQ, FIFO queues that carry over. Random draws do not depend on the allocation, so every allocator sees identical traffic (common random numbers). A batch that cannot finish in time is counted as late the moment that becomes certain, so starving a slice cannot look free.
2. **Forecast the next second.** One gradient-boosting model per slice and signal predicts the change from the last reading (load, storm load, channel).
3. **Predict the lateness.** Two gradient-boosting models predict the share of late packets and the p99 delay for any share of the carrier, trained on counterfactual sweeps ("what would 10 other shares have done?") across carrier sizes. A monotone constraint or a monotone repair stops the optimiser from exploiting a curve that gets better when a slice gets less.
4. **Solve for the split.** An exact dynamic programme over 5 slices and 50 resource units minimises the weighted cost every second.
5. **Measure.** Hyper-parameters are tuned on validation scenarios only; results are from 30 unseen ones, with paired statistics, stress tests, unseen scenario sets and a spectrum sweep.

## Limitations

* **The traffic is simulated.** The value is the method, the baselines and the twin. Real operator traces are the next test.
* One cell, one carrier, slices independent given their share (no inter-slice interference), FIFO queues, no radio propagation model.
* The oracle is the best split on a 2%-granular grid for the coming second, not a global optimum.
* The model files in `artifacts/models` were trained with Kaggle's scikit-learn version and may not load on another. The app does not need them.

## Repository

```
app.py                      Streamlit app
src/
  twin/                     the digital twin (numba optional) and the scenario generator
  hero.py                   builds the animated cell from saved traces
  assets/delta.html         canvas, HUD and controls (plain JS, no libraries)
  lab.py                    the live workbench
  data.py charts.py theme.py widgets.py palette.py
artifacts/                  tables, traces of every allocator on all test scenarios, latency-curve examples, figures, models
notebooks/                  the Kaggle notebook that regenerates artifacts/ (about 25 min on a free CPU)
tests/                      twin checks, trace checks and a headless smoke test of the app
```

```
python tests/test_twin.py
python tests/test_app.py
```

## Deploy

**Streamlit Community Cloud** (free): push the folder to a public GitHub repository, choose **Create app** on share.streamlit.io, set the main file to `app.py`, deploy. No secrets, no GPU. `numba` is optional (`pip install numba` makes the Workbench faster; without it the twin runs in plain Python).

## License

MIT
