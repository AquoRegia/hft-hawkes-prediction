# Predicting short-term price direction with Hawkes processes

This Python project uses a bivariate Hawkes process to predict whether a stock’s microprice will move up, stay approximately the same, or move down over the next few ticks. It replays historical limit-order-book snapshots and fits the model while the replay is running.

In the recorded trial, the model achieved **76.6% accuracy** across 137,790 evaluated ticks. Always predicting `SAME` would have achieved **85.2%** on those ticks.

## Parallel predictor and estimator
The predictor and estimator run concurrently. A single-slot queue carries event histories from the predictor to the estimator. Shared memory carries fitted parameters back to the predictor.

## Predictor process

- **Computes the microprice.** At each tick, it weights the ask price by the bid quantity and the bid price by the ask quantity, then divides by the total quantity.
- **Detects price events.** A tick-to-tick microprice change above `0.01` is an up event. A change below `-0.01` is a down event.
- **Queues event histories.** On each new event, it sends a snapshot of up to 128 recent events, replacing an older pending snapshot when possible.
- **Classifies each tick.** Using the latest fitted parameters, it computes the down-to-up intensity ratio. A ratio above `2` predicts `DOWN`, below `0.5` predicts `UP`, and otherwise predicts `SAME`.

## Estimator process

- **Receives event histories.** It reads the snapshot from the queue and starts a parameter fit when the snapshot contains at least 33 events. The predictor continues replaying ticks during the fit.
- **Fits the Hawkes model.** It estimates ten parameters by maximum likelihood, using the previous accepted fit as the starting point when available.
- **Checks each fit.** It skips failed optimizations, nonfinite parameters, and fits that fail the branching-matrix stability check.
- **Publishes accepted parameters.** It writes the ten values to shared memory and increments a version counter so the predictor can detect the update.

The **evaluation label** uses a different threshold from event detection. At tick `t`, the script compares the average microprice over ticks `t−3` through `t` with the average over ticks `t+7` through `t+10`. A relative increase above `0.02%` is labeled `UP`, a decrease beyond `0.02%` is labeled `DOWN`, and values between those thresholds are labeled `SAME`.


## Running the replay

Install the Python dependencies from the repository directory:

```bash
python -m pip install numpy pandas scipy scikit-learn
```

Supply a single trading day of order-book snapshots in chronological order. To use your own data file, edit `DATA_FILE` in `hawkes_complete.py`. I unfortunately cannot provide the file due to contraints.

| Required CSV column | Meaning |
| --- | --- |
| `date` | Snapshot date and time |
| `bidpx`, `askpx` | Best bid and ask prices. The loader divides these values by 1,000. |
| `bidqty`, `askqty` | Quantities available at the best bid and ask |
| `volume` | Numeric volume field required by the loader |

The loader keeps snapshots from 10:00 through 18:00. Check the price scale before using data from another source, since it affects which changes cross the event threshold.

Enter a unique trial name when prompted. The script prints a confusion matrix and classification report at the end of the replay. During the run, it appends fitted parameters and sampled intensities to `params_<trial>.json` and `intensities_<trial>.json`, with one JSON record per line.

`SPEED_MULTIPLIER` in `run_predictor` controls the replay rate. Because the estimator runs concurrently, changing the replay speed changes how much time it has to fit parameters between ticks and can affect the results. This feature was added to simulate the latency that would be caused by doing actual parameter estimation either offline, or on device.
