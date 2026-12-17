# TraceKernel and validation ensembles

Run from the BatteryLife root after the [usual installation and data setup](../README.md#quick-start).
The default command runs on CPU. It uses the original loader, split lists and life labels.

```sh
python evaluate_trace.py --dataset CALB
sh ./train_eval_scripts/TraceKernel.sh CALB
```

The first command evaluates the trace models. The second also fits the forests and ensembles.
You can replace `CALB` with `NAion`, `ZN-coin` or `MIX_large`. For data outside
`./dataset`, pass the dataset root as the second shell argument. It should contain the
processed cell folders, `Life labels` and the repository's `seen_unseen_labels` directory.

## Models

Each prediction estimates total lifetime in cycles. At cycle k, Trace-Kernel compares the first
k voltage, current and capacity curves with equally long training histories. It averages
training lifetimes with weights proportional to `exp(-distance / bandwidth)`. Distance is
the sum of squared differences divided by k. Bandwidth is 0.65 times the nearest distance,
with a floor of 1e-10. Trace-Nearest uses 0.03. Three controls use one channel each.

The forests use charge and discharge summaries, averages through k and changes from the first
cycle. ExtraTrees predicts lifetime directly. LogET, MedianET and WeightedMedianET aggregate
the same log-lifetime forest by geometric mean, median and inverse-lifetime weighted median.

## How weights are selected

- **Global** uses the same weights throughout the first 100 cycles.
- **Segmented** fits separate weights for cycles 1–10, 11–30 and 31–100.

Start with the model with the lowest validation MAPE. At each step transfer integer percentage
points between two models to reduce MAPE. Stop when no transfer improves the score.
Each mixture has at most five nonzero weights.

The script prints the weights before evaluating the test sets. Following the
[training tutorial](Model_training.md), **shared** weights minimize the mean validation
MAPE across the three splits for CALB, Na-ion and Zn-ion. A cell can occur in validation
in one split and in test in another. **Local** weights use only the validation cells of
the corresponding split. For MIX_large the split is fixed, so the script fits weights
on seed 2021 and reuses them for all three seeds.

## Evaluation

Each observed prefix counts once. The loader can emit 99 prefixes for a CALB cell.
MAPE and 15%-Acc are fractions. The report gives the mean and population standard deviation
over seeds 42, 2021 and 2024. The following test means use [processed v12](https://zenodo.org/records/21149533).
The [capacity processing](Version10_Update_Details.md) and [CALB life labels](Version11_Update_Details.md)
changed after the original benchmark.

| Model | CALB MAPE / 15%-Acc | Zn-ion MAPE / 15%-Acc | Na-ion MAPE / 15%-Acc |
| --- | --- | --- | --- |
| Trace-Kernel | 0.1220 / 0.6920 | 0.7865 / 0.1911 | 0.2774 / 0.3833 |
| Global-shared | 0.1320 / 0.7142 | 0.3074 / 0.4799 | 0.2887 / 0.2440 |
| Segmented-shared | 0.1111 / 0.7074 | 0.3156 / 0.4802 | 0.2841 / 0.2833 |
| Global-local | 0.1387 / 0.6926 | 0.3408 / 0.4575 | 0.2650 / 0.2607 |
| Segmented-local | 0.1324 / 0.6994 | 0.3452 / 0.4399 | 0.2625 / 0.3200 |

For example, the shared global weights on CALB were 76% ExtraTrees, 17% MedianET and
7% Current. The segmented ensemble reduced MAPE on CALB but also lowered 15%-Acc.
These estimates apply to the benchmark's eligible cells. Trace-Kernel cannot extrapolate
beyond the range of its training lifetimes.

```sh
python -m unittest discover -s tests
```
