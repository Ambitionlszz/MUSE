# Reproducing the experiments

Run from the repository root on Linux with Python 3.10. Use a fresh virtual
environment. The wrapper uses PyTorch, NumPy, PyArrow, requests and psutil;
pandas is needed for the upstream loader comparison. Versions are pinned in
[requirements.txt](../requirements.txt). The selected model, retrieval and
dataset sources in `vendor/MUSE` are unchanged from
[alimama-tech/MUSE](https://github.com/alimama-tech/MUSE/tree/85eea1587164cd24eb6223d3d0243aca955af980)
([Apache-2.0](../vendor/MUSE/LICENSE)).

## CPU checks

For training, replace the first line with a CUDA build of PyTorch 2.8.0
compatible with your driver. The tests use synthetic data and a loopback
HTTP server, not external datasets, weights or a GPU.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
python -m muse_repro.run --help
python -m muse_repro.multiseed --plan
```

## Data and GPU runs

Check the [Taobao-MM dataset terms](https://huggingface.co/datasets/TaoBao-MM/Taobao-MM)
before downloading. The downloader verifies the processed shards and p90 maps
against [dataset.lock.json](../configs/dataset.lock.json) in `data/taobao-mm/`.
Use one visible CUDA device with room for the full vocabulary, optimizer
states and lookup tables. Even smoke runs need these tables.

```bash
# Optional: about 5.45 GiB, feature maps and the first train/test shards.
python -m muse_repro.download --only bootstrap
CUDA_VISIBLE_DEVICES=0 python -m muse_repro.run --method muse --smoke

# Full data: about 68.3 GiB, plus substantial per-run checkpoint and output space.
python -m muse_repro.download
python -m muse_repro.download --verify-only
for method in muse din sim-hard sim-soft dien; do
    CUDA_VISIBLE_DEVICES=0 python -m muse_repro.run --method "$method" --seed 42 || break
done
```

DIEN requires the full download even for smoke: its auxiliary sampler builds
a catalog from positive training targets only. SIM variants use the MUSE
ESU. The fixed protocol in [base.json](../configs/base.json) processes
76,015,123 training rows once, in order, with micro-batches of 1,000 and
effective batches of 8,000 including the final partial update. Evaluation
covers 22,979,465 test rows. Numerical results can vary across GPU stacks.

Full runs write `runs/full/<name>/results.json`, predictions, a model and an
optimizer checkpoint. Rerun the same command to resume a trusted local
checkpoint or skip a finished run. Smoke outputs are separate under
`runs/smoke/` and do not save weights. Keep data, predictions and weights private.

## Long ESU and analysis

`python -m muse_repro.multiseed --plan` **prints** the 15 commands for five
long-ESU variants at seeds 42, 43 and 44. Execute them individually. The
complete seed-42 model reuses the main MUSE run. Example and summary:

```bash
CUDA_VISIBLE_DEVICES=0 python -m muse_repro.run --method muse --esu-variant ta_only --seed 43
python -m muse_repro.multiseed
```

The summary checks coverage, shared initialization and prediction alignment.
`runs/ablation_3seed.json` reports means and sample standard deviations only
for complete triples, with contrasts computed within seed first.

After all five main runs, execute these CPU steps in order with full data
and predictions present. They write local intermediates under `runs/analysis/`.

```bash
python -m analysis.validate
python -m analysis.bootstrap
python -m analysis.group_analysis
```

Validation recomputes AUC, log loss and impression-weighted global GAUC
(half credit for ties, users with both classes only). Strict-tie batch GAUC
is separate. The paired user bootstrap measures uncertainty conditional on
fixed predictions, not training seed variation. Exposure and history bins
are specified in [analysis_protocol.json](../configs/analysis_protocol.json).
