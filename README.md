# MUSE | Multimodal retrieval for long user histories

[Interactive project page](https://ambitionlszz.github.io/MUSE/) · [中文项目主页](https://ambitionlszz.github.io/MUSE/?lang=zh)

MUSE predicts clicks by searching up to **1,000 past behaviors** for the **50** most similar to a target item. Its multimodal retrieval works particularly well for items with zero training exposures, improving user-level ranking by **+0.00635 GAUC** over SIM-Hard.

This repository runs five click-through rate models on the full public TAOBAO-MM split, compares five long-history encoders, and traces the ranking gains back to item frequency and history length.

[Reproduction guide](docs/reproduction.md) · [Benchmark data](docs/results/) · [Training loop](muse_repro/run.py) · [Analysis](analysis/)

![MUSE minus SIM-Hard GAUC by item exposure and user history. The largest difference is on unseen items.](docs/figures/slices.png)

The unseen-item slice contains **602,761 test impressions**. Its GAUC rises from 0.58126 to 0.58761. MUSE leads in all four groups below 100 training exposures; SIM-Hard has a small edge in the two higher-frequency groups. For users with 500 to 999 prior behaviors, MUSE gains +0.00227 GAUC. [All 12 slices and their coverage](docs/results/slices.csv)

## Full-split benchmark

**76,015,123 training impressions. 22,979,465 test impressions.** Each method sees the same ordered data for one epoch at seed 42, with an effective batch size of 8,000. MUSE leads the five methods on all three ranking and prediction metrics.

| Method | GAUC ↑ | AUC ↑ | Log loss ↓ | Peak GPU memory |
|:---|---:|---:|---:|---:|
| DIN | 0.60800 | 0.63519 | 0.38559 | 13.44 GiB |
| DIEN | 0.59177 | 0.61982 | 0.38910 | 8.95 GiB |
| SIM-Hard | 0.61378 | 0.64060 | 0.38450 | 13.35 GiB |
| SIM-Soft | 0.61301 | 0.64225 | 0.38420 | 13.36 GiB |
| **MUSE** | **0.61486** | **0.64421** | **0.38378** | **13.45 GiB** |

The [DIEN implementation](muse_repro/dien.py) is a PyTorch adaptation. Both SIM variants use the same long-history encoder as MUSE, isolating the retrieval choice. MUSE completed the training epoch in **2.49 hours** and processed **12,894 test impressions/s** including data loading and evaluation. [Full-precision results and timings](docs/results/benchmark.csv)

**How GAUC is measured.** The [evaluator](muse_repro/metrics.py) gathers each user's predictions across the entire test split, awards half credit for ties and weights each eligible user by impression count. It keeps batch-local GAUC separate. Across 1,000 paired user bootstrap samples, the MUSE gain over SIM-Hard is **+0.00109** with a 95% interval of **[+0.00089, +0.00128]** for these fixed predictions. [Paired comparisons](docs/results/paired.json)

## What matters after retrieval?

The [retriever](muse_repro/model.py) uses frozen int8 item representations learned through semantic-aware contrastive learning. The long-history encoder then combines two signals:

- **SimTier** counts how many retrieved behaviors fall into each similarity range.
- **Semantic-aware target attention (SA-TA)** uses content similarity to guide attention over individual behaviors.

![Five long-history encoder variants. SimTier alone has the highest GAUC, while target attention plus SimTier has the highest AUC.](docs/figures/esu.png)

With retrieval and the short-history branch fixed, adding SimTier to standard target attention raises GAUC from **0.60796 to 0.61485**. SimTier alone scores 0.61504 GAUC, while target attention plus SimTier gives the best AUC at 0.64446. The [ablation code](muse_repro/ablation.py) makes each combination selectable. [Seed-42 measurements](docs/results/esu.csv)

## Run the benchmark

Start with the CPU checks and preview the experiment matrix. These commands use synthetic test inputs and require no dataset download.

```bash
git clone https://github.com/Ambitionlszz/MUSE.git
cd MUSE
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m muse_repro.multiseed --plan
```

For training, follow the [GPU and data instructions](docs/reproduction.md). The runner streams checksummed Parquet shards, accumulates gradients over eight microbatches, and includes the final partial batch. Checkpoints preserve both optimizers, the exact data cursor and random states so a run can resume at an update boundary.

The [experiment planner](muse_repro/multiseed.py) covers five encoder variants at seeds 42, 43 and 44. The [figure script](docs/figures/render.py) regenerates the plots from the included CSVs with Matplotlib.

## Credits

Built on [alimama-tech/MUSE](https://github.com/alimama-tech/MUSE/tree/85eea1587164cd24eb6223d3d0243aca955af980). This project adds a unified training and evaluation pipeline, DIEN, controlled encoder comparisons and paired user analysis. [Paper](https://arxiv.org/abs/2512.07216) · [TAOBAO-MM](https://huggingface.co/datasets/TaoBao-MM/Taobao-MM) · [Upstream license](vendor/MUSE/LICENSE)
