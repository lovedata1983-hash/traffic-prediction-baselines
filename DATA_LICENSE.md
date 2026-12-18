# Data provenance and licenses

The code in this repository is under the Apache License 2.0 (see `LICENSE`). The speed data is not part of this repository. `traffic_baselines.py` downloads it to `data/raw/` and checks the SHA-256 hash.

## What the files are

| File | Content | Origin |
|:--|:--|:--|
| `metr-la.h5` | Speeds in mph from 207 loop detectors on Los Angeles County freeways, every 5 minutes from March 1 to June 27, 2012 | Collected for [Jagadish et al., 2014](https://doi.org/10.1145/2611567), selected by the authors of [DCRNN](https://arxiv.org/abs/1707.01926) |
| `pems-bay.h5` | The same for 325 detectors in the San Francisco Bay Area, January 1 to June 30, 2017 | [Caltrans PeMS](https://pems.dot.ca.gov/), selected by the authors of DCRNN |

The DCRNN paper gives June 30, 2012 and May 31, 2017 as the last days. The files end on June 27, 2012 and June 30, 2017.

We download copies from the Hugging Face Hub ([METRLA](https://huggingface.co/datasets/jimmygao3218/METRLA), [PEMSBAY](https://huggingface.co/datasets/jimmygao3218/PEMSBAY)), pinned to one revision. On December 16, 2026 both were byte for byte the same as the files in the Google Drive folder that the [DCRNN repository](https://github.com/liyaguang/DCRNN) links to.

## What license applies

There is no single answer, so read this before commercial use:

- The DCRNN repository has an MIT license for its code. Its README states no separate license for the data.
- The Hub copies we use are labeled CC BY 4.0 by the person who uploaded them. [Another Hub copy](https://huggingface.co/datasets/witgaw/METR-LA) of the same data is labeled MIT.
- The conditions of use on the Caltrans PeMS site say that information on the site is in general in the public domain, unless otherwise indicated. That covers the source of PEMS-BAY.
- For METR-LA we found no license from the agencies that own the detectors.

An uploader's label cannot give more rights than the uploader has. For research, cite the DCRNN paper and Jagadish et al. For a product, get the data from its owner.

## What is in this repository

The tables in `results/` and the chart in `images/` hold error scores and counts that we computed. They hold no detector readings.
