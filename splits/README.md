# Split manifests

The datasets are not redistributed. These files record which images were used,
so the exact evaluation set can be rebuilt from an official download.

| Dataset | train | test | test rule |
|---|---|---|---|
| CelebA-HQ 256x256 | 27,000 | 3,000 | lexicographic first 3,000 of the content-hash de-duplicated pool |
| AFHQ 256x256 | 14,630 | 1,500 | content-hash de-duplicated, 1,500 held out |

The split is duplicate-aware: images identical under a content hash (across the
original CelebA-HQ train and test folders) are kept on one side only, which is
what makes the held-out set leak-free at the identity level.

## Rebuilding the folders

```bash
DATA=/path/to/data          # exported as LDSC_DATA
# celeba
mkdir -p $DATA/splits/celeba_hq_256/{train,test}/data
while read f; do cp /path/to/celeba_hq_256/images/data/$f \
    $DATA/splits/celeba_hq_256/train/data/; done < celeba_hq_256_train.txt
while read f; do cp /path/to/celeba_hq_256/images/data/$f \
    $DATA/splits/celeba_hq_256/test/data/;  done < celeba_hq_256_test.txt
# afhq
mkdir -p $DATA/splits/afhq_256/{train,test}/data
while read f; do cp /path/to/afhq/$f $DATA/splits/afhq_256/train/data/; done < afhq_256_train.txt
while read f; do cp /path/to/afhq/$f $DATA/splits/afhq_256/test/data/;  done < afhq_256_test.txt
```

The file lists are `celeba_hq_256_{train,test}.txt` and
`afhq_256_{train,test}.txt`. The scripts read the folders with
`torchvision.datasets.ImageFolder`, so the inner directory must be named `data`
(one class folder).

## Evaluation subsets

* CelebA-HQ comparison (Tables II-VII, Figs. 3-4): first 200 files of
  `celeba_hq_256_test.txt` in the same sorted order ImageFolder produces.
* AFHQ rate sweep (Fig. 5): first 500 files of `afhq_256_test.txt`.
* AFHQ single-rate comparison: first 100 files.

Do not shuffle between passes: the paper's numbers are tied to these prefixes.
