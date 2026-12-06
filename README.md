# MODA: Discovering Functional Clusters in Relational Databases with Probabilistic Compatibility

Shiyuan Liu, Jianwei Wang, Xuemin Lin, Lu Qin, Wenjie Zhang, Ying Zhang

[arXiv](https://arxiv.org/abs/2612.04857) · [Full version with appendices](full_version/VLDB_27_MODA_Online_Full_Version.pdf) · [Quick start](#quick-start) · [Data](#data) · [Pipeline](#pipeline) · [Code](#code-navigation)

MODA partitions the tables of a relational schema into functional clusters and organizes the clusters into a tree of multi-granularity views.
*Table-to-Cluster Formation* infers a default partition under a probabilistic compatibility model, in which latent contextual roles jointly explain within-cluster semantic variation and outgoing foreign-key references.
*Cluster-to-Tree Organization* adaptively generates pairwise and multiway cluster combinations under the same objective and selects disjoint combinations by greedy weighted set packing.

<img alt="MODA framework" src="assets/framework.png" />

This repository is the research artifact accompanying the paper. It provides the method code, the table representations used in the paper, and the commands that reproduce the module-one results.

## Quick start

From the repository root (Python 3.11):

```bash
pip install -r requirements.txt
python -I audit/run_moda.py tpc_e 1
python -I audit/sum10.py --seeds 1
```

The first command runs Table-to-Cluster Formation on TPC-E with the run-1 representations bundled in `inputs/` (single CPU thread, under a minute). It writes the partition, objective, fitted parameters, ARI and AMI to `outputs/m1/tpc_e_s1.json`. The second command prints ARI and AMI against the reference partition.

## Data

The five benchmark schemas (TPC-E, Stack Exchange, AdventureWorks, MusicBrainz, Magento) and their reference partitions come from the Schuyler benchmark (Laskowski et al., PVLDB 2025); the data is available [here](https://my.hidrive.com/share/h88utg.uwd). GitLab is an additional open-source schema; its reference partition is derived from the feature categories documented by the GitLab developers.

`inputs/` contains everything modules one and two read, so the benchmark databases themselves are not needed to run them:

| Path | Contents |
|---|---|
| `inputs/Xft_s<run>/X_<db>.npy` | Fine-tuned table representations of each schema for the ten runs {1, 6, 9, 10, 11, 13, 14, 15, 42, 2024}; rows follow the table order in `inputs.json` |
| `inputs/inputs.json` | Per schema: table order and directed foreign-key table pairs |
| `inputs/labels_reference_only_for_eval.json` | Reference partitions, read only by evaluation code after inference |

## Pipeline

Run every command from the repository root.

**1. Table descriptions (optional, GPU).** Serve Qwen3-8B with an OpenAI-compatible endpoint (for example vLLM), set `LLM_BASE_URL` and `LLM_MODEL_ID`, then run `python -I representation/gen_descriptions.py [--db DB] [--seed RUN]`. Temperature 0.3, top-p 0.95, at most 300 new tokens, thinking disabled. Sampling is not bitwise reproducible.

**2. Table representations (optional, GPU).** `python -I representation/finetune.py [--desc DIR]` fine-tunes all-mpnet-base-v2 on foreign-key-guided triplets (Euclidean triplet loss, margin 0.5, 3 epochs, batch size 16, learning rate 2e-5, 10% warm-up). `python -I representation/export_inputs.py --x results/X` then rebuilds `inputs/`. Steps 1 and 2 need the schema metadata of each benchmark database under `data/<db>/schema.json`; the bundled `inputs/` already contain the representations used in the paper.

**3. Table-to-Cluster Formation (CPU).**

```bash
python -I audit/run_moda.py <db> <run>     # MODA (q = 3, kappa0 = 5)
python -I audit/sum10.py                   # mean ARI/AMI per schema and macro average over the ten runs
```

`<db>` is one of `tpc_e`, `stack_exchange`, `adventure_works`, `musicbrainz`, `magento`, `gitlab`. Optional settings: a third argument sets the role dimension q; `K0=<value>` sets kappa0; `OUT_DIR=<dir>` sets the output folder. Each run uses one CPU thread; GitLab (1,113 tables) takes the longest.

**4. Cluster-to-Tree Organization (CPU).** For a schema and run whose step-3 result exists:

```bash
python -I m2/export_state.py <db> <run>               # saves the default partition and fitted parameters
python -I m2/a2_role.py <db> <run>                    # MODA tree -> outputs/m2_trees/
python -I m2/eval_views.py                            # ARI, AMI and directed modularity of every intermediate view
python -I m2/structure.py                             # intermediate views, tree height, greedy/optimal packing ratio
```

The module-two evaluation scripts expect the five Schuyler schemas with runs 1, 6 and 42.

## Code navigation

| Path | Contents |
|---|---|
| [src/factorial_model.py](src/factorial_model.py) | Module-one model and search (`FactorialCtx`): cluster score, partition updates (merge, move, singleton split), parameter updates |
| [src/factorial_core.py](src/factorial_core.py), [src/factorial_evaluate.py](src/factorial_evaluate.py) | Variational role inference and the cluster score for a candidate cluster |
| [src/center_model.py](src/center_model.py), [src/basis_model.py](src/basis_model.py), [src/relative_model.py](src/relative_model.py) and the other files in `src/` | Base classes used by `FactorialCtx`: semantic model with integrated cluster center, role basis, relational term, search bookkeeping |
| [audit/run_moda.py](audit/run_moda.py) | Entry point of module one |
| [audit/cross_score.py](audit/cross_score.py) | Input loading (centering and principal-component projection) and partition utilities |
| [m2/a2_role.py](m2/a2_role.py) | Module two: adaptive candidate generation and greedy weighted set packing |
| [m2/eval_views.py](m2/eval_views.py), [m2/structure.py](m2/structure.py) | Functional-view evaluation and tree statistics |
| [representation/](representation/) | Description generation, triplet fine-tuning, export of `inputs/` |
| [full_version/](full_version/) | Online full version of the paper with appendices |

## Citation

```bibtex
@article{liu2026moda,
  title   = {Discovering Functional Clusters in Relational Databases with Probabilistic Compatibility},
  author  = {Liu, Shiyuan and Wang, Jianwei and Lin, Xuemin and Qin, Lu and Zhang, Wenjie and Zhang, Ying},
  journal = {arXiv preprint arXiv:2612.04857},
  year    = {2026}
}
```
