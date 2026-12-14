# ComPipeline

Event identification for the ComPair experiment.

The pipeline reads one MEGAlib `.sim` or `.sim.gz` file, or every simulation file in a directory, and writes one `.etp` file per input. It uses a two-layer cascade:

1. **L1 background classification:** the ACD veto, optionally followed by a Random Forest or PCA lookup-table classifier.
2. **L2 signal classification:** a PointNet 2-class (Compton vs Pair) or 3-class (Compton vs Pair vs Photoelectric) model.


## Requirements

- MEGAlib, with `$MEGALIB` set
- PyTorch
- pandas
- scikit-learn
- skops
- tqdm
- ROOT Python bindings

## `EventType_pd.py`

```bash
python3 EventType_pd.py -i <input> -o <output_dir> -g <geometry> -m <model>
```

With no model option, `EventType_pd.py` selects a default checkpoint based on `--three-class`:

- Default 2-class: `./PointNetModels/test_torch_model_params_2c_nhits2.pth`
- 3-class: `./PointNetModels/test_torch_model_params_3c_nhits2.pth`

By default, L1 uses only the ACD veto. Supplying `-rf` or `-pca` enables a second L1 classifier. Passing only `--disable-onlyacd` defaults to the random forest classifier.

### Arguments

#### `-i / --input`

Path to one `.sim` or `.sim.gz` file, or to a directory containing such files. Directory inputs process every `*.sim` and `*.sim.gz` file in sorted order.

Default: `./mini_test.sim.gz`

#### `-o / --output-dir`

Directory for `.etp` files. The directory is created if necessary.

Default: `./output_etp`

When DataFrame output is enabled (the default), the combined result is also written to `etp_data.csv` in this directory.

#### `-g / --geometry`

Path to the MEGAlib `.geo.setup` file.

Default: `../../simuComPair/Geometry/ComPair_23/ComPair23.geo.setup`

#### `-m / --model`

Path to the PointNet weights checkpoint.

Default behavior: select `test_torch_model_params_3c_nhits2.pth` for `--three-class`; otherwise select `test_torch_model_params_2c_nhits2.pth`.

#### `--disable-onlyacd`

Disable the strict ACD-only L1 rule and enable the L1 background classifier. If neither `-rf` nor `-pca` is supplied, this falls back to the default Random Forest model:

`./RandomForest/vega_model.skops`

#### `-rf / --random-forest`

Path to a `.skops` Random Forest model. Supplying this option automatically disables the ACD-only veto.

Default: `None`

#### `-pca / --pca`

Path to a PCA/lookup-table input. Supplying this option automatically disables the ACD-only veto.

Default: `None`

`-rf/--random-forest` and `-pca/--pca` are mutually exclusive.

#### `--debug`

Enable MC-truth information and unusual-event logging. Debug mode adds the true/recorded process and extracted event features to each `.etp` entry and writes a per-input log named `<input_basename>_log.txt`.

Default: disabled

#### `-3c / --three-class`

Load the 3-class PointNet architecture and select the 3-class default checkpoint when `-m/--model` is omitted. The output labels are `CO`, `PA`, and `PH`.

Default: disabled (2-class PointNet)

#### `-perf / --perfect-classifier`

Replace L2 PointNet output with the first-interaction MC truth process. This is for idealized/perfect-classifier evaluations and does not run the normal L2 PointNet head.

MC processes are emitted as `COMP`, `PAIR`, or `PHOT` instead of the normal classifier labels `CO`, `PA`, or `PH`.

Default: disabled

#### `--etp-only`

Write only `.etp` output and skip creation of the combined pandas CSV/DataFrame. This avoids keeping all processed event rows in memory.

Default: disabled

## `.etp` output format

Normal mode:

```text
SE
ID <event_id>
ET <event_type>
TP <probability>
```

For non-signal L1 events, `ET` is the L1 label (`MU` or `UN`) and `TP` is the corresponding L1 probability.

Debug mode also includes:

```text
SE
ID <event_id>
IE <primary_energy_MeV>
MC <true_process_or_UNKNOWN>
ET <event_type>
TP <probability>
X <first_interaction_x>
Y <first_interaction_y>
Z <first_interaction_z>
NTR <tracker_hit_count>
NCA <calorimeter_hit_count>
```

Event types:

- `CO`: Compton
- `PA`: Pair Production
- `PH`: Photoelectric
- `MU`: ACD/background/muon
- `UN`: unresolved or unknown

## DataFrame output

Unless `--etp-only` is passed, `EventType_pd.py` writes `etp_data.csv` and returns a pandas DataFrame with these main columns:

- `id`
- `l1`, `l1_prob`
- `l2`, `l2_prob`

In debug mode, it additionally includes `file`, `mc_true`, `Ein`, `xpos`, `ypos`, `zpos`, `n_hits_tot`, `n_hits_tra`, `n_hits_cal`, `E_dep_tot`, `E_dep_tra`, and `E_dep_cal`.

## Examples

ACD-only L1 veto:

```bash
python3 EventType_pd.py \
    -i ./mini_test.sim \
    -o ./output_etp \
    -g ../../simuComPair/Geometry/ComPair_23/ComPair23.geo.setup \
    -m PointNetModels/test_torch_model_params_train_2C_nhits2.pth
```

Random Forest background classifier:

```bash
python3 EventType_pd.py \
    -i ./mini_test.sim \
    -o ./output_etp \
    -g ../../simuComPair/Geometry/ComPair_23/ComPair23.geo.setup \
    -rf RandomForest/vega_model.skops
```

PCA/lookup-table background classifier:

```bash
python3 EventType_pd.py \
    -i ./mini_test.sim \
    -o ./output_etp \
    -g ../../simuComPair/Geometry/ComPair_23/ComPair23.geo.setup \
    -pca ./pca_files
```

3-class classification:

```bash
python3 EventType_pd.py \
    -i ./mini_test.sim \
    -o ./output_etp \
    -g ../../simuComPair/Geometry/ComPair_23/ComPair23.geo.setup \
    -m PointNetModels/test_torch_model_params_3C_nhits2.pth \
    --three-class
```

Debug mode without DataFrame output:

```bash
python3 EventType_pd.py \
    -i ./mini_test.sim.gz \
    -o ./output_etp \
    -g ../../simuComPair/Geometry/ComPair_23/ComPair23.geo.setup \
    --debug --etp-only
```