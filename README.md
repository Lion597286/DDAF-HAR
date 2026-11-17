# DDAF-HAR

Dynamic Device Availability-Aware Fusion for Human Activity Recognition.

Use Python 3.10 and an NVIDIA GPU. The commands below assume a Linux environment with the CUDA 11.8 toolkit and a compatible compiler for the Mamba extensions.

```sh
python -m pip install setuptools wheel packaging ninja
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 torch==2.1.1+cu118 torchvision==0.16.1+cu118
python -m pip install --no-build-isolation -r requirements.txt
```

Point `--data-root` to the existing preprocessed inputs. The expected subdirectories are `opp/opp_30_60`, `realworld/realworld_50_150`, and `realdisp/realdisp_50_150`. Each contains `sub_<index>_data.npy` with shape `(windows, time, devices × channels)` and `sub_<index>_label.npy` with zero-based class IDs.

```sh
python run.py --dataset opp --seed 43 --data-root ../dataset
```

Use seeds 42 through 46 for the five independent training runs. Each run prints test-set accuracy and Macro F1 as percentages. The first row gives the scores with all devices present. Each subsequent row averages the scores of all device subsets of that size. `run.train_model` returns the trained model in memory.

## Manuscript correspondence

| Section | Implementation |
| --- | --- |
| 3.1–3.2, Eqs. 3 and 5–11 | `masking.py`, `models/spatial_encoder.py`, `models/masked_attention.py`, `models/temporal_encoder.py` |
| 3.3, Eqs. 12–16 | `masking.py`, `models/pretraining.py`, `models/reconstruction_decoder.py`, `training/objectives.py` |
| 3.4, Eqs. 17–19 | `models/classifier.py`, `training/linear_probe.py`, `training/objectives.py` |
| 4.2, subject split and held-out evaluation by available-device count | `configs/`, `data.py`, `evaluation.py` |

Equation 9 uses ε = 10⁻⁸. The spatial encoder returns the gated sum in Eq. 10. The archived output normalization is applied at the temporal encoder input. The dataset-specific architecture and training settings unspecified in the manuscript follow the locally archived configuration. Masked pretraining selects encoders by validation temporal reconstruction MSE. The frozen linear probe selects the learning rate and training epoch by validation Macro F1.

