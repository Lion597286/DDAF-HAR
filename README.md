# DDAF-HAR

**Robust Human Activity Recognition with Multi-Node Wearable Inertial Sensors under Dynamic Device Availability**

DDAF-HAR (Dynamic Device Availability-Aware Fusion for Human Activity Recognition) recognizes activities from body-worn inertial sensors when the set of available devices changes. The spatial encoder incorporates device identity and availability, uses masked cross-device attention, and aggregates signals from available devices with learned gates. A bidirectional Mamba encoder models how the fused signal evolves over time.

Self-supervised pre-training reconstructs masked devices and time segments while aligning representations of complete and incomplete views. The pre-trained encoders are then frozen, and a linear head classifies activities using temporal mean, maximum, and standard-deviation pooling. The paper evaluates DDAF-HAR on OPPORTUNITY, RealWorld, and REALDISP across every non-empty device subset.

## Framework

![DDAF-HAR framework showing inertial inputs, missing-aware spatial fusion, masked pre-training, and linear classification](assets/ddaf-har-framework.png)

## Installation

Use Python 3.10 and an NVIDIA GPU. The commands below assume a Linux environment with the CUDA 11.8 toolkit and a compatible compiler for the Mamba extensions.

```sh
python -m pip install setuptools wheel packaging ninja
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 torch==2.1.1+cu118 torchvision==0.16.1+cu118
python -m pip install --no-build-isolation -r requirements.txt
```

## Training and evaluation

Point `--data-root` to the existing preprocessed inputs. The expected subdirectories are `opp/opp_30_60`, `realworld/realworld_50_150`, and `realdisp/realdisp_50_150`. Each contains `sub_<index>_data.npy` with shape `(windows, time, devices × channels)` and `sub_<index>_label.npy` with zero-based class IDs.

```sh
python run.py --dataset opp --seed 43 --data-root ../dataset
```

Use seeds 42 through 46 for the five independent training runs. Each run prints test-set accuracy and Macro F1 as percentages. The first row gives the scores with all devices present. Each subsequent row averages the scores of all device subsets of that size. `run.train_model` returns the trained model in memory.

## Legacy Opportunity entry point

`run_opportunity.py` runs the separate pretraining and fine-tuning pipeline in `model.py` and `trainer.py`. Pass the directory containing the subject files directly. For a short run with reduced sample counts and one epoch per stage, use:

```bash
python run_opportunity.py --data-dir ../dataset/opp/opp_30_60 --smoke-test
```

The loader uses the same held-out subjects and fixed training/validation split seed as `run.py` for Opportunity. `--seed` controls training randomness. Use `run.py` for the multi-dataset experiments above.
