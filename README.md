# ACE

Source code for ACE, an embodied exploration and reasoning agent for vision-language navigation and question answering in 3D environments.

This repository supports evaluation on A-EQA, GOAT-Bench, and HM3D-OVON style tasks. The implementation uses Habitat-Sim for simulation, open-vocabulary object detection and segmentation for scene perception, ConceptGraph-style 3D object memory, and VLM-based reasoning for frontier selection and answer generation.

## News

- Inference and evaluation code for A-EQA, GOAT-Bench, and HM3D-OVON is released.

## Installation

The codebase is developed for Linux with Python 3.12 and CUDA-enabled GPUs. Habitat-Sim installation is platform-sensitive; please make sure your CUDA, PyTorch, and Habitat-Sim versions are compatible.


You can reproduce our environment from the provided environment files. To create the conda environment from `environment.yml`, run:

```bash
conda env create -f environment.yml
conda activate ace
```

If you prefer to install dependencies into an existing Python environment, use `requirements.txt`:

```bash
pip install -r requirements.txt
```

Alternatively, you can set up the conda environment with the following commands:

```bash
conda create -n ace python=3.12 -y
conda activate ace

pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu126
conda install -c conda-forge -c aihabitat habitat-sim=0.3.3 headless faiss-cpu=1.9.0 -y
conda install conda-forge::pytorch3d
pip install omegaconf==2.3.0 open-clip-torch==3.2.0 ultralytics==8.3.252 supervision==0.21.0 opencv-python-headless==4.11.* scikit-learn==1.8.0 scikit-image==0.26.0 open3d==0.19.0 hipart==1.0.6 openai==2.15.0 httpx==0.28.1
```


## Configuration

The main environment variables are stored in `.env`:

```bash
DATA_ROOT=./data/
LOG_DIR=./logs/
```

`DATA_ROOT` should point to the root directory containing HM3D scenes, task files, and scene dataset metadata. `LOG_DIR` controls where evaluation outputs are written.

VLM settings are configured in `cfg/vlm.yaml`. Set up your openAI API:

```yaml
base_url: "YOUR_API_BASE_URL"
api_key: "YOUR_API_KEY"
model_name: "YOUR_MODEL_NAME"
```

Download the detection model and the sam model: [yolov8x-world.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x-world.pt) and [sam_l.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/sam_l.pt) and you can place them under the project root.


## Data Preparation
Download the train and val split of [HM3D](https://aihabitat.org/datasets/hm3d-semantics/).

Prepare the datasets under `DATA_ROOT`. A typical layout is:

```text
data/
  hm3d_v0.2/
    train/
    val/
  hm3d_annotated_basis.scene_dataset_config.json
  aeqa_questions-184.json
  goat_bench/
    val_unseen/
      content/
  hm3d_ovon/
    val_unseen/
      content/
```


## Run Evaluation

Run commands from the project root. Before running, run `export PYTHONPATH=$PROJECT_ROOT`

### A-EQA

Single-process evaluation:

```bash
python scripts/main.py --config eval_aeqa
```

Development/debug entry:

```bash
python scripts/main_dev.py --config eval_aeqa --debug
```

Parallel evaluation:

```bash
bash scripts/run_aeqa_parallel.sh
```

Evaluation: 

You can refer to [3D-Mem-AEQA-Eval](https://github.com/yyuncong/3D-Mem-AEQA-Eval). But using [our version](https://github.com/Kenneth-Wong/ACE-AEQA-Eval) may be more convenient. You can run the following commands under the `ACE-AEQA-Eval` project root: 

```bash
# set the OPENAI_API_KEY environment variable to your personal API key
python evaluate-predictions.py --dataset data/<dataset>.json <path/to/results>/gpt_answer.json
```

This command will output a `gpt_answer-metrics.json` under the `metrics`. Then run: 

```bash
python get-scores.py --dataset <dataset> --result-path <path/to/results>/path_length_list.pkl --metric-path metrics/gpt_answer-metrics.json
```

The numeric results will be printed.


### GOAT-Bench

Single-process evaluation:

```bash
python scripts/main_dev.py --config eval_goatbench
```

Parallel evaluation:

```bash
bash scripts/run_goat_parallel.sh
```

The numerical results will be saved and printed after the script finishes.

### HM3D-OVON

Single-process evaluation:

```bash
python scripts/main_dev.py --config eval_ovon
```

Parallel evaluation:

```bash
bash scripts/run_hm3dovon_parallel.sh
```

The numerical results will be saved and printed after the script finishes.



## Visualization

Visualization can be enabled or disabled in each task config:

```yaml
env_cfg:
  save_visualization: false
```

Saving visualizations is useful for debugging top-down maps, egocentric views, memory snapshots, frontier snapshots, and VLM evidence, but it can substantially slow down large-scale evaluation.


## Acknowledgement

This codebase builds on ideas and components from [3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem) and [WMNavigation](https://github.com/B0B8K1ng/WMNavigation). We thank the authors for their open-source contributions.

## License

This project is released under the MIT License. See `LICENSE` for details.

## Citation

If you find this repository useful, please cite the corresponding paper:

```bibtex
@misc{ace2026,
  title  = {ACE},
  author = {Wangwenbin},
  year   = {2026}
}
```
