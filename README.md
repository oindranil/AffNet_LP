# AffNet: Link Prediction and Recommendation

This repository contains the implementation of **AffNet** models for:

- **Link Prediction**
  - **OGB datasets** (`affNet_ogb`)
  - **Non-OGB datasets** (`affNet_nonogb`)
- **Recommendation** (`AffNetR`)

The project uses **PyTorch**, **PyTorch Geometric**, and **TensorFlow**, and has been tested on **Windows with Python 3.10**.  
Due to GPU- and platform-specific dependencies, some packages (notably PyTorch and PyTorch Geometric CUDA extensions) must be installed **manually**.

---

## Repository Structure

```
AffNet_LP/
├── affNet_ogb/                     # Link Prediction on OGB datasets
│   ├── predict_link.py             # Main link prediction entry point
│   ├── load.py                     # Data loading utilities
│   ├── models.py                   # Model definitions
│   ├── utils.py                    # Helper functions
│   └── Ablations/                  # Ablation study scripts (separate)
│       ├── *.py
│
├── affNet_nonogb/                  # Link Prediction on non-OGB datasets
│   ├── predict_link.py
│   ├── load.py
│   ├── models.py
│   └── utils.py
│
├── AffNetR/                        # Recommendation module
│   ├── predict_rec.py
│   └── utils.py
│
├── requirements.txt
└── README.md
```

### Notes on Structure
- **`affNet_ogb/`** contains **only the main pipeline** (`predict_link.py`) and shared utilities.
- **All ablation-related scripts** for OGB datasets are located under  
  **`affNet_ogb/Ablations/`**.
- **`affNet_nonogb/`** mirrors the same core structure for non-OGB datasets.
- **`AffNetR/`** contains the recommender system implementation.

---

## Requirements

- **OS**: Windows (tested)
- **Python**: 3.10.x
- **GPU**: Optional (CUDA 11.8 recommended for PyTorch)
- **pip**: Latest version

⚠️ TensorFlow GPU support on Windows is only available up to **TensorFlow 2.10.1**.

---

## Installation

### Step 1: Create and activate a virtual environment

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

---

### Step 2: Install PyTorch (CUDA 11.8)

```powershell
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

CPU-only installation:

```powershell
python -m pip install torch==2.1.0
```

---

### Step 3: Install core dependencies

```powershell
python -m pip install -r requirements.txt
```

> `requirements.txt` intentionally excludes CUDA-specific PyTorch and PyTorch Geometric wheels.

---

### Step 4: Install PyTorch Geometric (CUDA 11.8)

```powershell
python -m pip install torch-scatter torch-sparse torch-cluster torch-spline-conv `
  -f https://data.pyg.org/whl/torch-2.1.0+cu118.html

python -m pip install torch-geometric
```

---

## Running Experiments

### Link Prediction (Non-OGB datasets)

```powershell
python affNet_nonogb/predict_link.py --dataset=Cora --emb_features=358 --n_heads=4 --max_nodes=2708 --init_lr=0.002 --epochs=2000

```

### Link Prediction (OGB datasets)

```powershell
python predictaffNet_ogb/_link_noisy.py --dataset=ogbl-collab --emb_features=80 --n_heads=4 --max_nodes=4000 --init_lr=0.001 --epochs=1000
```

### Recommendation

```powershell
python AffNetR/main.py --dataset=MovieLens1M --emb_features=16  --num_heads=4 --test_frac=0.3 --init_lr=0.1 --lr_decay=0.98 --dropout=0.5 --k=20 --epochs=50
```

---

## NumPy and TensorFlow Compatibility

- TensorFlow **2.10.1** is **not compatible with NumPy 2.x**
- NumPy must be `< 2`

```powershell
python -m pip install "numpy<2"
```

---

## Tested Environment

- Python: 3.10.x  
- PyTorch: 2.1.0 (CUDA 11.8)  
- TensorFlow: 2.10.1  
- NumPy: 1.26.x  
- matplotlib: 3.8.4  

---

## License

MIT License.
