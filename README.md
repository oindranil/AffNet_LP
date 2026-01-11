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

AffNet_LP/
├── affNet_ogb/ # Link Prediction on OGB datasets
│ ├── predict_link.py # Main link prediction entry point
│ ├── load.py # Data loading utilities
│ ├── models.py # Model definitions
│ ├── utils.py # Helper functions
│ └── Ablations/ # Ablation study scripts (separate)
│ ├── *.py
│
├── affNet_nonogb/ # Link Prediction on non-OGB datasets
│ ├── predict_link.py
│ ├── load.py
│ ├── models.py
│ └── utils.py
│
├── AffNetR/ # Recommendation module
│ ├── predict_rec.py
│ └── utils.py
│
├── requirements.txt
└── README.md


### Notes on Structure
- **`affNet_ogb/`** contains **only the main pipeline** (`predict_link.py`) and shared utilities.
- **All ablation-related scripts have been moved out** of the main pipeline into  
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

From the project root:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip


