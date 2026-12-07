# Predicting Robot Positions Using Kalman Filters

**COT 5615 – Math for Intelligent Systems**  
**Authors:** Barrett Tucker and Daveyon Brown

## Overview

This project uses Kalman Filters to estimate robot positions by combining IMU and simulated GPS measurements from the ROOAD dataset. We compare a regular Kalman Filter, Extended Kalman Filter, and custom Kalman Filter with gradient descent tuning and RTS smoothing.

## Environment Setup

1. Clone the repository and open it in VS Code.
2. Install the Python and Jupyter extensions in VS Code.
3. Open a notebook, click **Select Kernel**, and choose **Python Environments**.
4. Select **Create Python Environment**, choose **Venv**, and select your Python installation. VS Code will create the `.venv` folder.
5. Install the required dependencies in the VS Code terminal:

   ```bash
   python -m pip install -r requirements.txt
   ```



## Dataset Setup

Dataset: https://github.com/unmannedlab/ROOAD

The project uses the `rt4_rim` recording and requires:

- `data/rt4_rim_GT.csv` – Ground-truth GPS data
- `data/imu.csv` – Extracted IMU measurements

The original ROS bag was converted into `imu.csv` to avoid repeatedly processing the large recording. The original extraction code is preserved in `main.ipynb` and can be uncommented to regenerate the IMU CSV.

## Reproducing Results

Run the notebooks in the following order, using `src/` as the working directory:

1. `main.ipynb` – Data preprocessing and IMU dead reckoning
2. `kalman_filter.ipynb` – Regular Kalman Filter
3. `extended_kalman_filter.ipynb` – Extended Kalman Filter
4. `custom_kalman_filter.ipynb` – Custom Kalman Filter, gradient descent, and RTS smoothing
5. `model_comparison.ipynb` – Final model comparisons and visualizations

The filtering notebooks export their results to the `results/` directory, which is used by the final comparison notebook.

The experiments use simulated GPS noise with a standard deviation of 2 meters and a fixed random seed of 42. We use the first half of the recording for tuning and calibration and the second half for evaluation.

## Project Structure

```text
Robot-Kalman-Filter/
├── README.md
├── requirements.txt
├── data/
│   ├── rt4_rim_GT.csv
│   └── imu.csv
├── src/
│   ├── main.ipynb
│   ├── kalman_filter.ipynb
│   ├── extended_kalman_filter.ipynb
│   ├── custom_kf.py
│   ├── custom_kalman_filter.ipynb
│   └── model_comparison.ipynb
└── results/
```

## References

ROOAD Dataset: https://github.com/unmannedlab/ROOAD

FilterPy: https://github.com/rlabbe/filterpy
