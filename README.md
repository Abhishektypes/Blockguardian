# BlockGuardian (Fraud Detection)

This project is a Streamlit app for Ethereum fraud detection. The repository includes the Streamlit app `app.py`, supporting utilities in `utils.py`, model files (`rl_model.pkl`, `model_features.pkl`), and sample data `Complete.csv`.

Below are the recommended PowerShell steps to create a virtual environment, install dependencies, and run the app.

PowerShell (Windows) setup and run commands:

```powershell
# 1) Create and activate a virtual environment in the project folder
python -m venv .\venv
# If ExecutionPolicy prevents activation, run the next line once (run as admin if needed):
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1

# 2) Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) Run the Streamlit app
streamlit run app.py
```

Troubleshooting notes:

- If `pip install shap` fails on Windows (common with very new Python versions like 3.13), consider using Python 3.10/3.11 or use conda:

```powershell
# Using conda (if you have Anaconda/Miniconda):
conda create -n blockguardian python=3.11 -y
conda activate blockguardian
pip install -r requirements.txt
streamlit run app.py
```

- If you still get module errors, run `pip install <module>` for the missing package (e.g. `pip install shap`) and watch the error output.

- If the app crashes when loading model files, ensure `rl_model.pkl` and `model_features.pkl` are present in the project root.

If you'd like, I can also try to install dependencies and run the app here to verify — tell me if you want me to attempt that and I will run the commands in a terminal for you.