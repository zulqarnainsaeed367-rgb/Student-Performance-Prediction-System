# Student Performance Prediction System

The raw student datasets are not included in this public repository. To retrain
the models, provide the authorized dataset files locally in the project
directory. Pre-trained `.keras` models are included.

## Run the application

From the project directory on Windows, install the dependencies and start the
Flask API:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 app.py
```

Open `http://127.0.0.1:5000` in a browser. The app searches for pretrained
models in `models/` and then the project root. If preprocessing pickles are
missing, it rebuilds and saves the categorical encoders and demographics scaler
from `studentInfo.csv`.

Retraining requires the complete OULAD input set, including `studentVle.csv`,
in the `data/` directory; the files in the repository are not sufficient to
retrain the sequence models.