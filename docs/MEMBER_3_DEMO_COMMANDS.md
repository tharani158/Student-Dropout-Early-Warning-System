# Member 3 Demo Commands — EduGuard

Run all commands from the repository root (`Student-Dropout-Early-Warning-System`) in PowerShell.

## 1. Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

## 2. Install Dependencies (if needed)
```powershell
python -m pip install -r requirements.txt
```

## 3. Run All Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 4. Prepare Data & Train Models (if needed)
```powershell
.\.venv\Scripts\python.exe -m ml.data_prep
.\.venv\Scripts\python.exe -m ml.train_models
.\.venv\Scripts\python.exe -m ml.evaluate
```

## 5. Run the Backend & Frontend Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
- Main Dashboard & Member 3 Prediction UI (`Dropout prediction` tab): http://127.0.0.1:8000
- Swagger API Docs: http://127.0.0.1:8000/docs
- Member 4 Analytics Dashboard: http://127.0.0.1:8000/analytics

## 6. Test the Prediction API (PowerShell)
```powershell
$body = @{
    model_name = "logistic_regression"
    age = 20
    gender = 1
    scholarship = 0
    parental_education = 3
    overall_academic_score = 12.5
    latest_semester_score = 11.8
    score_trend = -0.7
    engagement_rate = 0.75
    financial_stress_flag = 1
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/ml/predict" -Method Post -ContentType "application/json" -Body $body
```

Test KNN by changing `model_name = "knn"`.

## 7. Inspect Evaluation Results
```powershell
Get-Content results\evaluation_metrics.json
Get-Content results\model_comparison.csv
Get-Content models\training_metadata.json
```
Or via API while server is running:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/ml/models"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/ml/metrics"
```
