# HeartCare AI – Complete Healthcare Risk Prediction System

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### Step 1: Install Dependencies
```bash
cd healthcare_app
pip install -r requirements.txt
```

### Step 2: Train Models (Run ONCE)
```bash
python -X utf8 train_models.py
```
This will:
- Perform EDA on the dataset (12,000 records)
- Clean and preprocess data
- Train all 6 ML models
- Save charts, models, and summary data

### Step 3: Start the Flask App
```bash
python run.py
```
Open your browser at: **http://127.0.0.1:5000**

---

## 🔑 Default Login Credentials

| Role   | Username        | Password     |
|--------|-----------------|--------------|
| Admin  | `admin`         | `admin@123`  |
| Doctor | `arjun.sharma`  | `doctor@123` |
| Doctor | `priya.nair`    | `doctor@123` |
| Doctor | `rahul.verma`   | `doctor@123` |
| Doctor | `sneha.patel`   | `doctor@123` |
| Doctor | `kiran.reddy`   | `doctor@123` |
| Patient | Register → `/auth/register` | — |

---

## 📁 Project Structure

```
healthcare_app/
├── run.py                    ← Entry point
├── train_models.py           ← EDA + Training pipeline
├── requirements.txt          ← Python dependencies
├── setup_project.py          ← Create directories
│
├── app/                      ← Flask application package
│   ├── __init__.py           ← App factory + DB seed
│   ├── extensions.py         ← SQLAlchemy instance
│   ├── models_db.py          ← Database models
│   ├── auth.py               ← Login/logout/register
│   ├── main.py               ← Home, EDA, Models pages
│   ├── admin.py              ← Admin dashboard
│   ├── doctor.py             ← Doctor profiles
│   ├── predict.py            ← ML inference
│   ├── report.py             ← PDF generation
│   │
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html        ← Homepage
│   │   ├── eda.html          ← EDA page
│   │   ├── models.html       ← Model comparison
│   │   ├── about.html
│   │   ├── contact.html
│   │   ├── login.html
│   │   ├── register.html
│   │   ├── change_password.html
│   │   ├── admin/
│   │   │   ├── dashboard.html
│   │   │   ├── doctors.html
│   │   │   ├── create_doctor.html
│   │   │   ├── edit_doctor.html
│   │   │   ├── patients.html
│   │   │   ├── users.html
│   │   │   └── predictions.html
│   │   ├── doctor/
│   │   │   ├── profile.html
│   │   │   ├── all_doctors.html
│   │   │   ├── patients.html
│   │   │   └── patient_detail.html
│   │   ├── predict/
│   │   │   ├── form.html
│   │   │   ├── result.html
│   │   │   └── history.html
│   │   └── report/
│   │       └── view.html
│   │
│   └── static/
│       ├── css/style.css     ← Global dark medical theme
│       ├── js/main.js        ← Animations & UI
│       └── charts/           ← EDA charts (auto-generated)
│
├── models/                   ← Trained ML models (.pkl)
│   ├── random_forest.pkl
│   ├── knn.pkl
│   ├── svm.pkl
│   ├── gradient_boosting.pkl
│   ├── logistic_regression.pkl
│   ├── naive_bayes.pkl
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
├── data/                     ← Cleaned data & summaries
│   ├── cleaned_data.csv
│   ├── cleaned_data.xlsx
│   ├── doctors.csv
│   ├── audit_log.txt
│   └── summary.json
│
├── reports/                  ← Generated PDF reports
└── instance/
    └── healthcare.db         ← SQLite database
```

---

## 🧬 Dataset Information

| Property    | Value                        |
|-------------|------------------------------|
| Source      | Heart Disease dataset (Cleveland-based) |
| Raw Records | 12,000 rows                  |
| Features    | 14 clinical + 1 target       |
| Target      | 0 = No Disease, 1 = Heart Disease |
| Balance     | ~49% / ~51%                  |
| After Clean | 11,132 rows (868 duplicates removed) |

**Features used:** age, sex, cp, trestbps, heart_rate_level, chol, fbs, restecg, thalachh, exang, oldpeak, slope, ca, thal + derived: age_thal_interaction, bp_chol_ratio

---

## 🤖 Model Performance (Test Set Results)

| Model               | Accuracy | F1-Score | ROC-AUC |
|---------------------|----------|----------|---------|
| **Random Forest** 🏆 | **90.57%** | **90.62%** | **97.14%** |
| KNN                 | 89.40%   | 89.74%   | 95.97%  |
| Gradient Boosting   | 88.77%   | 88.92%   | 95.82%  |
| SVM                 | 88.50%   | 88.60%   | 94.82%  |
| Logistic Regression | 73.19%   | 74.32%   | 79.78%  |
| Naive Bayes         | 72.29%   | 74.04%   | 78.75%  |

> Final prediction uses **majority vote** of all 6 models

---

## 🔒 Security Features

- **Werkzeug** password hashing (PBKDF2 + SHA256)
- **Flask-Login** session management
- Role-based access control (admin / doctor / patient)
- Protected routes with decorators
- CSRF-safe forms

---

## 📄 PDF Report Contents

Each downloaded report includes:
1. Patient identification & report ID
2. Final risk prediction (High/Low Risk)
3. Overall confidence percentage
4. Model-wise prediction table (6 models)
5. Patient input feature summary
6. Contributing factors / causes
7. Prevention steps & lifestyle guidance
8. Recommended next actions
9. Assigned doctor details
10. Timestamp
11. Medical disclaimer

---

## 🌐 Application Pages

| URL                          | Description               | Access      |
|------------------------------|---------------------------|-------------|
| `/`                          | Homepage / Landing         | Public      |
| `/about`                     | Project overview           | Public      |
| `/eda`                       | EDA charts & analysis      | Public      |
| `/models`                    | Model comparison           | Public      |
| `/doctor/all`                | All doctors listing        | Public      |
| `/contact`                   | Help & FAQ                 | Public      |
| `/auth/login`                | Login                      | Public      |
| `/auth/register`             | Register as patient        | Public      |
| `/predict/`                  | Prediction form            | Login req.  |
| `/predict/result`            | Prediction results         | Login req.  |
| `/predict/history`           | Past predictions           | Login req.  |
| `/report/view/<id>`          | View web report            | Login req.  |
| `/report/download/<id>`      | Download PDF report        | Login req.  |
| `/doctor/profile`            | Doctor profile             | Doctor/Admin|
| `/doctor/patients`           | Doctor's patient list      | Doctor/Admin|
| `/admin/dashboard`           | Admin panel                | Admin only  |
| `/admin/doctors`             | Manage doctors             | Admin only  |
| `/admin/create-doctor`       | Create doctor account      | Admin only  |
| `/admin/patients`            | Assign doctors to patients | Admin only  |
| `/admin/users`               | User & password management | Admin only  |

---

## 🔧 Testing Strategy

1. **Unit testing**: Test each model prediction with known inputs
2. **Integration testing**: Test the prediction pipeline end-to-end
3. **UI testing**: Navigate through all pages and verify proper rendering
4. **Role-based access**: Test that doctor/patient cannot access admin routes
5. **PDF generation**: Test with a High Risk and Low Risk case

---

## 🚀 Future Enhancements

- [ ] LIME/SHAP explainability for individual predictions
- [ ] REST API endpoints for mobile app integration
- [ ] Export patient data to Excel from admin panel
- [ ] Email notifications when high risk detected
- [ ] Multi-disease prediction (diabetes, hypertension)
- [ ] Live ECG/wearable device integration
- [ ] Docker containerization for production deployment
- [ ] PostgreSQL migration for cloud deployment

---

## ⚠️ Medical Disclaimer

This system is a **research and educational tool** developed as an academic project.
It is **NOT a certified medical device** and should **NOT** be used as a substitute for professional medical diagnosis or treatment.
Always consult a qualified healthcare professional.
