"""Prediction Blueprint – core ML inference"""
import os, json, uuid
from datetime import datetime
import numpy as np
import joblib
from flask import (Blueprint, render_template, request, redirect,
                   url_for, flash, jsonify, current_app)
from flask_login import login_required, current_user
from .extensions import db
from .models_db import Patient, Prediction, Doctor

predict_bp = Blueprint('predict', __name__, url_prefix='/predict')

# paths relative to healthcare_app root (one level up from app/)
_APP_ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(_APP_ROOT, 'models')
DATA_DIR  = os.path.join(_APP_ROOT, 'data')

# ── load artefacts once ────────────────────────────────────────────────────
def _load_artefacts():
    scaler   = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    features = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
    model_files = {
        'Random Forest':       'random_forest.pkl',
        'KNN':                 'knn.pkl',
        'SVM':                 'svm.pkl',
        'Gradient Boosting':   'gradient_boosting.pkl',
        'Logistic Regression': 'logistic_regression.pkl',
        'Naive Bayes':         'naive_bayes.pkl',
    }
    models = {}
    for name, fname in model_files.items():
        p = os.path.join(MODEL_DIR, fname)
        if os.path.exists(p):
            models[name] = joblib.load(p)
    return scaler, features, models

try:
    _SCALER, _FEATURES, _MODELS = _load_artefacts()
    _READY = True
except Exception as e:
    _READY = False
    _ERR   = str(e)


FEATURE_LABELS = {
    'age':              ('Age', 'years', 20, 90),
    'sex':              ('Sex', '0=Female, 1=Male', 0, 1),
    'cp':               ('Chest Pain Type', '0=Typical, 1=Atypical, 2=Non-anginal, 3=Asymptomatic', 0, 3),
    'trestbps':         ('Resting Blood Pressure', 'mm Hg', 60, 220),
    'heart_rate_level': ('Heart Rate Level', '0=Low, 1=Normal, 2=High', 0, 2),
    'chol':             ('Serum Cholesterol', 'mg/dl', 100, 600),
    'fbs':              ('Fasting Blood Sugar > 120', '0=No, 1=Yes', 0, 1),
    'restecg':          ('Resting ECG Results', '0=Normal, 1=ST abnormality, 2=LV hypertrophy', 0, 2),
    'thalachh':         ('Max Heart Rate Achieved', 'bpm', 40, 220),
    'exang':            ('Exercise-Induced Angina', '0=No, 1=Yes', 0, 1),
    'oldpeak':          ('ST Depression', '0.0 – 6.5', 0.0, 6.5),
    'slope':            ('ST Slope', '0=Upsloping, 1=Flat, 2=Downsloping, 3=Other', 0, 3),
    'ca':               ('Major Vessels Fluoroscopy', '0 – 4', 0, 4),
    'thal':             ('Thalassemia', '0,1,2,3,6,7', 0, 7),
}

CAUSES_PREVENTION = {
    1: {
        'causes': [
            'High cholesterol levels blocking coronary arteries',
            'Hypertension putting strain on the heart',
            'Reduced maximum heart rate capacity',
            'Exercise-induced angina indicating ischaemia',
            'ST segment depression suggesting coronary insufficiency',
            'Thalassemia or structural cardiac abnormalities',
        ],
        'prevention': [
            'Follow a heart-healthy diet (DASH / Mediterranean)',
            'Exercise regularly – at least 150 min of moderate activity weekly',
            'Control blood pressure (<120/80 mm Hg)',
            'Maintain healthy cholesterol: LDL <100 mg/dl, HDL >60 mg/dl',
            'Quit smoking and limit alcohol consumption',
            'Manage stress through mindfulness or yoga',
            'Take prescribed medications consistently',
            'Schedule regular cardiac check-ups and ECGs',
        ],
        'next_actions': [
            'Consult the assigned cardiologist immediately',
            'Schedule a stress echocardiogram',
            'Get full lipid panel and fasting glucose test',
            'Consider coronary angiography if symptomatic',
            'Start cardiac rehabilitation programme',
        ],
        'risk_level': 'High Risk',
        'risk_color': 'danger',
        'risk_icon':  'bi-heart-pulse-fill',
    },
    0: {
        'causes': [
            'Normal resting ECG with no significant abnormalities',
            'Optimal cholesterol and blood pressure levels',
            'Good exercise tolerance – no angina induced',
            'Healthy maximum heart rate achieved during stress',
        ],
        'prevention': [
            'Maintain current healthy lifestyle habits',
            'Have annual cardiovascular screening',
            'Continue regular physical activity',
            'Eat a balanced, low-saturated-fat diet',
            'Monitor blood pressure and cholesterol every 6 months',
        ],
        'next_actions': [
            'Keep up annual health check-ups',
            'Discuss any new symptoms with your primary care physician',
            'Standard preventive care plan',
        ],
        'risk_level': 'Low Risk',
        'risk_color': 'success',
        'risk_icon':  'bi-heart-fill',
    },
}


def _majority_vote(preds_dict):
    votes = list(preds_dict.values())
    return 1 if sum(votes) > len(votes) / 2 else 0


@predict_bp.route('/', methods=['GET'])
@login_required
def predict_form():
    if not _READY:
        flash(f'Models not ready. Please run train_models.py first. Error: {_ERR}', 'danger')
        return redirect(url_for('main.index'))
    doctors = Doctor.query.filter_by(available=True).all()
    return render_template('predict/form.html',
                           feature_labels=FEATURE_LABELS,
                           doctors=doctors)


@predict_bp.route('/result', methods=['POST'])
@login_required
def predict_result():
    if not _READY:
        flash('Models not ready.', 'danger')
        return redirect(url_for('main.index'))

    # ── collect form data ──────────────────────────────────────────────────
    raw = {}
    for feat in _FEATURES:
        val = request.form.get(feat, 0)
        try:
            raw[feat] = float(val)
        except ValueError:
            raw[feat] = 0.0

    patient_name = request.form.get('patient_name', 'Anonymous').strip()
    patient_age  = int(request.form.get('age', 0))
    patient_sex  = int(request.form.get('sex', 0))
    doc_id       = request.form.get('doctor_id', None)

    # ── run all models ─────────────────────────────────────────────────────
    X  = np.array([[raw[f] for f in _FEATURES]])
    Xs = _SCALER.transform(X)

    model_results = {}
    for name, model in _MODELS.items():
        pred = int(model.predict(Xs)[0])
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(Xs)[0]
            conf  = float(proba[pred]) * 100
        else:
            conf = None
        model_results[name] = {'prediction': pred, 'confidence': conf}

    preds_only   = {n: v['prediction'] for n, v in model_results.items()}
    final_pred   = _majority_vote(preds_only)
    votes_for_1  = sum(preds_only.values())
    overall_conf = votes_for_1 / len(preds_only) * 100 if final_pred == 1 else (
                   (len(preds_only) - votes_for_1) / len(preds_only) * 100)
    info         = CAUSES_PREVENTION[final_pred]

    # ── save to DB ─────────────────────────────────────────────────────────
    # Find or create patient record
    patient_record = None
    if Patient.query.filter_by(name=patient_name).first():
        patient_record = Patient.query.filter_by(name=patient_name).first()
    else:
        import uuid as _uuid
        pid = 'P' + str(Patient.query.count() + 1000).zfill(4)
        patient_record = Patient(patient_id=pid, name=patient_name,
                                  age=patient_age, sex=patient_sex,
                                  user_id=current_user.id)
        if doc_id:
            patient_record.doctor_id = int(doc_id)
        db.session.add(patient_record)
        db.session.flush()

    pred_record = Prediction(
        patient_id=patient_record.id,
        patient_name=patient_name,
        input_data=json.dumps(raw),
        model_results=json.dumps(model_results),
        final_prediction=final_pred,
        risk_level=info['risk_level'],
        confidence=overall_conf,
        created_by=current_user.id,
    )
    db.session.add(pred_record)
    db.session.commit()

    assigned_doctor = None
    if patient_record.doctor_id:
        assigned_doctor = Doctor.query.get(patient_record.doctor_id)
    elif doc_id:
        assigned_doctor = Doctor.query.get(int(doc_id))

    return render_template('predict/result.html',
                           model_results=model_results,
                           final_pred=final_pred,
                           overall_conf=overall_conf,
                           info=info,
                           raw=raw,
                           patient_name=patient_name,
                           patient_age=patient_age,
                           patient_sex=patient_sex,
                           assigned_doctor=assigned_doctor,
                           prediction_id=pred_record.id,
                           timestamp=datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'),
                           feature_labels=FEATURE_LABELS)


@predict_bp.route('/history')
@login_required
def history():
    preds = Prediction.query.filter_by(created_by=current_user.id)\
                            .order_by(Prediction.created_at.desc()).all()
    return render_template('predict/history.html', predictions=preds)
