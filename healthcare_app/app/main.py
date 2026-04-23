"""Main Blueprint – public-facing pages"""
import os, json
from flask import Blueprint, render_template, current_app
from flask_login import current_user

main_bp = Blueprint('main', __name__)

_APP_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR  = os.path.join(_APP_ROOT, 'data')


def _load_summary():
    p = os.path.join(DATA_DIR, 'summary.json')
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


@main_bp.route('/')
def index():
    summary = _load_summary()
    model_results = summary.get('model_results', {})
    best_model    = summary.get('best_model', '')
    eda_shape     = summary.get('eda', {}).get('shape', [0, 0])
    return render_template('index.html',
                           model_results=model_results,
                           best_model=best_model,
                           eda_shape=eda_shape)


@main_bp.route('/about')
def about():
    return render_template('about.html')


@main_bp.route('/eda')
def eda():
    summary = _load_summary()
    eda_data = summary.get('eda', {})
    return render_template('eda.html', eda=eda_data)


@main_bp.route('/models')
def models():
    summary = _load_summary()
    model_results = summary.get('model_results', {})
    best_model    = summary.get('best_model', '')
    return render_template('models.html',
                           model_results=model_results,
                           best_model=best_model)


@main_bp.route('/contact')
def contact():
    return render_template('contact.html')
