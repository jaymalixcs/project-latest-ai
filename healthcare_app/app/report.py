"""Report Blueprint – generates downloadable PDF"""
import os, json
from datetime import datetime
import io
from flask import Blueprint, send_file, abort, render_template
from flask_login import login_required, current_user
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, ListFlowable, ListItem)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from .models_db import Prediction, Doctor

report_bp = Blueprint('report', __name__, url_prefix='/report')

# ── brand colours ──────────────────────────────────────────────────────────
NAVY   = colors.HexColor('#003792')
TEAL   = colors.HexColor('#00B4D8')
LIGHT  = colors.HexColor('#E8F4FD')
RED    = colors.HexColor('#DC3545')
GREEN  = colors.HexColor('#198754')
GREY   = colors.HexColor('#6C757D')
WHITE  = colors.white
BLACK  = colors.black


def _build_pdf(pred: Prediction) -> bytes:
    buf  = io.BytesIO()
    doc  = SimpleDocTemplate(buf, pagesize=A4,
                              leftMargin=2*cm, rightMargin=2*cm,
                              topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []

    # ── custom paragraph styles ───────────────────────────────────────────
    h1_style  = ParagraphStyle('H1',  parent=styles['Title'],
                                fontSize=20, textColor=WHITE,
                                backColor=NAVY, alignment=TA_CENTER,
                                spaceAfter=4, spaceBefore=4, leading=28,
                                leftIndent=-18, rightIndent=-18)
    h2_style  = ParagraphStyle('H2',  parent=styles['Heading2'],
                                fontSize=13, textColor=NAVY,
                                spaceAfter=6, spaceBefore=10, leading=18)
    body_style = ParagraphStyle('Body', parent=styles['Normal'],
                                 fontSize=10, leading=15, spaceAfter=4)
    small_style = ParagraphStyle('Small', parent=styles['Normal'],
                                  fontSize=8, textColor=GREY, leading=12)
    bold_style = ParagraphStyle('Bold', parent=styles['Normal'],
                                 fontSize=10, leading=15, fontName='Helvetica-Bold')
    disc_style = ParagraphStyle('Disc', parent=styles['Normal'],
                                 fontSize=9, textColor=GREY, leading=13,
                                 leftIndent=12)

    inp  = json.loads(pred.input_data or '{}')
    mres = json.loads(pred.model_results or '{}')
    fpred = pred.final_prediction
    risk  = pred.risk_level
    conf  = pred.confidence

    # ── header banner ─────────────────────────────────────────────────────
    story.append(Paragraph('HeartCare AI – Cardiac Risk Assessment Report', h1_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width='100%', thickness=2, color=TEAL))
    story.append(Spacer(1, 10))

    # ── patient info table ────────────────────────────────────────────────
    story.append(Paragraph('Patient Information', h2_style))
    assigned_doc = Doctor.query.get(pred.patient.doctor_id) if pred.patient and pred.patient.doctor_id else None
    pat_data = [
        ['Patient Name', pred.patient_name or 'N/A',
         'Report ID',    f'RPT-{pred.id:05d}'],
        ['Age',          f"{inp.get('age', 'N/A')} yrs",
         'Sex',          'Male' if inp.get('sex') == 1 else 'Female'],
        ['Risk Level',   risk,
         'Confidence',   f'{conf:.1f}%'],
        ['Timestamp',    pred.created_at.strftime('%Y-%m-%d %H:%M UTC'),
         'Assigned Doctor', assigned_doc.name if assigned_doc else 'Not Assigned'],
    ]
    pt = Table(pat_data, colWidths=[4*cm, 6*cm, 4*cm, 6*cm])
    pat_color = RED if fpred == 1 else GREEN
    pt.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, 0), LIGHT),
        ('BACKGROUND',  (0, 1), (-1, 1), WHITE),
        ('BACKGROUND',  (0, 2), (-1, 2), LIGHT),
        ('BACKGROUND',  (0, 3), (-1, 3), WHITE),
        ('TEXTCOLOR',   (1, 2), (1, 2),  pat_color),
        ('FONTNAME',    (0, 0), (-1, -1), 'Helvetica'),
        ('FONTNAME',    (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME',    (2, 0), (2, -1), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, -1), 9),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [LIGHT, WHITE]),
        ('GRID',        (0, 0), (-1, -1), 0.5, GREY),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING',(0, 0), (-1, -1), 8),
        ('TOPPADDING',  (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING',(0, 0), (-1, -1), 6),
    ]))
    story.append(pt)

    # ── final prediction banner ───────────────────────────────────────────
    story.append(Spacer(1, 14))
    story.append(Paragraph('Final Overall Prediction', h2_style))
    banner_color = '#DC3545' if fpred == 1 else '#198754'
    banner_text  = f'⚠ HIGH RISK – Heart Disease Detected' if fpred == 1 else \
                   f'✓ LOW RISK – No Heart Disease Detected'
    banner_style = ParagraphStyle('Banner', parent=styles['Normal'],
                                   fontSize=14, fontName='Helvetica-Bold',
                                   textColor=WHITE,
                                   backColor=colors.HexColor(banner_color),
                                   alignment=TA_CENTER, leading=22,
                                   spaceAfter=4, spaceBefore=4,
                                   leftIndent=-18, rightIndent=-18)
    story.append(Paragraph(banner_text, banner_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f'Overall Confidence: <b>{conf:.1f}%</b> (based on majority vote of 6 models)',
        body_style))

    # ── model-wise results ────────────────────────────────────────────────
    story.append(Spacer(1, 10))
    story.append(Paragraph('Model-Wise Predictions', h2_style))
    model_table_data = [['Model', 'Prediction', 'Confidence']]
    for mname, mval in mres.items():
        mpred  = mval['prediction']
        mconf  = mval['confidence']
        mlabel = 'Heart Disease' if mpred == 1 else 'No Disease'
        mconf_str = f'{mconf:.1f}%' if mconf is not None else 'N/A'
        model_table_data.append([mname, mlabel, mconf_str])

    mt = Table(model_table_data, colWidths=[7*cm, 6*cm, 7*cm])
    mt.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, 0), NAVY),
        ('TEXTCOLOR',   (0, 0), (-1, 0), WHITE),
        ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, -1), 9),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, LIGHT]),
        ('GRID',        (0, 0), (-1, -1), 0.5, GREY),
        ('ALIGN',       (1, 0), (-1, -1), 'CENTER'),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING',(0, 0), (-1, -1), 8),
        ('TOPPADDING',  (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING',(0, 0), (-1, -1), 5),
    ]))
    # colour prediction cells
    for i, (mname, mval) in enumerate(mres.items(), start=1):
        cell_color = RED if mval['prediction'] == 1 else GREEN
        mt.setStyle(TableStyle([('TEXTCOLOR', (1, i), (1, i), cell_color),
                                  ('FONTNAME',  (1, i), (1, i), 'Helvetica-Bold')]))
    story.append(mt)

    # ── input features ────────────────────────────────────────────────────
    story.append(Spacer(1, 10))
    story.append(Paragraph('Patient Input Features', h2_style))
    feat_names = {
        'age': 'Age (yrs)', 'sex': 'Sex', 'cp': 'Chest Pain Type',
        'trestbps': 'Blood Pressure (mm Hg)',
        'heart_rate_level': 'Heart Rate Level',
        'chol': 'Cholesterol (mg/dl)', 'fbs': 'Fasting Blood Sugar',
        'restecg': 'Resting ECG', 'thalachh': 'Max Heart Rate',
        'exang': 'Exercise Angina', 'oldpeak': 'ST Depression',
        'slope': 'ST Slope', 'ca': 'Major Vessels', 'thal': 'Thalassemia',
        'age_thal_interaction': 'Age×Thal', 'bp_chol_ratio': 'BP/Chol Ratio',
    }
    feat_pairs = list(inp.items())
    feat_rows  = []
    for i in range(0, len(feat_pairs), 2):
        row = [feat_names.get(feat_pairs[i][0], feat_pairs[i][0]),
               str(feat_pairs[i][1])]
        if i + 1 < len(feat_pairs):
            row += [feat_names.get(feat_pairs[i+1][0], feat_pairs[i+1][0]),
                    str(feat_pairs[i+1][1])]
        else:
            row += ['', '']
        feat_rows.append(row)

    ft = Table(feat_rows, colWidths=[4.5*cm, 3.5*cm, 4.5*cm, 3.5*cm])
    ft.setStyle(TableStyle([
        ('FONTNAME',    (0, 0), (-1, -1), 'Helvetica'),
        ('FONTNAME',    (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME',    (2, 0), (2, -1), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, -1), 8),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [LIGHT, WHITE]),
        ('GRID',        (0, 0), (-1, -1), 0.4, GREY),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING',(0, 0), (-1, -1), 6),
        ('TOPPADDING',  (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING',(0, 0), (-1, -1), 4),
    ]))
    story.append(ft)

    # ── causes / prevention ───────────────────────────────────────────────
    from .predict import CAUSES_PREVENTION
    info = CAUSES_PREVENTION[fpred]

    story.append(Spacer(1, 10))
    story.append(Paragraph('Possible Contributing Factors', h2_style))
    items = [ListItem(Paragraph(c, body_style), bulletIndent=10)
             for c in info['causes']]
    story.append(ListFlowable(items, bulletType='bullet', start='•',
                               leftIndent=20, bulletFontSize=10))

    story.append(Spacer(1, 8))
    story.append(Paragraph('Prevention Steps & Lifestyle Guidance', h2_style))
    items = [ListItem(Paragraph(p, body_style), bulletIndent=10)
             for p in info['prevention']]
    story.append(ListFlowable(items, bulletType='bullet', start='•',
                               leftIndent=20, bulletFontSize=10))

    story.append(Spacer(1, 8))
    story.append(Paragraph('Recommended Next Actions', h2_style))
    items = [ListItem(Paragraph(a, body_style), bulletIndent=10)
             for a in info['next_actions']]
    story.append(ListFlowable(items, bulletType='bullet', start='•',
                               leftIndent=20, bulletFontSize=10))

    # ── assigned doctor ───────────────────────────────────────────────────
    if assigned_doc:
        story.append(Spacer(1, 10))
        story.append(Paragraph('Assigned Physician', h2_style))
        doc_data = [
            ['Doctor Name',    assigned_doc.name,
             'Specialization', assigned_doc.specialization],
            ['Hospital',       assigned_doc.hospital,
             'Experience',     f'{assigned_doc.experience} years'],
            ['Contact',        assigned_doc.phone,
             'Email',          assigned_doc.email],
        ]
        dt = Table(doc_data, colWidths=[4*cm, 6*cm, 4*cm, 6*cm])
        dt.setStyle(TableStyle([
            ('BACKGROUND',  (0, 0), (-1, -1), LIGHT),
            ('FONTNAME',    (0, 0), (-1, -1), 'Helvetica'),
            ('FONTNAME',    (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME',    (2, 0), (2, -1), 'Helvetica-Bold'),
            ('FONTSIZE',    (0, 0), (-1, -1), 9),
            ('GRID',        (0, 0), (-1, -1), 0.5, GREY),
            ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING',(0, 0), (-1, -1), 8),
            ('TOPPADDING',  (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING',(0, 0), (-1, -1), 6),
            ('ROWBACKGROUNDS', (0, 0), (-1, -1), [LIGHT, WHITE]),
        ]))
        story.append(dt)

    # ── disclaimer ────────────────────────────────────────────────────────
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width='100%', thickness=1, color=GREY))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        '<b>Medical Disclaimer:</b> This report is generated by an AI-assisted '
        'analysis system for supportive purposes only. It does <b>NOT</b> constitute '
        'a medical diagnosis or replace professional medical advice. Always consult '
        'a qualified healthcare professional for diagnosis and treatment.',
        disc_style))
    story.append(Paragraph(
        f'Generated by HeartCare AI Platform  |  {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}',
        small_style))

    doc.build(story)
    buf.seek(0)
    return buf.read()


@report_bp.route('/download/<int:pred_id>')
@login_required
def download(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    try:
        pdf_bytes = _build_pdf(pred)
    except Exception as e:
        abort(500, description=f'PDF generation failed: {e}')
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f'HeartCare_Report_{pred_id}.pdf',
    )

@report_bp.route('/view/<int:pred_id>')
@login_required
def view(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    inp  = json.loads(pred.input_data or '{}')
    mres = json.loads(pred.model_results or '{}')
    from .predict import CAUSES_PREVENTION, FEATURE_LABELS
    info = CAUSES_PREVENTION.get(pred.final_prediction, {})
    assigned_doc = None
    if pred.patient and pred.patient.doctor_id:
        assigned_doc = Doctor.query.get(pred.patient.doctor_id)
    return render_template('report/view.html',
                           pred=pred, inp=inp, mres=mres, info=info,
                           assigned_doc=assigned_doc,
                           feature_labels=FEATURE_LABELS)
