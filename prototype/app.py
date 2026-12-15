"""Turbofan Health Monitor — five-page dashboard. Install prototype/requirements.txt before launching."""
import csv
import hashlib
import io
import json
import sys
import time
from html import escape
from importlib import metadata
from pathlib import Path

import streamlit as st

st.set_page_config(page_title='Turbofan Health Monitor', page_icon='✈️', layout='wide', initial_sidebar_state='expanded')

try:
    import numpy as np
    import pandas as pd
    import plotly.express as px
except Exception as exc:
    st.error(f'Python dependency could not load: {exc}')
    st.code(f'{sys.executable} -m pip install -r requirements.txt', language='bash')
    st.exception(exc)
    st.stop()

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


# Presentation layer only. All model artifacts and inference logic are unchanged.
# Crimson is reserved for emphasis; neutral hues distinguish comparison series.
PALETTE = ['#9E2442', '#80715D', '#526E70', '#B87556', '#77748C', '#A19887']


def apply_ui():
    st.markdown("""
<style>
:root {color-scheme: light;}
[data-testid="stAppViewContainer"] {background: #FAF8F3;}
[data-testid="stHeader"] {background: #FAF8F3;}
[data-testid="stMainBlockContainer"], .block-container {max-width: 1300px; padding-top: 2.8rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {background: #F0EBE2; border-right: 1px solid #DFD7CB;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .1rem;}
[data-testid="stSidebar"] [role="radiogroup"] > label {padding: .62rem .55rem; border-left: 2px solid transparent; border-radius: 0; margin: 0;}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {background: #EAE3D8;}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {background: #FFFFFF; border-left-color: #9E2442;}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {font-weight: 600; color: #9E2442;}
[data-testid="stSidebar"] [role="radiogroup"] > label:focus-within {outline:2px solid #9E2442; outline-offset:2px;}
[data-testid="stMetric"] {background: #FFFFFF; border-top: 1px solid #D8D0C4; border-bottom: 1px solid #E8E1D7; border-radius: 0; padding: .85rem .95rem; min-height: 99px;}
[data-testid="stMetricLabel"] {color: #665F55;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; color: #25221F; font-size: clamp(1.15rem, 2.2vw, 2rem); font-weight: 500; letter-spacing: -.04em;}
[data-testid="stMetricValue"] > div {overflow: visible; text-overflow: initial; white-space: normal; overflow-wrap: anywhere;}
[data-testid="stPlotlyChart"] {background: #FFFFFF; border: 1px solid #E4DED4; border-radius: 3px; padding: .15rem; overflow: hidden;}
[data-testid="stDataFrame"], [data-testid="stFileUploaderDropzone"] {border-radius: 3px;}
[data-testid="stFileUploaderDropzone"] {background: #FFFFFF; border: 1px dashed #C7B9A7;}
.stButton button, .stDownloadButton button {border-radius: 3px; font-weight: 500;}
[data-testid="stTabs"] [role="tablist"] {gap: 1.5rem;}
[data-testid="stTabs"] [role="tab"] {padding: .7rem .15rem;}
[data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {font-weight: 550; letter-spacing: -.025em;}
.tm-brand {padding: .5rem 0 1.1rem; margin-bottom: 1rem; border-bottom: 1px solid #D8CFC0;}
.tm-brand strong {display:block; color:#2B2423; font-family:Georgia, 'Times New Roman', serif; font-size:1.75rem; line-height:1.15; letter-spacing:-.055em; font-weight:normal;}
.tm-brand small {display:block; color:#75695E; font-size:.78rem; margin-top:.38rem;}
.tm-mark {display:block; width:28px; height:3px; background:#9E2442; margin-bottom:.8rem;}
.tm-hero {padding:.25rem 0 1.45rem; margin-bottom:.6rem; border-bottom:1px solid #D8D0C4;}
.tm-eyebrow {color:#9E2442; font-size:.78rem; font-weight:600; margin-bottom:.8rem;}
.tm-hero h1 {font-family:Georgia, 'Times New Roman', serif; font-weight:400; font-size:clamp(2rem,3.4vw,3.2rem); color:#26221F; margin:0 0 .6rem; padding:0; line-height:1.12; letter-spacing:-.045em;}
.tm-hero p {color:#665F55; max-width:780px; margin:0 0 .75rem; line-height:1.6; font-size:.96rem;}
.tm-tags {display:flex; gap:.45rem 0; flex-wrap:wrap; color:#72695E; font-size:.78rem;}
.tm-tag + .tm-tag::before {content:' / '; color:#B5A998; margin:0 .65rem;}
.tm-flow {display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:0; margin:.6rem 0 1.2rem; background:#FFFFFF; border-top:1px solid #D8D0C4; border-bottom:1px solid #D8D0C4;}
.tm-step {padding:1.05rem .9rem; min-height:112px; border-left:1px solid #E4DED4;}
.tm-step:first-child {border-left:0;}
.tm-step b {display:block; color:#9E2442; font-family:Georgia, 'Times New Roman', serif; font-size:1.2rem; font-weight:400; margin-bottom:.35rem;}
.tm-step strong {display:block; color:#2B2423; font-size:.88rem; margin-bottom:.25rem;}
.tm-step small {color:#70675C; font-size:.77rem; line-height:1.45;}
.tm-facts {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); background:#F0EBE2; padding:1.05rem 0; border-top:1px solid #DFD7CB; border-bottom:1px solid #DFD7CB;}
.tm-facts div {padding:0 1.1rem; border-left:1px solid #D8CFC0;}
.tm-facts div:first-child {border:0;}
.tm-facts strong {display:block; font-family:Georgia, 'Times New Roman', serif; font-size:1.7rem; color:#2B2423; font-weight:400; line-height:1.2;}
.tm-facts span {font-size:.78rem; color:#665F55;}
.tm-footer {display:flex; justify-content:space-between; flex-wrap:wrap; gap:.6rem; color:#75695E; font-size:.78rem;}
@media (max-width: 800px) {.tm-flow {grid-template-columns:repeat(2,minmax(0,1fr));} .tm-facts {grid-template-columns:repeat(2,minmax(0,1fr)); gap:.9rem 0;} .tm-hero {padding-top:.25rem;} }
@media (max-width: 480px) {.tm-flow {grid-template-columns:1fr;} .tm-step {min-height:0; border-left:0; border-bottom:1px solid #E4DED4;} .tm-step:last-child {border-bottom:0;} }
</style>
""", unsafe_allow_html=True)


def page_header(section, title, description, tags=()):
    tag_html = ''.join(f'<span class="tm-tag">{escape(tag)}</span>' for tag in tags)
    st.markdown(f'''<div class="tm-hero">
<div class="tm-eyebrow">{escape(section.replace(" / ", " — "))}</div>
<h1>{escape(title)}</h1><p>{escape(description)}</p>
<div class="tm-tags">{tag_html}</div></div>''', unsafe_allow_html=True)


def architecture_panel():
    steps = [('Sensor history', 'FD001-compatible CSV'), ('Input validation', '16 required columns'),
             ('Feature engineering', '14 sensors + 14 slopes + cycle'),
             ('Frozen XGBoost', '400 trees · CPU inference'), ('RUL estimates', 'Charts & exports')]
    cards = ''.join(f'<div class="tm-step"><b>{i:02d}</b><strong>{escape(title)}</strong><small>{escape(detail)}</small></div>'
                    for i, (title, detail) in enumerate(steps, 1))
    st.markdown(f'<div class="tm-flow">{cards}</div>', unsafe_allow_html=True)


def show_chart(fig, **kwargs):
    # Presentation-only Plotly settings. Underlying values and traces are preserved.
    fig.update_layout(template='plotly_white', paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
                      font=dict(color='#4E4841', size=12, family='Arial, sans-serif'),
                      title_font=dict(size=16, color='#2B2423'),
                      margin=dict(l=45, r=24, t=60, b=45),
                      hoverlabel=dict(bgcolor='#FFFFFF', bordercolor='#C7B9A7', font_color='#2B2423'),
                      legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#665F55')),
                      colorway=PALETTE)
    fig.update_xaxes(gridcolor='#F0EBE2', zerolinecolor='#C7B9A7', automargin=True)
    fig.update_yaxes(gridcolor='#F0EBE2', zerolinecolor='#C7B9A7', automargin=True)
    st.plotly_chart(fig, theme=None, **kwargs)


apply_ui()
px.defaults.template = 'plotly_white'
px.defaults.color_discrete_sequence = PALETTE


@st.cache_resource
def load_backend():
    import inference
    return inference


def read_sensor_csv(payload):
    # pandas may silently rename duplicate headers; reject them before parsing.
    text = payload.decode('utf-8-sig')
    header = next(csv.reader(io.StringIO(text)), [])
    if not header:
        raise ValueError('CSV is empty or has no header.')
    if len(header) != len(set(header)):
        raise ValueError('Duplicate column names detected.')
    return pd.read_csv(io.StringIO(text))


def latest_predictions(trajectory):
    return (trajectory.sort_values(['unit', 'cycle'])
            .groupby('unit', sort=True).tail(1)
            .rename(columns={'cycle': 'observed_cycles'})
            [['unit', 'observed_cycles', 'predicted_RUL']]
            .reset_index(drop=True))


def download_csv(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode('utf-8'),
                       file_name=filename, mime='text/csv', key=key)


def load_bakeoff_results(path):
    """Read the original consolidated export and derive the MAE-ranked leaderboard."""
    trials = pd.read_csv(path)
    numeric = ['Trial', 'Mean_MAE', 'Std_MAE', 'Mean_RMSE', 'Std_RMSE',
               'NASA_Score_Per_Row', 'Evaluated_Rows']
    required = ['Model', 'Parameters', *numeric]
    missing = set(required) - set(trials.columns)
    if missing:
        raise ValueError(f'Missing bake-off columns: {sorted(missing)}')
    trials[numeric] = trials[numeric].apply(pd.to_numeric, errors='raise')
    expected = {'Linear Regression', 'KNN', 'Decision Tree', 'SVR', 'Random Forest', 'XGBoost'}
    if (len(trials) != 18 or set(trials.Model) != expected
            or trials.duplicated(['Model', 'Trial']).any()
            or not trials.groupby('Model').Trial.apply(lambda x: set(x) == {1, 2, 3}).all()
            or trials.Parameters.isna().any()
            or not np.isfinite(trials[numeric].to_numpy()).all()
            or not trials.Evaluated_Rows.eq(14553).all()
            or (trials.Mean_MAE <= 0).any()):
        raise ValueError('Expected 18 complete configurations with three trials per algorithm and 14,553 evaluated rows each.')
    trials = trials.sort_values(['Mean_MAE', 'Mean_RMSE', 'Trial']).reset_index(drop=True)
    board = trials.drop_duplicates('Model').drop(columns='Rank', errors='ignore').reset_index(drop=True)
    board.insert(0, 'Rank', range(1, len(board) + 1))
    return trials, board


with st.sidebar:
    st.markdown('<div class="tm-brand"><span class="tm-mark"></span><strong>Turbofan.</strong><small>Engine health monitor</small></div>', unsafe_allow_html=True)
    nav_labels = {'Overview': '01  Overview', 'RUL Prediction': '02  RUL Prediction',
                  'Sensor Analysis': '03  Sensor Analysis', 'Model Performance': '04  Model Performance',
                  'Live Monitoring': '05  Live Monitoring'}
    page = st.radio('Navigation', list(nav_labels), format_func=nav_labels.get, label_visibility='collapsed')
    st.divider()
    st.caption('NASA C-MAPSS FD001 · XGBoost')
    st.caption('Academic prototype · CPU inference')
    with st.expander('System diagnostics'):
        st.code(str(ROOT), language='text')
        st.caption(f'Python: {sys.version.split()[0]}')
        st.caption(f'Interpreter: {sys.executable}')
        for package in ['streamlit', 'plotly', 'numpy', 'pandas', 'scikit-learn', 'xgboost']:
            try:
                st.write(f'{package}: {metadata.version(package)}')
            except metadata.PackageNotFoundError:
                st.warning(f'{package}: not installed')
        for path in [
            ROOT / 'prototype' / 'inference.py',
            ROOT / 'models' / 'xgb_final.json',
            ROOT / 'models' / 'model_config.json',
            ROOT / 'data' / 'processed' / 'final_feature_config.json',
            RESULTS / 'inference' / 'samples' / 'single_engine_input.csv',
            RESULTS / 'inference' / 'samples' / 'batch_engine_input.csv',
            RESULTS / 'bakeoff' / 'all_configurations_summary.csv',
            RESULTS / 'bakeoff' / 'best_model_leaderboard.csv',
            RESULTS / 'test_metrics_final.json',
            RESULTS / 'test_predictions_final.csv',
            RESULTS / 'shap_feature_importance.csv',
        ]:
            status = 'OK' if path.is_file() else 'MISSING'
            st.text(f'{status}: {path.relative_to(ROOT)}')

def render_overview():
    page_header('01 / Overview', 'Turbofan Health Monitor',
                'Predictive Maintenance of Turbofan Engines Through Multivariate Sensor Data Analysis',
                ('NASA C-MAPSS FD001', 'Frozen XGBoost', 'Academic prototype'))
    st.subheader('Model benchmarks')
    cols = st.columns(4)
    try:
        metrics = json.loads((RESULTS / 'test_metrics_final.json').read_text())
        cols[0].metric('Official test MAE', f"{metrics['MAE']:.2f} cycles")
        cols[1].metric('Official test RMSE', f"{metrics['RMSE']:.2f} cycles")
        cols[2].metric('Official test NASA score', f"{metrics['NASA_score']:.1f}")
        test_caption = f"Official test evaluation: {metrics['n_engines']} engines, one cutoff per engine."
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning(f'Official test metrics unavailable: {exc}')
        test_caption = 'Official test metrics unavailable.'
    try:
        board = pd.read_csv(RESULTS / 'bakeoff' / 'best_model_leaderboard.csv')
        xgb = board.loc[board['Model'].eq('XGBoost')].iloc[0]
        cols[3].metric('Mean validation MAE', f"{xgb['Mean_MAE']:.3f} cycles")
    except (OSError, ValueError, KeyError, IndexError) as exc:
        st.warning(f'Bake-off leaderboard unavailable: {exc}')
    st.caption(test_caption + ' Validation uses five engine-grouped folds.')
    st.subheader('Experiment at a glance')
    facts = [('6', 'Regression algorithms'), ('18', 'Configurations'), ('90', 'Fold evaluations'), ('29', 'Input features')]
    st.markdown('<div class="tm-facts">' + ''.join(
        f'<div><strong>{value}</strong><span>{label}</span></div>' for value, label in facts
    ) + '</div>', unsafe_allow_html=True)
    st.subheader('System architecture')
    architecture_panel()
    st.info('Academic prototype trained on simulated FD001 data. Not certified for real aircraft maintenance.')

def render_prediction():
    page_header('02 / Inference', 'Remaining Useful Life Prediction',
                'Load complete sensor histories starting from cycle 1. Estimate remaining operating cycles with the frozen model.',
                ('CSV input', 'Single & batch prediction', '29 features'))
    try:
        backend = load_backend()
    except Exception as exc:
        st.error(f'Could not load the frozen inference backend: {exc}')
        st.exception(exc)
        st.stop()
    with st.expander('Required CSV format'):
        st.code(','.join(backend.REQUIRED_COLUMNS), language='text')
        st.write('Each engine must have positive integer unit and cycle values, continuous cycles starting at 1, and finite numeric sensor readings. Extra columns are ignored.')
    source = st.radio('Input source', ['Built-in single-engine sample', 'Built-in batch sample', 'Upload CSV'], horizontal=True)
    payload = None
    name = None
    if source == 'Upload CSV':
        upload = st.file_uploader('Upload FD001-compatible sensor histories', type=['csv'])
        if upload is not None:
            payload = upload.getvalue()
            name = upload.name
    else:
        name = 'single_engine_input.csv' if source == 'Built-in single-engine sample' else 'batch_engine_input.csv'
        try:
            payload = (backend.SAMPLE_DIR / name).read_bytes()
        except OSError as exc:
            st.error(f'Sample unavailable: {exc}')
        st.caption('Built-in samples are training-engine demonstrations, not official test results.')

    if payload is not None:
        signature = hashlib.sha256(payload).hexdigest()
        if st.session_state.get('prediction_signature') != signature:
            st.session_state.pop('prediction_result', None)
            st.session_state['prediction_signature'] = signature
        try:
            validated = backend.validate_input(read_sensor_csv(payload))
        except (ValueError, TypeError, UnicodeError, csv.Error, OverflowError) as exc:
            st.session_state.pop('prediction_result', None)
            st.error(f'Invalid input: {exc}')
            st.stop()
        st.session_state['sensor_history'] = validated.copy()
        st.session_state['sensor_history_name'] = name
        st.success(f'Validated {name}: {len(validated):,} observations, {validated.unit.nunique()} engine(s).')
        with st.expander('Preview validated input'):
            st.dataframe(validated.head(20), hide_index=True)
        if st.button('Predict RUL', type='primary'):
            st.session_state.pop('prediction_result', None)
            try:
                with st.spinner('Constructing features and predicting RUL...'):
                    trajectory = backend.predict_trajectory(validated)
                    latest = latest_predictions(trajectory)
                st.session_state['prediction_result'] = (trajectory, latest)
            except Exception as exc:
                st.error(f'Prediction failed: {exc}')
        if 'prediction_result' in st.session_state:
            trajectory, latest = st.session_state['prediction_result']
            st.subheader('Latest predictions')
            selected = st.selectbox('Select engine', latest['unit'].tolist())
            row = latest.loc[latest.unit.eq(selected)].iloc[0]
            cols = st.columns(3)
            cols[0].metric('Engine ID', str(int(row['unit'])))
            cols[1].metric('Observed cycles', int(row['observed_cycles']))
            cols[2].metric('Predicted RUL', f"{row['predicted_RUL']:.2f} cycles")
            curve = trajectory.loc[trajectory.unit.eq(selected)]
            fig = px.line(curve, x='cycle', y='predicted_RUL', markers=False,
                          labels={'cycle': 'Operating cycle', 'predicted_RUL': 'Predicted RUL (cycles)'},
                          title=f'Engine {selected} — RUL trajectory')
            fig.update_traces(line_color='#9E2442')
            show_chart(fig, use_container_width=True)
            st.subheader('Latest estimates — all engines')
            st.dataframe(latest.round(3), hide_index=True)
            st.caption('Raw model estimates; trajectories are not forced to be monotonic or clipped. No uncertainty interval or maintenance safety threshold is implied.')
            c1, c2 = st.columns(2)
            with c1:
                download_csv('Download latest predictions', latest, 'latest_rul_predictions.csv', 'latest_download')
            with c2:
                download_csv('Download complete trajectories', trajectory, 'rul_trajectories.csv', 'trajectory_download')
    else:
        st.info('Choose a sample or upload a CSV to begin.')

def render_sensor_analysis():
    page_header('03 / Diagnostics', 'Engine Sensor Analysis',
                'Explore the raw sensor measurements and the causal slope features used by the frozen model.',
                ('14 retained sensors', '80-cycle trailing window'))
    try:
        backend = load_backend()
    except Exception as exc:
        st.error(f'Could not load inference backend: {exc}')
        st.exception(exc)
        st.stop()

    sources = ['Built-in batch sample', 'Built-in single-engine sample', 'Upload CSV']
    if 'sensor_history' in st.session_state:
        sources.insert(0, 'Last validated prediction input')
    source = st.radio('Sensor data source', sources, key='sensor_source')
    history = None
    try:
        if source == 'Last validated prediction input':
            history = st.session_state['sensor_history'].copy()
            st.caption(f"Source: {st.session_state['sensor_history_name']}")
        elif source == 'Upload CSV':
            upload = st.file_uploader('Upload sensor history', type=['csv'], key='sensor_upload')
            if upload is not None:
                history = backend.validate_input(read_sensor_csv(upload.getvalue()))
        else:
            filename = 'batch_engine_input.csv' if source == 'Built-in batch sample' else 'single_engine_input.csv'
            history = backend.validate_input(read_sensor_csv((backend.SAMPLE_DIR / filename).read_bytes()))
            st.caption('Built-in sample: training-engine history, not official test data.')
    except (OSError, ValueError, TypeError, UnicodeError, csv.Error, OverflowError) as exc:
        st.error(f'Cannot read sensor history: {exc}')
        st.stop()
    if history is None:
        st.info('Upload a CSV to explore its sensor measurements.')
    else:
        engine = st.selectbox('Engine ID', sorted(history.unit.unique().tolist()), key='sensor_engine')
        data = history.loc[history.unit.eq(engine)].copy().reset_index(drop=True)
        sensor = st.selectbox('Sensor', backend.RAW_SENSORS, key='sensor_feature')
        cols = st.columns(3)
        cols[0].metric('Observed cycles', len(data))
        cols[1].metric('Latest reading', f"{data[sensor].iloc[-1]:.6g}")
        cols[2].metric('Selected sensor', sensor)
        fig = px.line(data, x='cycle', y=sensor, title=f'Engine {engine} — {sensor}',
                      labels={'cycle': 'Operating cycle', sensor: 'Sensor reading'})
        fig.update_traces(line_color='#9E2442')
        show_chart(fig, use_container_width=True)
        st.caption('Raw readings retain their original dataset units; different sensors are not directly comparable by magnitude.')
        if st.checkbox('Show the model’s trailing slope feature', value=True, key='sensor_slope'):
            try:
                features = backend.build_inference_features(data)
                slope = f'{sensor}_slope{backend.SLOPE_WINDOW}'
                fig = px.line(features, x='cycle', y=slope,
                              title=f'{sensor} — trailing least-squares slope',
                              labels={'cycle': 'Operating cycle', slope: 'Reading change per cycle'})
                fig.update_traces(line_color='#80715D')
                show_chart(fig, use_container_width=True)
                st.caption(f'Uses up to {backend.SLOPE_WINDOW} current and past cycles only; first-cycle slope is initialized to zero.')
            except Exception as exc:
                st.error(f'Feature construction failed: {exc}')
        if st.checkbox('Compare sensor trends on a common scale', key='sensor_compare'):
            chosen = st.multiselect('Sensors to compare', backend.RAW_SENSORS,
                                    default=backend.RAW_SENSORS[:3])
            if chosen:
                values = data[chosen].astype(float)
                spread = values.std(ddof=0).replace(0, 1)
                standardized = ((values - values.mean()) / spread).assign(cycle=data['cycle'])
                long = standardized.melt(id_vars='cycle', var_name='Sensor', value_name='Standardized reading')
                show_chart(px.line(long, x='cycle', y='Standardized reading', color='Sensor',
                                        title='Sensor trends — standardized for visualization'), use_container_width=True)
                st.caption('Standardization is for this chart only, using the selected history. It is not applied to the XGBoost inputs.')
        with st.expander('Selected engine sensor data'):
            st.dataframe(data, hide_index=True)
            download_csv('Download engine history', data, f'engine_{engine}_sensor_history.csv', 'sensor_download')

def render_performance():
    page_header('04 / Evaluation', 'Machine Learning Performance',
                'Compare saved Notebook 05 validation results and Notebook 06 official test evaluation. No training is performed here.',
                ('6 algorithms', '18 configurations', '90 fold evaluations'))
    tab_cv, tab_test, tab_shap = st.tabs(['18-trial bake-off', 'Official test results', 'SHAP explainability'])
    with tab_cv:
        try:
            trials, board = load_bakeoff_results(RESULTS / 'bakeoff' / 'all_configurations_summary.csv')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f'Bake-off results unavailable: {exc}. Run the consolidation/export cells in Notebook 05.')
        else:
            cols = st.columns(4)
            cols[0].metric('Algorithms', trials.Model.nunique())
            cols[1].metric('Configurations', len(trials))
            cols[2].metric('Fold evaluations', '90')
            cols[3].metric('Lowest mean MAE', f"{board.iloc[0]['Mean_MAE']:.3f} cycles")
            st.caption('5-fold GroupKFold, 80 training and 20 validation engines per fold; 14,553 scored observations per configuration (true RUL ≤ 145).')
            options = {'Mean MAE (cycles)': 'Mean_MAE', 'Mean RMSE (cycles)': 'Mean_RMSE',
                       'NASA score per row': 'NASA_Score_Per_Row'}
            metric = st.selectbox('Comparison metric', list(options), key='bakeoff_metric')
            col = options[metric]
            chart_data = trials.assign(Trial=trials.Trial.map(lambda t: f'Trial {t}'))
            fig = px.bar(chart_data, x='Model', y=col, color='Trial', barmode='group',
                         category_orders={'Model': board.Model.tolist(), 'Trial': ['Trial 1', 'Trial 2', 'Trial 3']},
                         labels={col: metric}, title='All 18 tested configurations',
                         hover_data=[k for k in ['Mean_MAE', 'Mean_RMSE', 'NASA_Score_Per_Row'] if k != col])
            show_chart(fig, use_container_width=True)
            st.caption('Lower is better for all three metrics. Model selection and ranking use mean MAE, regardless of the selected chart metric.')
            st.subheader('Best configuration per algorithm')
            columns = ['Rank', 'Model', 'Trial', 'Mean_MAE', 'Std_MAE', 'Mean_RMSE', 'Std_RMSE', 'NASA_Score_Per_Row']
            st.dataframe(board[columns].round(3), hide_index=True)
            fig = px.bar(board.sort_values('Mean_MAE', ascending=False), x='Mean_MAE', y='Model',
                         orientation='h', error_x='Std_MAE', title='Best configurations — MAE ± fold standard deviation',
                         labels={'Mean_MAE': 'Mean CV MAE (cycles)'})
            fig.update_traces(marker_color=['#9E2442' if model == 'XGBoost' else '#C5B8A5' for model in board.sort_values('Mean_MAE', ascending=False)['Model']])
            show_chart(fig, use_container_width=True)
            st.caption('Error bars show sample standard deviation across folds, not confidence intervals.')
            baseline = trials.loc[trials.Trial.eq(1), ['Model', 'Mean_MAE']].rename(columns={'Mean_MAE': 'Original MAE'})
            improvement = board[['Model', 'Trial', 'Mean_MAE']].rename(columns={'Mean_MAE': 'Best MAE'}).merge(baseline, on='Model', validate='one_to_one')
            improvement['MAE reduction (%)'] = 100 * (improvement['Original MAE'] - improvement['Best MAE']) / improvement['Original MAE']
            st.subheader('Original versus best tested configuration')
            st.dataframe(improvement.round(3), hide_index=True)
            st.subheader('Configuration details')
            choice = st.selectbox('Algorithm', board.Model.tolist(), key='bakeoff_algorithm')
            chosen = trials.loc[trials.Model.eq(choice)].sort_values('Trial')
            st.dataframe(chosen.drop(columns=['Parameters'], errors='ignore').round(3), hide_index=True)
            for row in chosen.itertuples(index=False):
                with st.expander(f'Trial {row.Trial} — parameters'):
                    try:
                        st.json(json.loads(row.Parameters))
                    except (ValueError, TypeError):
                        st.text(str(row.Parameters))
            download_csv('Download all 18 configurations', trials, 'all_configurations_summary.csv', 'all_trials_download')
            st.caption('Repeated configuration selection on the same folds may produce optimistic validation results; the 145-cycle threshold was informed by the official test-label range.')
    with tab_test:
        try:
            metrics = json.loads((RESULTS / 'test_metrics_final.json').read_text())
            cols = st.columns(4)
            cols[0].metric('MAE (cycles)', f"{metrics['MAE']:.2f}")
            cols[1].metric('RMSE (cycles)', f"{metrics['RMSE']:.2f}")
            cols[2].metric('NASA score', f"{metrics['NASA_score']:.1f}")
            cols[3].metric('Mean signed error', f"{metrics['mean_signed_error']:.2f}")
            st.caption(f"Frozen XGBoost Trial 1; {metrics['n_engines']} official test engines, one cutoff per engine. Not directly comparable to the multi-row validation scores.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f'Official test metrics unavailable: {exc}')
        try:
            test = pd.read_csv(RESULTS / 'test_predictions_final.csv')
            if len(test) != 100 or test.unit.nunique() != 100:
                raise ValueError('Expected one row for each of 100 official test engines.')
            fig = px.scatter(test, x='true_RUL', y='pred_RUL', hover_data=['unit'],
                             labels={'true_RUL': 'Actual RUL (cycles)', 'pred_RUL': 'Predicted RUL (cycles)'},
                             title='Official test — actual versus predicted RUL')
            low = min(test.true_RUL.min(), test.pred_RUL.min())
            high = max(test.true_RUL.max(), test.pred_RUL.max())
            fig.add_shape(type='line', x0=low, y0=low, x1=high, y1=high, line={'dash': 'dash', 'color': '#928474'})
            show_chart(fig, use_container_width=True)
            st.caption('The diagonal represents perfect predictions. Points above it overestimate RUL.')
            show_chart(px.histogram(test, x='error', nbins=20, title='Signed prediction errors',
                                         labels={'error': 'Predicted − actual RUL (cycles)'}), use_container_width=True)
            download_csv('Download official test predictions', test, 'test_predictions_final.csv', 'test_download')
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            st.warning(f'Official test prediction table unavailable: {exc}')
    with tab_shap:
        st.write('Global feature importance from the saved Notebook 06 SHAP analysis, not a new explanation for an uploaded engine.')
        try:
            shap = pd.read_csv(RESULTS / 'shap_feature_importance.csv', index_col=0)
            shap = shap.rename_axis('Feature').reset_index()
            shap['mean_absolute_shap'] = pd.to_numeric(shap['mean_absolute_shap'], errors='raise')
            if shap.empty or not np.isfinite(shap['mean_absolute_shap'].to_numpy()).all():
                raise ValueError('SHAP importance table is empty or contains non-finite values.')
            n = st.slider('Number of features', min_value=1, max_value=len(shap), value=min(15, len(shap))) if len(shap) > 1 else 1
            top = shap.nlargest(n, 'mean_absolute_shap').sort_values('mean_absolute_shap')
            show_chart(px.bar(top, x='mean_absolute_shap', y='Feature', orientation='h',
                                   title='Global SHAP importance', labels={'mean_absolute_shap': 'Mean absolute SHAP value'}), use_container_width=True)
            st.caption('Importance reflects influence on model predictions; it does not establish physical causation or prediction certainty.')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f'Saved SHAP importance unavailable: {exc}')

def prepare_replay(backend, history, engine):
    """Compute causal predictions once for the selected engine and verify alignment."""
    data = history.loc[history['unit'].eq(engine), backend.REQUIRED_COLUMNS].copy()
    data = backend.validate_input(data)
    trajectory = backend.predict_trajectory(data)
    keys = ['unit', 'cycle']
    if (len(trajectory) != len(data)
            or not np.array_equal(trajectory[keys].to_numpy(), data[keys].to_numpy())
            or not np.isfinite(trajectory['predicted_RUL'].to_numpy()).all()):
        raise ValueError('Replay predictions do not match the selected sensor history.')
    return data, trajectory


def advance_replay(position, length, speed, elapsed):
    """Advance by completed replay ticks; never move beyond the observed history."""
    ticks = max(0, int(elapsed))
    return min(length, position + ticks * speed), ticks


def render_live_monitoring():
    page_header('05 / Replay', 'Simulated Live Monitoring',
                'Replay recorded sensor measurements and follow causal RUL estimates as each observation arrives.',
                ('Historical replay', 'CPU inference', 'Not live telemetry'))
    st.info('Historical FD001 sensor replay, not live aircraft telemetry. Each displayed prediction uses only current and past observations. Not a maintenance authorization system.')
    backend = load_backend()
    sources = ['Built-in batch sample', 'Built-in single-engine sample', 'Upload CSV']
    if 'sensor_history' in st.session_state:
        sources.insert(0, 'Last validated prediction input')
    source = st.radio('Replay data source', sources, key='replay_source')
    try:
        if source == 'Last validated prediction input':
            history = backend.validate_input(st.session_state['sensor_history'])
            name = st.session_state.get('sensor_history_name', 'Last validated input')
        elif source == 'Upload CSV':
            upload = st.file_uploader('Upload FD001-compatible history', type=['csv'], key='replay_upload')
            if upload is None:
                if 'live_replay' in st.session_state:
                    st.session_state['live_replay']['playing'] = False
                st.info('Upload a CSV to start replay.')
                return
            history = backend.validate_input(read_sensor_csv(upload.getvalue()))
            name = upload.name
        else:
            name = 'batch_engine_input.csv' if source == 'Built-in batch sample' else 'single_engine_input.csv'
            history = backend.validate_input(read_sensor_csv((backend.SAMPLE_DIR / name).read_bytes()))
            st.caption('Built-in samples are training-engine demonstrations, not official test engines.')
    except (OSError, ValueError, TypeError, UnicodeError, csv.Error, OverflowError) as exc:
        if 'live_replay' in st.session_state:
            st.session_state['live_replay']['playing'] = False
        st.error(f'Cannot load replay input: {exc}')
        return

    engine = st.selectbox('Engine to monitor', sorted(history.unit.unique().tolist()), key='replay_engine')
    sensor = st.selectbox('Sensor to monitor', backend.RAW_SENSORS, key='replay_sensor', index=backend.RAW_SENSORS.index('sensor_11') if 'sensor_11' in backend.RAW_SENSORS else 0)
    speed = st.select_slider('Playback speed (cycles per second)', options=[1, 2, 5, 10, 20], value=5, key='replay_speed')
    subset = history.loc[history.unit.eq(engine), backend.REQUIRED_COLUMNS]
    signature = hashlib.sha256(subset.to_csv(index=False).encode('utf-8')).hexdigest()
    state = st.session_state.get('live_replay')
    if state is None or state['signature'] != signature:
        with st.spinner('Preparing causal RUL predictions...'):
            data, trajectory = prepare_replay(backend, history, engine)
        state = {'signature': signature, 'data': data, 'trajectory': trajectory,
                 'position': 1, 'playing': False, 'last_tick': time.monotonic(), 'speed': speed}
        st.session_state['live_replay'] = state
    data, trajectory = state['data'], state['trajectory']
    length = len(data)
    if state['speed'] != speed:
        state['speed'] = speed
        state['last_tick'] = time.monotonic()

    st.caption(f'Source: {name} · Engine {engine} · {length} recorded cycles available')
    controls = st.columns(5)
    if controls[0].button('Play', type='primary', disabled=state['playing'] or state['position'] >= length, key='replay_play'):
        state['playing'] = True
        state['last_tick'] = time.monotonic()
        st.rerun()
    if controls[1].button('Pause', disabled=not state['playing'], key='replay_pause'):
        state['playing'] = False
        st.rerun()
    if controls[2].button('Reset', key='replay_reset'):
        state.update(position=1, playing=False, last_tick=time.monotonic())
        st.rerun()
    if controls[3].button('Previous cycle', disabled=state['playing'] or state['position'] <= 1, key='replay_previous'):
        state['position'] = max(1, state['position'] - 1)
        st.rerun()
    if controls[4].button('Next cycle', disabled=state['playing'] or state['position'] >= length, key='replay_next'):
        state['position'] = min(length, state['position'] + 1)
        st.rerun()

    # A fragment refreshes only the monitoring display while playback is active.
    # It needs no extra package or blocking sleep loop.
    @st.fragment(run_every=1.0 if state['playing'] else None)
    def monitor_panel():
        if state['playing']:
            now = time.monotonic()
            position, ticks = advance_replay(state['position'], length, state['speed'], now - state['last_tick'])
            state['position'] = position
            state['last_tick'] += ticks
            if position >= length:
                state['playing'] = False
                st.rerun()
        position = state['position']
        visible_data = data.iloc[:position]
        visible_predictions = trajectory.iloc[:position]
        current = visible_predictions.iloc[-1]
        status = 'Replay complete' if position == length else ('Playing' if state['playing'] else 'Paused')
        st.progress(position / length, text=f'{status} · Cycle {position} of {length}')
        a, b, c, d = st.columns(4)
        a.metric('Engine ID', str(int(engine)))
        b.metric('Current cycle', int(current['cycle']))
        c.metric('Estimated RUL', f"{current['predicted_RUL']:.2f} cycles")
        d.metric(f'{sensor} reading', f'{visible_data[sensor].iloc[-1]:.6g}')
        if current['predicted_RUL'] < 0:
            st.warning('The raw model estimate is negative. It is displayed without clipping; it is not a physical remaining lifetime or a safety decision.')
        fig = px.line(visible_predictions, x='cycle', y='predicted_RUL', markers=True,
                      title='RUL estimates as observations arrive',
                      labels={'cycle': 'Operating cycle', 'predicted_RUL': 'Estimated RUL (cycles)'})
        fig.update_traces(line_color='#9E2442', marker_size=4)
        show_chart(fig, use_container_width=True, key='replay_rul_chart')
        fig = px.line(visible_data, x='cycle', y=sensor, markers=True,
                      title=f'{sensor} — revealed readings', labels={'cycle': 'Operating cycle', sensor: 'Sensor reading'})
        fig.update_traces(line_color='#80715D', marker_size=4)
        show_chart(fig, use_container_width=True, key='replay_sensor_chart')
        st.caption('Replay speed is illustrative, not physical time. RUL estimates need not decrease monotonically. No certified safety limits or confidence intervals are provided.')
        if not state['playing']:
            download_csv('Download revealed predictions', visible_predictions, f'engine_{engine}_replay_predictions.csv', 'replay_download')

    monitor_panel()


PAGES = {
    'Overview': render_overview,
    'RUL Prediction': render_prediction,
    'Sensor Analysis': render_sensor_analysis,
    'Model Performance': render_performance,
    'Live Monitoring': render_live_monitoring,
}
if page != 'Live Monitoring' and 'live_replay' in st.session_state:
    st.session_state['live_replay']['playing'] = False
try:
    PAGES[page]()
except Exception as exc:
    st.error(f'{page} could not render: {type(exc).__name__}: {exc}')
    st.info('Check System diagnostics in the sidebar, and install requirements using the same Python environment that runs Streamlit.')
    with st.expander('Technical error details', expanded=True):
        st.exception(exc)

st.divider()
st.markdown('<div class="tm-footer"><span>Raman · Jasleen · Lipisha | Manav Rachna University</span><span>FD001 · Academic research prototype</span></div>', unsafe_allow_html=True)
