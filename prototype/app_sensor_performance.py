"""Turbofan Health Monitor — local Streamlit prototype, sensor analysis and model performance milestone."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'

st.set_page_config(page_title='Turbofan Health Monitor', page_icon='✈️', layout='wide')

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
    st.title('✈️ Turbofan')
    st.caption('Predictive Maintenance System')
    page = st.radio('Navigation', ['Overview', 'RUL Prediction', 'Sensor Analysis', 'Model Performance'])
    st.divider()
    st.caption('NASA C-MAPSS FD001 · XGBoost')
    st.caption('Academic prototype · CPU inference')

if page == 'Overview':
    st.title('Turbofan Health Monitor')
    st.write('Predictive Maintenance of Turbofan Engines Through Multivariate Sensor Data Analysis')
    st.subheader('Frozen model benchmarks')
    try:
        metrics = json.loads((RESULTS / 'test_metrics_final.json').read_text())
        cols = st.columns(3)
        cols[0].metric('Official test MAE', f"{metrics['MAE']:.2f} cycles")
        cols[1].metric('Official test RMSE', f"{metrics['RMSE']:.2f} cycles")
        cols[2].metric('Official test NASA score', f"{metrics['NASA_score']:.1f}")
        st.caption(f"Official test evaluation: {metrics['n_engines']} engines, one cutoff per engine.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning(f'Official test metrics unavailable: {exc}')
    try:
        board = pd.read_csv(RESULTS / 'bakeoff' / 'best_model_leaderboard.csv')
        xgb = board.loc[board['Model'].eq('XGBoost')].iloc[0]
        st.metric('XGBoost mean validation MAE', f"{xgb['Mean_MAE']:.3f} cycles")
    except (OSError, ValueError, KeyError, IndexError) as exc:
        st.warning(f'Bake-off leaderboard unavailable: {exc}')
    st.subheader('Project statistics')
    for col, label, number in zip(st.columns(4), ['ML algorithms', 'Configurations', 'Fold evaluations', 'Input features'], [6, 18, 90, 29]):
        col.metric(label, number)
    st.subheader('System architecture')
    st.graphviz_chart('digraph { rankdir=LR; node [shape=box, style=rounded]; A [label="Sensor history"]; B [label="Validate input"]; C [label="29 features"]; D [label="XGBoost"]; E [label="RUL estimates"]; A -> B -> C -> D -> E; }')
    st.info('Academic prototype trained on simulated FD001 data. Not certified for real aircraft maintenance.')

elif page == 'RUL Prediction':
    st.title('Remaining Useful Life Prediction')
    st.write('Load complete sensor histories starting from cycle 1. The frozen model predicts remaining operating cycles for each observed cycle.')
    try:
        backend = load_backend()
    except Exception as exc:
        st.error(f'Could not load the frozen inference backend: {exc}')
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
            st.dataframe(latest.round(3), hide_index=True)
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
            fig.update_traces(line_color='#38BDF8')
            st.plotly_chart(fig, use_container_width=True)
            st.caption('Raw model estimates; trajectories are not forced to be monotonic or clipped. No uncertainty interval or maintenance safety threshold is implied.')
            c1, c2 = st.columns(2)
            with c1:
                download_csv('Download latest predictions', latest, 'latest_rul_predictions.csv', 'latest_download')
            with c2:
                download_csv('Download complete trajectories', trajectory, 'rul_trajectories.csv', 'trajectory_download')
    else:
        st.info('Choose a sample or upload a CSV to begin.')

elif page == 'Sensor Analysis':
    st.title('Engine Sensor Analysis')
    st.write('Explore the raw sensor measurements and the causal slope features used by the frozen model.')
    try:
        backend = load_backend()
    except Exception as exc:
        st.error(f'Could not load inference backend: {exc}')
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
        fig.update_traces(line_color='#38BDF8')
        st.plotly_chart(fig, use_container_width=True)
        st.caption('Raw readings retain their original dataset units; different sensors are not directly comparable by magnitude.')
        if st.checkbox('Show the model’s trailing slope feature', value=True, key='sensor_slope'):
            try:
                features = backend.build_inference_features(data)
                slope = f'{sensor}_slope{backend.SLOPE_WINDOW}'
                fig = px.line(features, x='cycle', y=slope,
                              title=f'{sensor} — trailing least-squares slope',
                              labels={'cycle': 'Operating cycle', slope: 'Reading change per cycle'})
                fig.update_traces(line_color='#F59E0B')
                st.plotly_chart(fig, use_container_width=True)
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
                st.plotly_chart(px.line(long, x='cycle', y='Standardized reading', color='Sensor',
                                        title='Sensor trends — standardized for visualization'), use_container_width=True)
                st.caption('Standardization is for this chart only, using the selected history. It is not applied to the XGBoost inputs.')
        with st.expander('Selected engine sensor data'):
            st.dataframe(data, hide_index=True)
            download_csv('Download engine history', data, f'engine_{engine}_sensor_history.csv', 'sensor_download')

elif page == 'Model Performance':
    st.title('Machine Learning Performance')
    st.write('Compare the saved Notebook 05 validation results and Notebook 06 official test evaluation. No training is performed here.')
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
                         hover_data=['Mean_MAE', 'Mean_RMSE', 'NASA_Score_Per_Row'])
            st.plotly_chart(fig, use_container_width=True)
            st.caption('Lower is better for all three metrics. Model selection and ranking use mean MAE, regardless of the selected chart metric.')
            st.subheader('Best configuration per algorithm')
            columns = ['Rank', 'Model', 'Trial', 'Mean_MAE', 'Std_MAE', 'Mean_RMSE', 'Std_RMSE', 'NASA_Score_Per_Row']
            st.dataframe(board[columns].round(3), hide_index=True)
            fig = px.bar(board.sort_values('Mean_MAE', ascending=False), x='Mean_MAE', y='Model',
                         orientation='h', error_x='Std_MAE', title='Best configurations — MAE ± fold standard deviation',
                         labels={'Mean_MAE': 'Mean CV MAE (cycles)'})
            st.plotly_chart(fig, use_container_width=True)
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
            fig.add_shape(type='line', x0=low, y0=low, x1=high, y1=high, line={'dash': 'dash', 'color': '#94A3B8'})
            st.plotly_chart(fig, use_container_width=True)
            st.caption('The diagonal represents perfect predictions. Points above it overestimate RUL.')
            st.plotly_chart(px.histogram(test, x='error', nbins=20, title='Signed prediction errors',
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
            n = st.slider('Number of features', min_value=1, max_value=len(shap), value=min(15, len(shap)))
            top = shap.nlargest(n, 'mean_absolute_shap').sort_values('mean_absolute_shap')
            st.plotly_chart(px.bar(top, x='mean_absolute_shap', y='Feature', orientation='h',
                                   title='Global SHAP importance', labels={'mean_absolute_shap': 'Mean absolute SHAP value'}), use_container_width=True)
            st.caption('Importance reflects influence on model predictions; it does not establish physical causation or prediction certainty.')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f'Saved SHAP importance unavailable: {exc}')

st.divider()
st.caption('Developed by Raman, Jasleen and Lipisha | Manav Rachna University')
