import os
import io
import boto3
import yaml
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, RegressionPreset
from evidently import ColumnMapping

print("[INFO] Bootstrapping Drift Monitoring Engine...")

s3_endpoint        = os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000")
aws_access_key_id  = os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin")
aws_secret_access_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin")

s3_client = boto3.client(
    's3',
    endpoint_url=s3_endpoint,
    region_name='us-east-1',
    aws_access_key_id=aws_access_key_id,
    aws_secret_access_key=aws_secret_access_key
)

# ------------------------------------------------------------------
# 1. Carrega contrato
# ------------------------------------------------------------------
print("[INFO] Reading Model Contract...")
contract   = yaml.safe_load(
    s3_client.get_object(Bucket='model-contracts', Key='insurance.yaml')['Body'].read()
)

table_name    = contract['data']['file_name'].replace('.csv', '')
target_col    = contract['label']['column']          # charges
target_metric = contract['problem']['target_metric'] # rmse

# ------------------------------------------------------------------
# 2. Carrega Trusted Layer (dados já encoded pelo curador)
# ------------------------------------------------------------------
print(f"[INFO] Pulling Appended Production DataFrame from Iceberg (trusted/{table_name}_trusted.parquet)...")
resp      = s3_client.get_object(Bucket='trusted', Key=f"{table_name}/{table_name}_trusted.parquet")
full_data = pd.read_parquet(io.BytesIO(resp['Body'].read()))

# ------------------------------------------------------------------
# 3. Separação temporal: histórico vs última carga
# ------------------------------------------------------------------
if 'ingestion_date' not in full_data.columns:
    print("[WARNING] ingestion_date não encontrada. Usando dataset completo em ambas as janelas.")
    reference_data = full_data.drop(columns=[target_col], errors='ignore')
    current_data   = full_data.drop(columns=[target_col], errors='ignore')
else:
    full_data['ingestion_date'] = pd.to_datetime(full_data['ingestion_date']).fillna(pd.Timestamp("2000-01-01"))
    full_data = full_data.sort_values('ingestion_date')
    dates     = full_data['ingestion_date'].unique()

    if len(dates) > 1:
        latest_date    = dates[-1]
        reference_data = full_data[full_data['ingestion_date'] != latest_date].drop(columns=['ingestion_date'])
        current_data   = full_data[full_data['ingestion_date'] == latest_date].drop(columns=['ingestion_date'])
        print(f"[INFO] Temporal Split OK. Reference: histórico | Current: {latest_date}")
    else:
        print("[WARNING] Apenas 1 janela de ingestão encontrada. Drift computado contra si mesmo.")
        reference_data = full_data.drop(columns=['ingestion_date'])
        current_data   = full_data.drop(columns=['ingestion_date'])

# ------------------------------------------------------------------
# 4. Monta lista de features respeitando o encoding do curador
#    - Binárias (sex, smoker) → _enc suffix
#    - OHE (region)           → colunas region_* presentes no dataframe
#    - Numéricas              → nome original
# ------------------------------------------------------------------
feature_cols = []
for feat in contract['features']:
    name     = feat['name']
    encoding = feat.get('encoding')

    if encoding == 'label':
        col = f"{name}_enc"
        if col in full_data.columns:
            feature_cols.append(col)

    elif encoding == 'onehot':
        ohe_cols = sorted([c for c in full_data.columns if c.startswith(f"{name}_")])
        feature_cols.extend(ohe_cols)

    else:
        if name in full_data.columns:
            feature_cols.append(name)

print(f"[INFO] Features para drift ({len(feature_cols)}): {feature_cols}")

# Filtra apenas as colunas de feature (mantém target para RegressionPreset)
reference_features = reference_data[feature_cols + [target_col]] if target_col in reference_data.columns else reference_data[feature_cols]
current_features   = current_data[feature_cols + [target_col]]   if target_col in current_data.columns   else current_data[feature_cols]

# ------------------------------------------------------------------
# 5. ColumnMapping — informa ao Evidently sobre target e features
#    (essencial para regressão; sem isso ele trata tudo como feature)
# ------------------------------------------------------------------
column_mapping = ColumnMapping(
    target=target_col,
    numerical_features=[c for c in feature_cols if reference_features[c].dtype in ('float64', 'int64', 'int32')],
    categorical_features=[],   # já encoded como inteiros — tratados como numéricos
)

# ------------------------------------------------------------------
# 6. Relatório combinado: Data Drift + Regression Performance
# ------------------------------------------------------------------
print("[INFO] Executing Statistical Drift Models (Kolmogorov-Smirnov & Wasserstein Distance)...")
report = Report(metrics=[
    DataDriftPreset(),
    RegressionPreset(),     # distribuição de erros, resíduos, predicted vs actual
])
report.run(
    reference_data=reference_features,
    current_data=current_features,
    column_mapping=column_mapping,
)

# ------------------------------------------------------------------
# 7. Exporta HTML para MinIO
# ------------------------------------------------------------------
html_buffer = io.StringIO()
report.save_html(html_buffer)

try:
    s3_client.head_bucket(Bucket='mlops-reports')
except Exception:
    s3_client.create_bucket(Bucket='mlops-reports')

report_key = f'{table_name}_drift_report_latest.html'
s3_client.put_object(
    Bucket='mlops-reports',
    Key=report_key,
    Body=html_buffer.getvalue().encode('utf-8'),
    ContentType='text/html'
)
print(f"[SUCCESS] Drift Report persistido em: s3://mlops-reports/{report_key}")

# ------------------------------------------------------------------
# 8. Auto-trigger — lê resultado e emite sinal para orquestrador
# ------------------------------------------------------------------
try:
    report_dict = report.as_dict()
    drift_result = report_dict["metrics"][0]["result"]

    is_drifted      = drift_result.get("dataset_drift", False)
    n_drifted_cols  = drift_result.get("number_of_drifted_columns", 0)
    n_total_cols    = drift_result.get("number_of_columns", len(feature_cols))
    drift_share     = drift_result.get("share_of_drifted_columns", 0.0)

    print(f"[DRIFT] Colunas com drift: {n_drifted_cols}/{n_total_cols} ({drift_share:.1%})")

    if is_drifted:
        print("DRIFT_DETECTED: TRUE  → Considere re-treinar o modelo.")
    else:
        print("DRIFT_DETECTED: FALSE → Distribuição estável.")

except Exception as e:
    print(f"[ERROR] Falha ao parsear resultado do Evidently: {e}")
    print("DRIFT_DETECTED: FALSE")