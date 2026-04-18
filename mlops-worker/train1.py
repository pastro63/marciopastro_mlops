import argparse
import boto3
import pandas as pd
import io
import mlflow
import mlflow.sklearn
import os
import yaml
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from mlflow.client import MlflowClient


def get_s3_client():
    return boto3.client(
        's3',
        endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000"),
        region_name='us-east-1'
    )


def build_regressor(algorithm: str, params: dict):
    """Instancia o regressor com base no algoritmo declarado no contrato."""
    regressors = {
        'linear_regression':        LinearRegression,
        'ridge':                    Ridge,
        'lasso':                    Lasso,
        'decision_tree':            DecisionTreeRegressor,
        'random_forest':            RandomForestRegressor,
        'gradient_boosting':        GradientBoostingRegressor,
    }
    if algorithm not in regressors:
        raise ValueError(f"Algoritmo '{algorithm}' não suportado. Opções: {list(regressors)}")
    return regressors[algorithm](**params)


def compute_metrics(y_true, y_pred) -> dict:
    """Calcula RMSE, MAE e R² de uma só vez."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    return {'rmse': rmse, 'mae': mae, 'r2': r2}


def challenger_wins(metric: str, challenger_val: float, champion_val: float) -> bool:
    """
    Para regressão, menor RMSE/MAE é melhor; maior R² é melhor.
    Retorna True se o desafiante for igual ou melhor que o campeão.
    """
    if metric in ('rmse', 'mae'):
        return challenger_val <= champion_val
    return challenger_val >= champion_val   # r2


def train_contract(contract_key: str):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-server:5000"))
    s3_client = get_s3_client()

    print(f"=== Worker Iniciado para Processar Pipeline: {contract_key} ===")
    contract = yaml.safe_load(
        s3_client.get_object(Bucket='model-contracts', Key=contract_key)['Body'].read()
    )

    model_name   = contract['metadata']['name']
    target_col   = contract['label']['column']
    alg          = contract['model']['algorithm']
    params       = contract['model']['hyperparameters']
    target_metric = contract['problem']['target_metric']

    mlflow.set_experiment(model_name)

    # ------------------------------------------------------------------
    # 1. Carrega dados da Trusted Layer (já com encoding aplicado pelo curador)
    # ------------------------------------------------------------------
    print("Extraindo features curadas da Feature Store Offline (Trusted Layer)...")
    table_name = contract['data']['file_name'].replace('.csv', '')
    data_resp  = s3_client.get_object(Bucket='trusted', Key=f"{table_name}/{table_name}_trusted.parquet")
    df         = pd.read_parquet(io.BytesIO(data_resp['Body'].read()))

    # Remove coluna de controle adicionada pelo curador
    df.drop(columns=['ingestion_date'], errors='ignore', inplace=True)

    y = df[target_col]
    X = df.drop(columns=[target_col])

    # ------------------------------------------------------------------
    # 2. Feature scoping — apenas features numéricas declaradas no contrato
    #    (categóricas já foram encoded pelo curador e chegam como int/float)
    # ------------------------------------------------------------------
    contract_feature_names = [f['name'] for f in contract['features']]

    # Colunas OHE geradas pelo curador (ex: region_northwest, region_southeast...)
    ohe_cols = [c for c in X.columns if any(
        c.startswith(f['name'] + '_')
        for f in contract['features']
        if f.get('encoding') == 'onehot'
    )]

    # Label-encoded e numéricas originais → sufixo _enc ou nome direto
    label_enc_cols = [
        f"{f['name']}_enc"
        for f in contract['features']
        if f.get('encoding') == 'label' and f"{f['name']}_enc" in X.columns
    ]
    numeric_cols = [
        f['name'] for f in contract['features']
        if f['dtype'] in ('float', 'int') and f['name'] in X.columns
    ]

    feature_cols = numeric_cols + label_enc_cols + ohe_cols
    X = X[feature_cols]

    print(f"Features selecionadas ({len(feature_cols)}): {feature_cols}")

    # ------------------------------------------------------------------
    # 3. Preprocessor — apenas StandardScaler nas numéricas originais
    #    (encoded já são inteiros; OHE já são 0/1)
    # ------------------------------------------------------------------
    scale_cols = [
        f['name'] for f in contract['features']
        if f['dtype'] in ('float', 'int')
        and f.get('transformations') and 'standard_scaler' in f['transformations']
        and f['name'] in X.columns
    ]

    transformers = []
    if scale_cols:
        num_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler',  StandardScaler()),
        ])
        transformers.append(('num', num_pipeline, scale_cols))

    passthrough_cols = [c for c in feature_cols if c not in scale_cols]
    if passthrough_cols:
        transformers.append(('pass', 'passthrough', passthrough_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    # ------------------------------------------------------------------
    # 4. Pipeline: preprocessor + regressor
    # ------------------------------------------------------------------
    regressor = build_regressor(alg, params)
    pipeline  = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor',    regressor),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=contract['data']['splits']['test'],
        random_state=42
    )

    # ------------------------------------------------------------------
    # 5. Treino + rastreamento MLflow
    # ------------------------------------------------------------------
    with mlflow.start_run(run_name=f"WorkerExecution_{contract['metadata']['version']}") as run:
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics = compute_metrics(y_test, predictions)
        print(f"Métricas — RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f}")

        mlflow.log_metrics(metrics)
        mlflow.log_param("algoritmo_engine", alg)
        mlflow.log_param("features_usadas", feature_cols)
        mlflow.log_params(params)

        mlflow.sklearn.log_model(pipeline, "pipeline_scikit_learn_completo")

        # --------------------------------------------------------------
        # 6. Champion vs Challenger — adaptado para minimizar RMSE/MAE
        # --------------------------------------------------------------
        print("--- Iniciando Duelo Shadow / Champion ---")
        client    = MlflowClient()
        model_uri = f"runs:/{run.info.run_id}/pipeline_scikit_learn_completo"
        model_details = mlflow.register_model(model_uri=model_uri, name=model_name)

        challenger_score = metrics[target_metric]

        try:
            champion_info  = client.get_model_version_by_alias(name=model_name, alias="Champion")
            champion_run   = client.get_run(champion_info.run_id)
            champion_score = champion_run.data.metrics.get(target_metric, float('inf'))

            print(f"{target_metric.upper()} Campeão (produção):   {champion_score:.4f}")
            print(f"{target_metric.upper()} Desafiante (agora):   {challenger_score:.4f}")

            if challenger_wins(target_metric, challenger_score, champion_score):
                print("DESAFIANTE VENCEU! Deploy liberado para nova subida.")
                client.set_registered_model_alias(name=model_name, alias="Champion", version=model_details.version)
                client.set_model_version_tag(name=model_name, version=model_details.version,
                                             key="Stage", value="Promoted-via-Airflow-Worker")
            else:
                print("Campeão mantido. Desafiante arquivado sem deploy.")
                client.set_registered_model_alias(name=model_name, alias="Challenger", version=model_details.version)
                client.set_model_version_tag(name=model_name, version=model_details.version,
                                             key="Stage", value="Rejected-Bad-Score")

        except Exception:
            print("Primeiro modelo registrado! Coroado como Campeão Zero.")
            client.set_registered_model_alias(name=model_name, alias="Champion", version=model_details.version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MLOps Worker Trainer — Regressão')
    parser.add_argument('--contract', type=str, required=True, help='Nome do contrato YAML no MinIO')
    args = parser.parse_args()

    train_contract(args.contract)
    