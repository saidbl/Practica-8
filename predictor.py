
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.base import clone  
2
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    _HAS_HGBR = True
except Exception:
    _HAS_HGBR = False


def mape(y_true, y_pred, eps=1e-6):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > eps
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / np.abs(y_true[mask]))) * 100.0)


def rmse_from_mse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def detectar_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    time_col = None

    for col in tmp.columns:
        lower = col.lower()
        if any(k in lower for k in ["fecha_hora", "datetime", "timestamp", "fecha hora", "fechahora"]):
            time_col = col
            break

    if time_col is None:
        fecha_col = None
        hora_col = None
        for col in tmp.columns:
            lower = col.lower()
            if "fecha" in lower and "hora" not in lower:
                fecha_col = col if fecha_col is None else fecha_col
            if "hora" in lower and "fecha" not in lower:
                hora_col = col if hora_col is None else hora_col
        if fecha_col is not None and hora_col is not None:
            try:
                tmp["timestamp"] = pd.to_datetime(
                    tmp[fecha_col].astype(str) + " " + tmp[hora_col].astype(str),
                    errors="coerce"
                )
                time_col = "timestamp"
            except Exception:
                time_col = None

    if time_col is None:
        parsed = None
        for col in tmp.columns:
            try:
                candidate = pd.to_datetime(tmp[col], errors="raise")
                parsed = candidate
                time_col = col
                break
            except Exception:
                continue
        if parsed is not None:
            tmp[time_col] = parsed

    if time_col is None:
        base = pd.Timestamp.now().floor("h")  
        tmp["timestamp"] = pd.date_range(end=base, periods=len(tmp), freq="h")
        time_col = "timestamp"

    tmp[time_col] = pd.to_datetime(tmp[time_col], errors="coerce")
    tmp = tmp.sort_values(time_col).dropna(subset=[time_col]).reset_index(drop=True)
    tmp = tmp.groupby(tmp[time_col]).mean(numeric_only=True).reset_index().rename(columns={time_col: "timestamp"})
    tmp.set_index("timestamp", inplace=True)
    return tmp


def construir_features(df: pd.DataFrame, lags=(1, 2, 3, 24, 48)) -> pd.DataFrame:
    tmp = df.copy()
    num_cols = tmp.select_dtypes(include=[np.number]).columns.tolist()

    # Rezagos
    for c in num_cols:
        for L in lags:
            tmp[f"{c}_lag{L}"] = tmp[c].shift(L)

    tmp["hora"] = tmp.index.hour
    tmp["dia_semana"] = tmp.index.dayofweek
    tmp["mes"] = tmp.index.month

    tmp["hora_sin"] = np.sin(2 * np.pi * tmp["hora"] / 24.0)
    tmp["hora_cos"] = np.cos(2 * np.pi * tmp["hora"] / 24.0)
    return tmp


def split_train_val(df: pd.DataFrame, ratio=0.8):
    n = len(df)
    idx = int(n * ratio)
    return df.iloc[:idx], df.iloc[idx:]


def entrenar_y_evaluar_por_variable(train_df, target, X_cols, modelos_candidatos):

    tr, val = split_train_val(train_df, ratio=0.8)
    X_tr, y_tr = tr[X_cols], tr[target]
    X_val, y_val = val[X_cols], val[target]

    resultados = []
    mejor = None
    mejor_mae = np.inf
    y_val_pred_mejor = None

    for name, model in modelos_candidatos.items():
        m = clone(model)  
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_val)

        mae = float(mean_absolute_error(y_val, y_pred))
        rmse = rmse_from_mse(y_val, y_pred)
        mp = mape(y_val, y_pred)

        resultados.append({"modelo": name, "MAE": mae, "RMSE": rmse, "MAPE(%)": mp})

        if mae < mejor_mae:
            mejor_mae = mae
            mejor = (name, m) 
            y_val_pred_mejor = y_pred

    res_df = pd.DataFrame(resultados).sort_values("MAE")
    return mejor, res_df, (y_val.index, y_val.values, y_val_pred_mejor)


def pronosticar_recursivo(feat_df: pd.DataFrame, modelos: dict, X_cols: list, horizon_hours=8, lags=(1, 2, 3, 24, 48)):
    orig_num = [c for c in feat_df.columns if c not in X_cols]
    orig_num = [c for c in orig_num if c in feat_df.select_dtypes(include=[np.number]).columns]
    orig_num = [c for c in orig_num if not any(c.endswith(f"_lag{L}") for L in lags)
                and c not in ["hora", "dia_semana", "mes", "hora_sin", "hora_cos"]]

    history_end = feat_df.index.max()
    future_index = pd.date_range(start=history_end + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")

    work_df = feat_df.copy()
    forecasts = pd.DataFrame(index=future_index, columns=orig_num, dtype=float)

    feat_means = feat_df[X_cols].mean()

    for t in future_index:
        row_feats = {}

        for c in orig_num:
            for L in lags:
                lag_time = t - pd.Timedelta(hours=L)
                key = f"{c}_lag{L}"
                if key in X_cols:
                    row_feats[key] = work_df.loc[lag_time, c] if lag_time in work_df.index else np.nan

        row_feats["hora"] = t.hour if "hora" in X_cols else None
        row_feats["dia_semana"] = t.dayofweek if "dia_semana" in X_cols else None
        row_feats["mes"] = t.month if "mes" in X_cols else None
        if "hora_sin" in X_cols:
            row_feats["hora_sin"] = np.sin(2 * np.pi * t.hour / 24.0)
        if "hora_cos" in X_cols:
            row_feats["hora_cos"] = np.cos(2 * np.pi * t.hour / 24.0)

        x_row = {col: (row_feats[col] if not pd.isna(row_feats.get(col, np.nan)) else feat_means.get(col, 0.0))
                 for col in X_cols}
        X_future = pd.DataFrame([x_row], columns=X_cols)  

        for target, (best_name, model) in modelos.items():
            y_hat = float(model.predict(X_future)[0])
            forecasts.loc[t, target] = y_hat

        for target in modelos.keys():
            work_df.loc[t, target] = forecasts.loc[t, target]

    forecasts.index.name = "timestamp"  
    return forecasts


def graficar_validacion(idx, y_true, y_pred, var, outdir: Path):
    plt.figure(figsize=(9, 3.2))
    plt.plot(idx, y_true, label="Real")
    plt.plot(idx, y_pred, label="Predicción")
    plt.title(f"Validación: {var} (real vs. predicho)")
    plt.xlabel("Tiempo")
    plt.ylabel(var)
    plt.legend()
    plt.tight_layout()
    path = outdir / f"validacion_{var}.png"
    plt.savefig(path, dpi=130)
    plt.close()
    return str(path)


def graficar_hist_forecast(df, forecasts, var, outdir: Path, window=48):
    hist = df[[var]].iloc[-window:].copy()
    plt.figure(figsize=(9, 3.2))
    plt.plot(hist.index, hist[var], label="Histórico")
    plt.plot(forecasts.index, forecasts[var], linestyle="--", marker="o", label="Pronóstico")
    plt.title(f"{var}: últimas {min(window, len(df))} h + {len(forecasts)} h forecast")
    plt.xlabel("Tiempo")
    plt.ylabel(var)
    plt.legend()
    plt.tight_layout()
    path = outdir / f"hist_forecast_{var}.png"
    plt.savefig(path, dpi=130)
    plt.close()
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="cdmx_datos_horarios.csv", help="Ruta al CSV de entrada.")
    ap.add_argument("--h", type=int, default=8, help="Horizonte de pronóstico (horas, mínimo 4).")
    ap.add_argument("--out", type=str, default="pronostico_horas.csv", help="CSV de salida con el pronóstico.")
    ap.add_argument("--plots_dir", type=str, default="plots_pred", help="Carpeta para guardar las gráficas.")
    args = ap.parse_args()

    assert args.h >= 4, "El horizonte debe ser al menos 4 horas."

    df_raw = pd.read_csv(args.csv)
    df = detectar_timestamp(df_raw)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError("No hay columnas numéricas en el CSV.")

    lags = (1, 2, 3, 24, 48)
    feat_df = construir_features(df, lags=lags)
    train_df = feat_df.dropna().copy()
    if len(train_df) < 50:
        print("ADVERTENCIA: pocos datos completos para rezagos; resultados pueden ser inestables.")

    modelos_candidatos = {
        "GBR": GradientBoostingRegressor(random_state=42),
        "RF": RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1),
    }
    if _HAS_HGBR:
        modelos_candidatos["HGBR"] = HistGradientBoostingRegressor(random_state=42)

    X_cols = [c for c in train_df.columns if c not in num_cols]
    mejores = {}
    resumen_metricas = {}
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== ENTRENAMIENTO Y VALIDACIÓN ===")
    for var in num_cols:
        (best_name, best_model), res_df, (idx_val, y_val, y_val_pred) = entrenar_y_evaluar_por_variable(
            train_df, var, X_cols, modelos_candidatos
        )
        mejores[var] = (best_name, best_model)
        resumen_metricas[var] = res_df.to_dict(orient="records")

        print(f"\nVariable: {var}")
        print(res_df.to_string(index=False))

        graficar_validacion(idx_val, y_val, y_val_pred, var, plots_dir)

    forecasts = pronosticar_recursivo(feat_df, mejores, X_cols, horizon_hours=args.h, lags=lags)
    forecasts.to_csv(args.out, index_label="timestamp")

    for var in num_cols:
        graficar_hist_forecast(df, forecasts, var, plots_dir, window=48)

    summary = {
        "variables": num_cols,
        "h": int(args.h),
        "mejores_modelos": {k: v[0] for k, v in mejores.items()},
        "metricas_validacion": resumen_metricas,
        "salida_csv": args.out,
        "plots_dir": str(plots_dir),
    }
    Path("resumen_metricas.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== RESUMEN DE MODELOS GANADORES POR VARIABLE ===")
    for var, (name, _) in mejores.items():
        print(f"{var}: {name}")

    print(f"\nPronóstico guardado en: {args.out}")
    print(f"Gráficas guardadas en: {plots_dir}/ (validacion_* y hist_forecast_*)")
    print("Métricas detalladas guardadas en: resumen_metricas.json")

    print("\n=== PRONÓSTICO (próximas {} horas) ===".format(args.h))
    forecasts.index.name = "timestamp"  
    preview = (
        forecasts
        .round(3)
        .rename_axis("timestamp")
        .reset_index()
    )
    preview.insert(0, "hora", pd.to_datetime(preview["timestamp"]).dt.strftime("%Y-%m-%d %H:%M"))
    preview = preview.drop(columns=["timestamp"])
    print(preview.to_string(index=False))
    print("\n=== PRONÓSTICO DETALLADO POR VARIABLE ===")
    for col in forecasts.columns:
        print(f"\nVariable: {col}")
        tabla = preview[["hora", col]].copy()
        print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()

