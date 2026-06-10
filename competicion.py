import pandas as pd
import numpy as np
import optuna
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def load_clean_data():
    train: pd.DataFrame = pd.read_csv("./train.csv")
    test: pd.DataFrame = pd.read_csv("./test.csv")

    print(f"train: {train.shape}, test: {test.shape}")

    cols_con_nulos = ["Age", "Sprint_40yd", "Vertical_Jump",
                      "Bench_Press_Reps", "Broad_Jump",
                      "Agility_3cone", "Shuttle"]

    # Flags de faltante (estos se quedan: Age_faltaba es la feature estrella)
    for col in cols_con_nulos:
        train[f"{col}_faltaba"] = train[col].isnull().astype(int)
        test[f"{col}_faltaba"] = test[col].isnull().astype(int)

    # CAMBIO 4: cuántas pruebas se saltó cada jugador
    cols_flags = [f"{c}_faltaba" for c in cols_con_nulos]
    train["n_pruebas_faltantes"] = train[cols_flags].sum(axis=1)
    test["n_pruebas_faltantes"] = test[cols_flags].sum(axis=1)


    metricas = ["Sprint_40yd", "Vertical_Jump", "Bench_Press_Reps",
                "Broad_Jump", "Agility_3cone", "Shuttle", "Height", "Weight",
                "Speed_Score", "Explosion", "Agilidad_vs_Recta", "BMI",
                "Fuerza_Relativa", "Age"]

    # Features de dominio. Si algún ingrediente es NaN, el resultado
    # queda NaN y los modelos lo manejan. No pasa nada.
    for df in (train, test):
        df["Speed_Score"] = (df["Weight"] * 200) / (df["Sprint_40yd"] ** 4)
        df["Explosion"] = df["Vertical_Jump"] + df["Broad_Jump"]
        df["Agilidad_vs_Recta"] = df["Agility_3cone"] - df["Sprint_40yd"]
        df["BMI"] = df["Weight"] / (df["Height"] ** 2)
        df["Fuerza_Relativa"] = df["Bench_Press_Reps"] / df["Weight"]

    # Z-scores por posición. OJO: ya no hay fillna(0) al final.
    # Si el dato falta, el z-score queda NaN y se lo comen los modelos.
    for col in metricas:
        stats = train.groupby("Position")[col].agg(["mean", "std"])
        for df in (train, test):
            media_pos = df["Position"].map(stats["mean"])
            std_pos = df["Position"].map(stats["std"]).replace(0, np.nan)
            df[f"{col}_z"] = (df[col] - media_pos) / std_pos

    
    z_mas = ["Vertical_Jump_z", "Broad_Jump_z", "Bench_Press_Reps_z"]
    z_menos = ["Sprint_40yd_z", "Agility_3cone_z", "Shuttle_z"]
    for df in (train, test):
        df["Atletismo_Total"] = (df[z_mas].fillna(0).sum(axis=1)
                                 - df[z_menos].fillna(0).sum(axis=1))

    # Categóricas nativas para LightGBM y XGBoost
    cat_cols = ["Player_Type", "Position_Type", "Position"]
    for c in cat_cols:
        train[c] = train[c].astype("category")
        test[c] = test[c].astype("category")

    # CAMBIO 5: tamaño del programa (sin target -> sin leakage -> sin folds)
    conteo_school = train["School"].value_counts()
    train["School_freq"] = train["School"].map(conteo_school)
    test["School_freq"] = test["School"].map(conteo_school).fillna(0)

    test_ids = test["Id"]
    train = train.drop(columns=["Id"])
    test = test.drop(columns=["Id"])

    return train, test, test_ids


def tune_gradient_boosting(train, test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    train = train.copy()
    cat_features = ["Player_Type", "Position_Type", "Position"]
    y = train["Drafted"]

    def objective(trial):
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.3, 1.5),
        }

        scores = []
        for idx_entreno, idx_valida in cv.split(train, y):
            fold_train = train.iloc[idx_entreno].copy()
            fold_val = train.iloc[idx_valida].copy()

            # School encoding SIN leakage: calculado solo con fold_train
            media_global = fold_train["Drafted"].mean()
            agg = fold_train.groupby("School")["Drafted"].agg(["mean", "count"])
            suavizada = (agg["mean"] * agg["count"] + media_global * 10) / (agg["count"] + 10)

            fold_train["School_te"] = fold_train["School"].map(suavizada).fillna(media_global)
            fold_val["School_te"] = fold_val["School"].map(suavizada).fillna(media_global)

            X_tr = fold_train.drop(columns=["Drafted", "School"])
            X_val = fold_val.drop(columns=["Drafted", "School"])
            y_tr = fold_train["Drafted"]
            y_val = fold_val["Drafted"]

            model = lgb.LGBMClassifier(**params)
            model.fit(X_tr, y_tr, categorical_feature=cat_features)
            preds = model.predict_proba(X_val)[:, 1]
            scores.append(roc_auc_score(y_val, preds))

        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=50, show_progress_bar=True)

    print("Mejor AUC:", study.best_value)
    print("Mejores parámetros:", study.best_params)

    return study


def generar_predicciones(study, train, test, test_ids):
    train = train.copy()
    test = test.copy()

    y = train["Drafted"]
    cat_lgb = ["Player_Type", "Position_Type", "Position"]

    params = study.best_params
    params.update({"objective": "binary", "metric": "auc", "verbosity": -1})

   
    semillas = [42, 123, 2024, 7, 99]

    probs_lgb = np.zeros(len(test))
    probs_xgb = np.zeros(len(test))
    aucs_lgb, aucs_xgb, aucs_blend = [], [], []

    for semilla in semillas:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=semilla)

        # Predicciones out-of-fold de ESTA semilla, para medir el
        # blend honestamente sin gastar subidas al leaderboard.
        oof_l = np.zeros(len(train))
        oof_x = np.zeros(len(train))

        for idx_entreno, idx_valida in cv.split(train, y):
            fold_train = train.iloc[idx_entreno].copy()
            fold_val = train.iloc[idx_valida].copy()
            fold_test = test.copy()

            # School encoding SIN leakage (lo usan ambos modelos)
            media_global = fold_train["Drafted"].mean()
            agg = fold_train.groupby("School")["Drafted"].agg(["mean", "count"])
            suavizada = (agg["mean"] * agg["count"] + media_global * 10) / (agg["count"] + 10)

            for df in (fold_train, fold_val, fold_test):
                df["School_te"] = df["School"].map(suavizada).fillna(media_global)

            y_tr = fold_train["Drafted"]
            y_val = fold_val["Drafted"]

            X_tr = fold_train.drop(columns=["Drafted", "School"])
            X_val = fold_val.drop(columns=["Drafted", "School"])
            X_te = fold_test.drop(columns=["School"])[X_tr.columns]

            # --- LightGBM ---
            model_l = lgb.LGBMClassifier(**params, random_state=semilla)
            model_l.fit(X_tr, y_tr, categorical_feature=cat_lgb)
            oof_l[idx_valida] = model_l.predict_proba(X_val)[:, 1]
            probs_lgb += model_l.predict_proba(X_te)[:, 1]

           
            model_x = XGBClassifier(
                n_estimators=800,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="auc",
                tree_method="hist",
                enable_categorical=True,
                random_state=semilla,
                verbosity=0,
            )
            model_x.fit(X_tr, y_tr)
            oof_x[idx_valida] = model_x.predict_proba(X_val)[:, 1]
            probs_xgb += model_x.predict_proba(X_te)[:, 1]

        # AUC de esta semilla: cada modelo solo y la mezcla.
        # La mezcla se hace por RANGOS, no por probabilidades crudas:
        # al AUC solo le importa el ORDEN, y los dos modelos calibran
        # sus probabilidades distinto. El rango los pone en la misma escala.
        blend_oof = (pd.Series(oof_l).rank(pct=True)
                     + pd.Series(oof_x).rank(pct=True))
        aucs_lgb.append(roc_auc_score(y, oof_l))
        aucs_xgb.append(roc_auc_score(y, oof_x))
        aucs_blend.append(roc_auc_score(y, blend_oof))
        print(f"semilla {semilla}: lgb={aucs_lgb[-1]:.4f} "
              f"| xgb={aucs_xgb[-1]:.4f} "
              f"| blend={aucs_blend[-1]:.4f}")

    n_modelos = len(semillas) * 5
    probs_lgb /= n_modelos
    probs_xgb /= n_modelos

    print(f"\nPromedios OOF -> lgb: {np.mean(aucs_lgb):.4f} "
          f"| xgb: {np.mean(aucs_xgb):.4f} "
          f"| blend: {np.mean(aucs_blend):.4f}")

    # Mezcla final para el test, también por rangos. Entregar rangos
    # en vez de probabilidades es válido: el AUC solo mira el orden.
    rank_l = pd.Series(probs_lgb).rank(pct=True)
    rank_x = pd.Series(probs_xgb).rank(pct=True)
    final = (rank_l + rank_x) / 2

    salida = pd.DataFrame({"Id": test_ids.values, "Drafted": final.values})
    salida.to_csv("submission.csv", index=False)
    print(f"CSV generado: {len(salida)} filas")
    return salida


def main():
    train, test, test_ids = load_clean_data()
    study = tune_gradient_boosting(train=train, test=test)
    generar_predicciones(study=study, train=train, test=test, test_ids=test_ids)


if __name__ == "__main__":
    main()