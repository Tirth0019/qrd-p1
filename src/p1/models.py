"""LightGBM: one model per market, target, horizon and test month."""
import warnings
import lightgbm as lgb
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
from .config import CFG
from .features import FEATURES, FLOW_FEATURES


def feature_list(ablation=False, drop=()):
    return [c for c in FEATURES if not (ablation and c in FLOW_FEATURES) and c not in drop]


def fit_predict(fit_rows, valid_rows, test_rows, target, ablation=False, drop=()):
    p = CFG["lgbm"]
    feats = feature_list(ablation, drop)
    fit_rows = fit_rows.dropna(subset=[target])
    valid_rows = valid_rows.dropna(subset=[target])
    model = lgb.LGBMRegressor(
        objective=p["objective"], n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
        min_child_samples=p["min_child_samples"], subsample=p["subsample"], subsample_freq=1,
        colsample_bytree=p["colsample_bytree"], random_state=p["seed"], n_jobs=-1, verbose=-1)
    model.fit(fit_rows[feats], fit_rows[target],
              eval_set=[(valid_rows[feats], valid_rows[target])],
              callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)])
    return model.predict(test_rows[feats], num_iteration=model.best_iteration_), model
