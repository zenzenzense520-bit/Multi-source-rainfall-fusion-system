"""Two-stage XGBoost training with time-series cross-validation.

修改说明：
1. CV 折内早停改为仅从训练折尾部切出内部时序验证窗，严禁测试折参与早停决策（消除泄露）。
2. 全量终模训练改用 CV 最优迭代轮数中位数，去除拿训练集自己做 early_stopping 的无效逻辑。
"""

import os, sys, warnings, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, r2_score
from xgboost import XGBClassifier, XGBRegressor
from data_loader import build_dataset
from config import XGB_PARAMS_CLF, XGB_PARAMS_REG, OUT_DIR, RAIN_THRESHOLD
warnings.filterwarnings("ignore")

EARLY_STOPPING_ROUNDS = 50
MIN_FINAL_ROUNDS = 50


def _split_internal_val(times_tr: np.ndarray, val_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray] | None:
    """按时间顺序仅从训练折尾部切出内部早停验证窗，确保严格无未来信息泄露。"""
    uniq = np.unique(times_tr)
    if len(uniq) < 4:
        return None
    n_val = max(1, int(round(len(uniq) * val_frac)))
    n_val = min(n_val, len(uniq) - 2)
    cutoff = uniq[-n_val]
    fit_mask = times_tr < cutoff
    es_mask = times_tr >= cutoff
    if not fit_mask.any() or not es_mask.any():
        return None
    return fit_mask, es_mask


def _resolve_final_rounds(best_rounds: list[int], default_max: int) -> int:
    """基于 CV 各折早停最优轮数中位数确定全量训练轮数。"""
    valid = [int(r) for r in best_rounds if r is not None and r > 0]
    if not valid:
        return int(default_max)
    median_rounds = int(round(float(np.median(valid))))
    return max(MIN_FINAL_ROUNDS, min(median_rounds, int(default_max)))


def _fit_with_internal_es(model_cls, params: dict, X_tr: np.ndarray, y_tr: np.ndarray, times_tr: np.ndarray, extra_kwargs: dict):
    """使用训练折内部尾部验证窗拟合早停模型，返回 (model, best_n_estimators)。"""
    split = _split_internal_val(times_tr)
    if split is not None:
        fit_mask, es_mask = split
        y_fit, y_es = y_tr[fit_mask], y_tr[es_mask]
        # 分类器需保证内部训练与内部验证均同时含正负类，回归器需足够湿样本
        can_use_es = len(y_fit) >= 10 and len(y_es) >= 5
        if extra_kwargs.get("objective") == "binary:logistic":
            can_use_es = can_use_es and (len(np.unique(y_fit)) >= 2) and (len(np.unique(y_es)) >= 2)
        if can_use_es:
            model = model_cls(**params, **extra_kwargs, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
            model.fit(
                X_tr[fit_mask], y_fit,
                eval_set=[(X_tr[fit_mask], y_fit), (X_tr[es_mask], y_es)],
                verbose=0,
            )
            best_iter = getattr(model, "best_iteration", None)
            best_rounds = int(best_iter) + 1 if best_iter is not None else int(params.get("n_estimators", 400))
            return model, best_rounds

    model = model_cls(**params, **extra_kwargs)
    model.fit(X_tr, y_tr, verbose=0)
    return model, int(params.get("n_estimators", 400))


def main():
    print("=" * 60)
    print("XGBoost Two-Stage Training (Time-Series CV)")
    print("=" * 60)

    X, y, feat_names, times = build_dataset(return_times=True)
    if X is None:
        print("[FAIL] No data loaded")
        return

    # Sort by time
    sort_idx = np.argsort(times)
    X, y, times = X[sort_idx], y[sort_idx], times[sort_idx]

    # Build fold indices: 5 blocks, expanding window
    uniq_times = np.unique(times)
    n = len(uniq_times)
    block_size = n // 5
    blocks = [uniq_times[i * block_size:(i + 1) * block_size] for i in range(4)]
    blocks.append(uniq_times[4 * block_size:])

    # Fold 1: train=block0, val=block1
    # Fold 2: train=block0+1, val=block2
    # Fold 3: train=block0+1+2, val=block3
    # Fold 4: train=block0+1+2+3, val=block4
    folds = []
    train_end = blocks[0][-1]
    for i in range(1, 5):
        val_start = blocks[i][0]
        train_mask = times <= train_end
        val_mask = (times >= val_start) & (times <= blocks[i][-1])
        folds.append((train_mask, val_mask, i))
        if i < 4:
            train_end = blocks[i][-1]

    all_metrics = []
    clf_best_rounds = []
    reg_best_rounds = []

    for tr_mask, va_mask, fold_id in folds:
        X_tr, y_tr, t_tr = X[tr_mask], y[tr_mask], times[tr_mask]
        X_va, y_va = X[va_mask], y[va_mask]

        n_tr_t = len(np.unique(t_tr))
        n_va_t = len(np.unique(times[va_mask]))
        print("\n>>> Fold %d/4  (train: %d steps, val: %d steps, train: %d samples)" % (
            fold_id, n_tr_t, n_va_t, len(X_tr)))

        # Classifier（仅用训练折内部尾窗做早停，杜绝测试折泄露）
        y_bin_tr = (y_tr > RAIN_THRESHOLD).astype(int)
        y_bin_va = (y_va > RAIN_THRESHOLD).astype(int)
        pos_ratio = y_bin_tr.sum() / max(len(y_bin_tr), 1)
        scale = (1.0 - pos_ratio) / max(pos_ratio, 0.001)

        clf, clf_rounds = _fit_with_internal_es(
            XGBClassifier,
            XGB_PARAMS_CLF,
            X_tr,
            y_bin_tr,
            t_tr,
            {"objective": "binary:logistic", "scale_pos_weight": scale, "eval_metric": ["logloss", "auc"]},
        )
        clf_best_rounds.append(clf_rounds)

        p_bin_va = clf.predict(X_va)
        p_prob_va = clf.predict_proba(X_va)[:, 1]
        auc = roc_auc_score(y_bin_va, p_prob_va)
        acc = accuracy_score(y_bin_va, p_bin_va)
        far = ((p_bin_va == 1) & (y_bin_va == 0)).sum() / max((p_bin_va == 1).sum(), 1)
        csi = ((p_bin_va == 1) & (y_bin_va == 1)).sum() / max(((p_bin_va == 1) | (y_bin_va == 1)).sum(), 1)
        print("  Classifier: AUC=%.4f  Acc=%.1f%%  FAR=%.1f%%  CSI=%.3f  rounds=%d" % (
            auc, acc * 100, far * 100, csi, clf_rounds))

        # Regressor（仅在训练折湿样本内部做时序尾窗早停）
        mask_tr = y_bin_tr == 1
        mask_va = y_bin_va == 1
        if mask_tr.sum() < 10 or mask_va.sum() < 10:
            print("  Regressor: skipped (too few rain samples)")
            reg = None
            reg_rounds = None
            p_val = np.zeros(len(y_va))
        else:
            reg, reg_rounds = _fit_with_internal_es(
                XGBRegressor,
                XGB_PARAMS_REG,
                X_tr[mask_tr],
                y_tr[mask_tr],
                t_tr[mask_tr],
                {"objective": "reg:squarederror", "eval_metric": ["rmse"]},
            )
            reg_best_rounds.append(reg_rounds)
            p_val = np.where(p_bin_va == 1, np.clip(reg.predict(X_va), 0, None), 0.0)

        rmse = np.sqrt(mean_squared_error(y_va, p_val))
        mae = np.mean(np.abs(p_val - y_va))
        bias = np.mean(p_val - y_va)
        r2 = r2_score(y_va, p_val)
        print("  Combined: RMSE=%.4f  MAE=%.4f  Bias=%.4f  R2=%.3f" % (rmse, mae, bias, r2))

        all_metrics.append({
            "fold": int(fold_id),
            "train_steps": int(n_tr_t),
            "val_steps": int(n_va_t),
            "train_samples": int(len(X_tr)),
            "clf_rounds": int(clf_rounds),
            "reg_rounds": int(reg_rounds) if reg_rounds is not None else None,
            "classifier_auc": float(auc),
            "classifier_acc": float(acc),
            "classifier_far": float(far),
            "combined_rmse": float(rmse),
            "combined_mae": float(mae),
            "combined_bias": float(bias),
            "combined_r2": float(r2),
        })

    # Summary
    print("\n" + "=" * 60)
    print("Cross-Validation Summary")
    print("=" * 60)
    metric_keys = [
        "train_steps", "val_steps", "train_samples",
        "classifier_auc", "classifier_acc", "classifier_far",
        "combined_rmse", "combined_mae", "combined_bias", "combined_r2",
    ]
    avg = {k: np.mean([m[k] for m in all_metrics]) for k in metric_keys}
    std = {k: np.std([m[k] for m in all_metrics]) for k in metric_keys}
    print("  Avg Combined RMSE: %.4f (+/- %.4f)" % (avg["combined_rmse"], std["combined_rmse"]))
    print("  Avg Combined R2:   %.3f (+/- %.3f)" % (avg["combined_r2"], std["combined_r2"]))
    print("  Avg Classifier AUC: %.4f (+/- %.4f)" % (avg["classifier_auc"], std["classifier_auc"]))
    print()

    for m in all_metrics:
        print("  Fold %d: RMSE=%.4f  R2=%.3f  AUC=%.4f" % (m["fold"], m["combined_rmse"], m["combined_r2"], m["classifier_auc"]))

    # Save final model on full data（按 CV 最优轮数中位数定轮训练，避免拿训练集自己早停）
    final_clf_rounds = _resolve_final_rounds(clf_best_rounds, XGB_PARAMS_CLF["n_estimators"])
    final_reg_rounds = _resolve_final_rounds(reg_best_rounds, XGB_PARAMS_REG["n_estimators"])
    print("\n>>> Training final model on full data (clf_rounds=%d, reg_rounds=%d)..." % (
        final_clf_rounds, final_reg_rounds))
    y_bin = (y > RAIN_THRESHOLD).astype(int)
    pos_ratio = y_bin.sum() / max(len(y_bin), 1)
    scale = (1.0 - pos_ratio) / max(pos_ratio, 0.001)
    final_clf_params = {**XGB_PARAMS_CLF, "n_estimators": final_clf_rounds}
    clf = XGBClassifier(**final_clf_params, objective="binary:logistic",
                        scale_pos_weight=scale, eval_metric=["logloss", "auc"])
    clf.fit(X, y_bin, verbose=0)

    mask = y_bin == 1
    if mask.sum() > 10:
        final_reg_params = {**XGB_PARAMS_REG, "n_estimators": final_reg_rounds}
        reg = XGBRegressor(**final_reg_params, objective="reg:squarederror",
                           eval_metric=["rmse"])
        reg.fit(X[mask], y[mask], verbose=0)
    else:
        reg = None

    clf.save_model(os.path.join(OUT_DIR, "xgb_classifier.json"))
    if reg is not None:
        reg.save_model(os.path.join(OUT_DIR, "xgb_intensity.json"))

    meta = {
        "features": feat_names,
        "n_features": int(X.shape[1]),
        "n_full_train": int(len(X)),
        "cv_folds": len(all_metrics),
        "final_clf_rounds": int(final_clf_rounds),
        "final_reg_rounds": int(final_reg_rounds),
        "cv_avg_rmse": float(avg["combined_rmse"]),
        "cv_std_rmse": float(std["combined_rmse"]),
        "cv_avg_r2": float(avg["combined_r2"]),
        "cv_std_r2": float(std["combined_r2"]),
        "cv_avg_auc": float(avg["classifier_auc"]),
        "fold_metrics": all_metrics,
    }
    with open(os.path.join(OUT_DIR, "train_metrics.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n[DONE] Models + metrics saved to %s" % OUT_DIR)


if __name__ == "__main__":
    main()
