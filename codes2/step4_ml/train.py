"""Two-stage XGBoost training with time-series cross-validation"""

import os, sys, warnings, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, r2_score
from xgboost import XGBClassifier, XGBRegressor
from data_loader import build_dataset
from config import XGB_PARAMS_CLF, XGB_PARAMS_REG, OUT_DIR, RAIN_THRESHOLD
warnings.filterwarnings("ignore")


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

    for tr_mask, va_mask, fold_id in folds:
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_va, y_va = X[va_mask], y[va_mask]

        n_tr_t = len(np.unique(times[tr_mask]))
        n_va_t = len(np.unique(times[va_mask]))
        print("\n>>> Fold %d/4  (train: %d steps, val: %d steps, train: %d samples)" % (
            fold_id, n_tr_t, n_va_t, len(X_tr)))

        # Classifier
        y_bin_tr = (y_tr > RAIN_THRESHOLD).astype(int)
        y_bin_va = (y_va > RAIN_THRESHOLD).astype(int)
        pos_ratio = y_bin_tr.sum() / max(len(y_bin_tr), 1)
        scale = (1.0 - pos_ratio) / max(pos_ratio, 0.001)

        clf = XGBClassifier(**XGB_PARAMS_CLF, objective="binary:logistic",
                            scale_pos_weight=scale, eval_metric=["logloss", "auc"],
                            early_stopping_rounds=50)
        clf.fit(X_tr, y_bin_tr, eval_set=[(X_tr, y_bin_tr), (X_va, y_bin_va)], verbose=0)

        p_bin_va = clf.predict(X_va)
        p_prob_va = clf.predict_proba(X_va)[:, 1]
        auc = roc_auc_score(y_bin_va, p_prob_va)
        acc = accuracy_score(y_bin_va, p_bin_va)
        far = ((p_bin_va == 1) & (y_bin_va == 0)).sum() / max((p_bin_va == 1).sum(), 1)
        csi = ((p_bin_va == 1) & (y_bin_va == 1)).sum() / max(((p_bin_va == 1) | (y_bin_va == 1)).sum(), 1)
        print("  Classifier: AUC=%.4f  Acc=%.1f%%  FAR=%.1f%%  CSI=%.3f" % (auc, acc * 100, far * 100, csi))

        # Regressor
        mask_tr = y_bin_tr == 1
        mask_va = y_bin_va == 1
        if mask_tr.sum() < 10 or mask_va.sum() < 10:
            print("  Regressor: skipped (too few rain samples)")
            reg = None
            p_val = np.zeros(len(y_va))
        else:
            reg = XGBRegressor(**XGB_PARAMS_REG, objective="reg:squarederror",
                               eval_metric=["rmse"], early_stopping_rounds=50)
            reg.fit(X_tr[mask_tr], y_tr[mask_tr],
                    eval_set=[(X_tr[mask_tr], y_tr[mask_tr]), (X_va[mask_va], y_va[mask_va])], verbose=0)
            p_val = np.where(p_bin_va == 1, reg.predict(X_va), 0.0)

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
    avg = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0] if k != "fold"}
    std = {k: np.std([m[k] for m in all_metrics]) for k in all_metrics[0] if k != "fold"}
    print("  Avg Combined RMSE: %.4f (+/- %.4f)" % (avg["combined_rmse"], std["combined_rmse"]))
    print("  Avg Combined R2:   %.3f (+/- %.3f)" % (avg["combined_r2"], std["combined_r2"]))
    print("  Avg Classifier AUC: %.4f (+/- %.4f)" % (avg["classifier_auc"], std["classifier_auc"]))
    print()

    for m in all_metrics:
        print("  Fold %d: RMSE=%.4f  R2=%.3f  AUC=%.4f" % (m["fold"], m["combined_rmse"], m["combined_r2"], m["classifier_auc"]))

    # Save final model on full data
    print("\n>>> Training final model on full data...")
    y_bin = (y > RAIN_THRESHOLD).astype(int)
    pos_ratio = y_bin.sum() / max(len(y_bin), 1)
    scale = (1.0 - pos_ratio) / max(pos_ratio, 0.001)
    clf = XGBClassifier(**XGB_PARAMS_CLF, objective="binary:logistic",
                        scale_pos_weight=scale, eval_metric=["logloss", "auc"],
                        early_stopping_rounds=50)
    clf.fit(X, y_bin, eval_set=[(X, y_bin)], verbose=0)

    mask = y_bin == 1
    if mask.sum() > 10:
        reg = XGBRegressor(**XGB_PARAMS_REG, objective="reg:squarederror",
                           eval_metric=["rmse"], early_stopping_rounds=50)
        reg.fit(X[mask], y[mask], eval_set=[(X[mask], y[mask])], verbose=0)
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
