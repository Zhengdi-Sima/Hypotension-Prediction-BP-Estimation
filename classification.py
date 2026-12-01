
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PARAMS = dict(n_estimators=160, max_depth=16, min_samples_leaf=15,
              min_samples_split=2, max_features=.5, class_weight='balanced',
              criterion='gini', bootstrap=False, random_state=42, n_jobs=8)
HISTORICAL_THRESHOLD = 0.40445932989109323


def metrics(y, p, threshold):
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return dict(N=len(y), AUROC=roc_auc_score(y, p), AUPRC=average_precision_score(y, p),
                threshold=float(threshold), sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                accuracy=(tp+tn)/len(y), precision=tp/(tp+fp) if tp+fp else 0,
                F1=2*tp/(2*tp+fp+fn), FNR=fn/(fn+tp), FPR=fp/(tn+fp),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(ROOT/'data/sample_manifest.csv')
    z = np.load(ROOT/'data/features.npz')
    X, y = z['X'], m.label.to_numpy(int)
    assert X.shape == (len(m), 543) and len(m) == 4642
    assert np.array_equal(z['sample_id'], m.sample_id.to_numpy(str))
    assert np.array_equal(z['labels'], y) and np.isfinite(X).all()
    # Half-open original-row intervals. No input samples share raw samples.
    for _, g in m.groupby('file'):
        g = g.sort_values('start_row_zero_based')
        assert np.all(g.start_row_zero_based.to_numpy()[1:] >= g.end_row_exclusive.to_numpy()[:-1])
    rest, test = train_test_split(np.arange(len(m)), test_size=.2, stratify=y, random_state=20261008)
    train, val = train_test_split(rest, test_size=.25, stratify=y[rest], random_state=20261009)
    for ix, split in [(train, 'train'), (val, 'validation'), (test, 'test')]:
        assert m.iloc[ix].split.eq(split).all()
    if args.mode == 'train':
        model = ExtraTreesClassifier(**PARAMS).fit(X[train], y[train])
    else:
        model = joblib.load(ROOT/'models/TENG_reference.joblib')['model']
    p = model.predict_proba(X)[:, 1]
    fpr, tpr, thresholds = roc_curve(y[val], p[val])
    valid = np.flatnonzero(np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1))
    youden = float(thresholds[valid[np.argmax((tpr-fpr)[valid])]])
    rows = [dict(setting=setting, **metrics(y[test], p[test], t)) for setting, t in
            [('historical_common_threshold', HISTORICAL_THRESHOLD), ('validation_Youden', youden), ('fixed_0.5', .5)]]
    pd.DataFrame(rows).to_csv(out/'test_metrics.csv', index=False, encoding='utf-8-sig')
    result = m.copy()
    result['score'] = p
    result['prediction_historical_threshold'] = (p >= HISTORICAL_THRESHOLD).astype(int)
    result['prediction_validation_Youden'] = (p >= youden).astype(int)
    result.to_csv(out/'all_sample_predictions.csv', index=False, encoding='utf-8-sig')
    result.iloc[test].to_csv(out/'test_predictions.csv', index=False, encoding='utf-8-sig')
    archived = pd.read_csv(ROOT/'data/archived_predictions.csv')
    assert np.array_equal(archived.sample_id.to_numpy(str), m.sample_id.to_numpy(str))
    max_delta = float(np.max(abs(archived.TENG_reference_score.to_numpy()-p)))
    if args.mode == 'verify':
        assert max_delta < 1e-12
    joblib.dump(dict(model=model, threshold=HISTORICAL_THRESHOLD,
                     validation_Youden_threshold=youden, window_cycles=20, stride_cycles=20),
                out/'classifier.joblib', compress=3)
    fpr, tpr, thresholds = roc_curve(y[test], p[test])
    pd.DataFrame(dict(FPR=fpr, TPR=tpr, threshold=thresholds)).to_csv(out/'ROC.csv', index=False)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 12, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].plot(fpr, tpr, label=f"AUROC = {rows[0]['AUROC']:.4f}", color='#817DC0')
    axes[0].plot([0, 1], [0, 1], '--', color='black', lw=.8)
    axes[0].set(xlabel='False positive rate', ylabel='Sensitivity', xlim=(0, 1), ylim=(0, 1.02))
    axes[0].legend(frameon=False)
    cm = confusion_matrix(y[test], p[test] >= HISTORICAL_THRESHOLD, labels=[0, 1])
    norm = cm / cm.sum(axis=1, keepdims=True)
    axes[1].imshow(norm, vmin=0, vmax=1, cmap='Purples')
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f'{cm[i,j]}\n{norm[i,j]:.2%}', ha='center', va='center', color='white' if norm[i,j]>.6 else 'black')
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Normal', 'Hypotension'],
                yticklabels=['Normal', 'Hypotension'], xlabel='Predicted label', ylabel='True label')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(out/f'classification.{ext}', dpi=250)
    plt.close(fig)
    audit = dict(mode=args.mode, samples=len(m), feature_count=X.shape[1], window_cycles=20,
                 stride_cycles=20, input_intervals_disjoint=True, source_event_independence=False,
                 split_counts=dict(train=len(train), validation=len(val), test=len(test)),
                 max_score_difference_from_archive=max_delta, validation_Youden_threshold=youden)
    (out/'verification.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(audit))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'verify'], default='train')
    parser.add_argument('--out', type=Path, default=ROOT/'rerun')
    main(parser.parse_args())
