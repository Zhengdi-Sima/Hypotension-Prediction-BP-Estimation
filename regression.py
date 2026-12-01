from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def saved_metrics(out):
    d = pd.read_csv(ROOT/'data/MAP_test_predictions.csv')
    y, p = d.actual_MAP_mmHg.to_numpy(), d.predicted_MAP_mmHg.to_numpy()
    e = p-y
    bias, sd = e.mean(), e.std(ddof=1)
    row = dict(N=len(y), R2=r2_score(y,p), MAE=np.mean(abs(e)), RMSE=np.sqrt(np.mean(e**2)),
               bias=bias, SD=sd, LoA_lower=bias-1.96*sd, LoA_upper=bias+1.96*sd)
    pd.DataFrame([row]).to_csv(out/'MAP_metrics.csv', index=False, encoding='utf-8-sig')
    assert len(y) == 2210 and abs(row['R2']-.9134183546992403)<1e-10
    assert abs(row['bias']-.5867177135746606)<1e-10
    plt.rcParams.update({'font.family':'Arial', 'font.size':12, 'pdf.fonttype':42})
    fig, axes = plt.subplots(1,3,figsize=(14,4.2))
    axes[0].scatter(p,y,s=7,color='#1683C0',alpha=.55,edgecolors='none')
    axes[0].plot([40,160],[40,160],color='#817DC0')
    axes[0].set(xlabel='Fitted MAP (mmHg)',ylabel='True MAP (mmHg)',xlim=(40,160),ylim=(40,160))
    counts, edges, _ = axes[1].hist(e,bins=40,color='#1683C0',edgecolor='black',linewidth=.4)
    xx=np.linspace(e.min(),e.max(),400)
    axes[1].plot(xx,np.exp(-.5*((xx-bias)/sd)**2)/(sd*np.sqrt(2*np.pi))*len(e)*(edges[1]-edges[0]),color='#D55E00')
    axes[1].set(xlabel='Fitted MAP - true MAP (mmHg)',ylabel='Count')
    axes[2].scatter((p+y)/2,e,s=7,color='#1683C0',alpha=.6,edgecolors='none')
    for key in ['bias','LoA_lower','LoA_upper']:
        axes[2].axhline(row[key],color='#817DC0',lw=1,label=f"{key}: {row[key]:.4f}")
    axes[2].set(xlabel='Pair mean (mmHg)',ylabel='Fitted MAP - true MAP (mmHg)')
    axes[2].legend(fontsize=9,frameon=False)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:
        fig.savefig(out/f'MAP_panels_cde.{ext}',dpi=250)
    plt.close(fig)
    pd.DataFrame(dict(pair_mean=(p+y)/2,error=e)).to_csv(out/'Bland_Altman_data.csv',index=False)
    print(json.dumps(row,indent=2))


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'metrics':
        saved_metrics(args.out)
        return
    sys.path.insert(0,str(ROOT/'original'))
    import torch
    import train_global_teng_art_cnn as core
    import refine_pooled_teng_only_ensemble as net
    import fit_map_from_reconstructed_art as experiment
    core.SHIFTED_DIR = args.archive/'低血压预警_TENG对齐_ART_MAP原始保留'
    core.UNSHIFTED_DIR = args.archive/'低血压预警_TENG归一化_ART_MAP原始保留'
    if not (core.SHIFTED_DIR/'个体迟滞量.csv').exists() or not core.UNSHIFTED_DIR.exists():
        raise FileNotFoundError('Historical aligned/raw CSV directories missing: set --archive to their parent directory.')
    experiment.OUTPUT_DIR = args.out
    experiment.SUMMARY_PATH = args.out/'reconstruction.csv'
    experiment.PREDICTION_PATH = args.out/'perdiction.csv'
    experiment.PLOT_PATH = args.out/'figures.png'
    if args.mode == 'check':
        model = net.RefinedTENGNet(9).eval()
        with torch.no_grad():
            p = model(torch.zeros(2,6,128),torch.zeros(2,9))
        assert tuple(p.shape)==(2,128)
        status=dict(aligned_csv_count=len(list(core.SHIFTED_DIR.glob('*.csv'))),
                    raw_directory=str(core.UNSHIFTED_DIR),forward_shape=list(p.shape),
                    torch_version=torch.__version__,cuda_available=torch.cuda.is_available())
        (args.out/'input_check.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        print(json.dumps(status))
        return
    # Preserve the historical training and prediction implementation.
    # This original experiment exported predictions/metrics, not CNN checkpoints.
    experiment.main()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['metrics','check','train'],default='metrics')
    parser.add_argument('--archive',type=Path,default=Path('E:/Danny/附二院'))
    parser.add_argument('--out',type=Path,default=ROOT/'rerun')
    main(parser.parse_args())
