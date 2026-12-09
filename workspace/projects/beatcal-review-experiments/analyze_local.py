"""Readable tables and diagnostic figures from completed saved-waveform experiments."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy import stats
from audit_waveforms import write_csv,finite,spectrum

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def num(row,k):return float(row[k]) if row.get(k) not in ('','None',None) else np.nan
def main(a):
    out=a.output.resolve();protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    spectra=read(out/'atrial_spectra_per_window.csv');freq=[];independent=[];condition_errors=[]
    rhythm=read(out/'rhythm_per_window.csv')
    for source in protocol['inputs']:
        path=Path(source['path'])
        if path.suffix!='.npz':continue
        with np.load(path,allow_pickle=False) as z:
            if 'conditions_physical' not in z:continue
            physical=np.asarray(z['conditions_physical']);target=physical[:,2]
            for row in rhythm:
                if row['dataset']==source['name'] and row['detector']=='original' and float(row['upper_rr'])==2.5:
                    index=int(row['window']);hr,cv=num(row,'hr'),num(row,'cv')
                    condition_errors.append(dict(dataset=source['name'],window=index,target_hr=physical[index,0],target_cv=physical[index,1],
                        measured_hr=hr,measured_cv=cv,n_rr=int(row['n_rr']),hr_abs_error=abs(hr-physical[index,0]),cv_abs_error=abs(cv-physical[index,1])))
            for method in ('standard','wide'):
                for seconds in (2,4,8):
                    rows=[r for r in spectra if r['dataset']==source['name'] and r['suppression']==method and int(r['welch_seconds'])==seconds]
                    error=np.array([abs(num(r,'peak_hz')-target[int(r['window'])]) for r in rows]);error=finite(error)
                    freq.append(dict(dataset=source['name'],suppression=method,welch_seconds=seconds,n=len(error),
                        frequency_spacing_hz=1/seconds,mae_hz=error.mean() if len(error) else np.nan,
                        p95_error_hz=np.quantile(error,.95) if len(error) else np.nan,max_error_hz=error.max() if len(error) else np.nan))
            if 'fwaves' in z:
                component=np.asarray(z['fwaves'])
                rows={int(r['window']):r for r in spectra if r['dataset']==source['name'] and r['suppression']=='standard' and int(r['welch_seconds'])==4}
                for index in source['indices']:
                    direct=spectrum(component[index].reshape(-1)*source['scale'],source['fs'],4)
                    row=rows.get(index)
                    if row:independent.append(dict(dataset=source['name'],window=index,direct_peak_hz=direct['peak_hz'],
                        extracted_peak_hz=num(row,'peak_hz'),absolute_peak_difference_hz=abs(direct['peak_hz']-num(row,'peak_hz')),
                        direct_entropy=direct['entropy'],extracted_entropy=num(row,'entropy')))
    write_csv(out/'frequency_estimator_sensitivity.csv',freq);write_csv(out/'component_proxy_comparison.csv',independent)
    write_csv(out/'condition_errors_per_window.csv',condition_errors)
    (out/'postprocessing.json').write_text(json.dumps(dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        label='saved-waveform postprocessing, no new model training'),indent=2),encoding='utf-8')
    if a.frequency_only:return
    coverage=read(out/'coverage_sensitivity.csv');features=read(out/'feature_distances.csv');validity=read(out/'measurement_validity.csv')
    names=[r['name'] for r in protocol['inputs']]; summary=[]
    for name in names:
        row=next(r for r in validity if r['dataset']==name and r['windows'])
        base=next(r for r in validity if r['dataset']==name and r['detector']=='original' and float(r['upper_rr'])==2.5)
        qrs=next(r for r in features if r['dataset']==name and r['domain']=='morphology' and r['metric']=='qrs_ms')
        entropy=next(r for r in features if r['dataset']==name and r['domain']=='atrial_proxy' and r['metric']=='entropy')
        cov=lambda policy,d:next(r for r in coverage if r['dataset']==name and r['detector']=='original' and float(r['upper_rr'])==2.5 and r['policy']==policy and int(r['dimensions'])==d and int(r['minimum_rr'])==0)
        summary.append(dict(dataset=name,windows=int(row['windows']),delineated_windows=int(row['delineation_requested']),
            valid_qrs_beats=int(row['valid_qrs']),detected_beats_in_subset=int(row['detected_beats_in_delineated_windows']),
            qrs_valid_fraction=num(row,'valid_qrs')/num(row,'detected_beats_in_delineated_windows'),
            qrs_mean_ms=num(qrs,'generated_mean'),qrs_wasserstein_ms=num(qrs,'wasserstein'),
            proxy_spectral_entropy_mean=num(entropy,'generated_mean'),rejected_rr_fraction=num(base,'rejected_fraction'),
            coverage_7d_imputed=num(cov('impute',7),'coverage'),coverage_7d_complete=num(cov('complete',7),'coverage'),
            coverage_6d_no_entropy=num(cov('complete',6),'coverage')))
    write_csv(out/'key_results.csv',summary)
    ours=next(r for r in summary if r['dataset']=='BeatCal-CVAE');real=next(r for r in summary if r['dataset']=='Real AFDB')
    lines=['# 已完成的补充评价：seed 42','',
        '本报告来自现有波形的实际重评估。六个模型各2000条、真实参考2000条，共14000条；每组预先均匀随机抽取250条做自动DWT描记。没有重新训练模型，不将心搏数视为独立生成器重复。','',
        '## 节律评价敏感性','',
        f"原检测器下，BeatCal-CVAE有{100*ours['rejected_rr_fraction']:.3f}%的检测RR在0.25—2.5秒范围之外；这次是最终ECG检测后的比例，与之前内部计划间期比例不是同一个量。",
        f"七维Coverage在中位数填补、完整特征窗口及去除样本熵三种规则下分别为{ours['coverage_7d_imputed']:.4f}、{ours['coverage_7d_complete']:.4f}和{ours['coverage_6d_no_entropy']:.4f}。",
        '这次将样本熵不可定义的窗口保留为缺失，且真实参考为固定的新抽样列表；它是新的敏感性协议，数值不能直接替换原三种子主结果。不同处理会改变有效窗口和参考分布，不以Coverage接近就判定完全稳健。','',
        '## 自动形态测量','',
        f"真实与BeatCal-CVAE的自动QRS时宽均值分别为{real['qrs_mean_ms']:.2f}、{ours['qrs_mean_ms']:.2f} ms，分布Wasserstein距离为{ours['qrs_wasserstein_ms']:.2f} ms。",
        f"对应有效QRS描记占检测心搏的{100*real['qrs_valid_fraction']:.1f}%和{100*ours['qrs_valid_fraction']:.1f}%；只报告未报异常的窗口不足以说明每搏都有效。这些是自动测量结果，不能当作专家标注时宽。",
        'QRS时宽与前后RR的描述性相关及分箱结果见qrs_rr_coupling.csv。该评价提示需要进一步核对RR与形态时宽的关联，不支持宣称已证明完整波形真实性。','',
        '## 心房活动代理频谱','',
        f"标准QRS插值与3—12 Hz带通下，真实与BeatCal-CVAE的归一化谱熵均值分别为{real['proxy_spectral_entropy_mean']:.3f}、{ours['proxy_spectral_entropy_mean']:.3f}。结合谱宽和分段主频变化，当前输出的频谱更集中、窗口内变化更弱。",
        'frequency_estimator_sensitivity.csv比较2/4/8秒Welch窗及两种QRS插值范围；component_proxy_comparison.csv比较存储的独立心房分量与从完整ECG提取的代理频谱。代理残差包含QRS/ST–T残留，不当作无误差心房真值。','',
        '## 已完成与待服务器完成','',
        'M4/M5/M8的现有波形部分已实际运行，但目前只有seed 42；其余种子须用相同代码重评估。M1分支重新训练、M3修正损失训练、M2校准中间过程、M6训练域条件生成、M9后验与潜变量交换、M10梯度诊断已提供运行入口，尚未在真实服务器上执行。M7的独立训练子集和第二分类器本次未重训。','',
        '新增结果可作为后续验证依据，暂不自动改写主论文三种子结论。原论文和原结果没有覆盖。','',
        '自动描记依据：[NeuroKit2官方ECG文档](https://neuropsychology.github.io/NeuroKit/functions/ecg.html)，固定使用0.2.12版、DWT和相同清理规则。']
    (out/'RESULTS_CN.md').write_text('\n\n'.join(lines),encoding='utf-8')
    if a.figures:plot(out,names)

def plot(out,names):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    rows=read(out/'morphology_per_beat.csv');spectra=read(out/'atrial_spectra_per_window.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
    for panel,(ax,kind,key,title) in enumerate(zip(axes,['morphology','spectrum'],['qrs_ms','entropy'],['Automatic QRS width','Atrial proxy spectrum'])):
        data=[]
        for name in names:
            if kind=='morphology':
                selected=[r for r in rows if r['dataset']==name];windows=sorted({r['window'] for r in selected})
                x=[np.median(finite([num(r,key) for r in selected if r['window']==w])) for w in windows if len(finite([num(r,key) for r in selected if r['window']==w]))]
            else:x=[num(r,key) for r in spectra if r['dataset']==name and r['suppression']=='standard' and int(r['welch_seconds'])==4]
            data.append(finite(x))
        box=ax.boxplot(data,orientation='horizontal',tick_labels=names,patch_artist=True,showfliers=False,whis=1.5)
        for i,b in enumerate(box['boxes']):b.set(facecolor='#008575' if names[i]=='BeatCal-CVAE' else '#C4CED4',edgecolor='#455A64',alpha=.8)
        ax.set_title(f'({chr(97+panel)}) {title}');ax.set_xlabel('Window median QRS width (ms)' if kind=='morphology' else 'Normalized spectral entropy')
        ax.grid(axis='x',alpha=.2);ax.invert_yaxis()
    fig.savefig(out/'automatic_measurements.pdf');fig.savefig(out/'automatic_measurements.png',dpi=220);plt.close(fig)
    (out/'FIGURE_NOTE_CN.txt').write_text('诊断图，未替换论文图片。左图每个观测为有效心搏时宽的窗口中位数，来自每组250条随机窗口；右图为各2000条的心房代理谱熵。箱体为四分位距，横线为中位数；不显示的离群点仍参与统计。单种子，不添加生成器置信区间或显著性星号。',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--figures',action='store_true')
    p.add_argument('--frequency-only',action='store_true');main(p.parse_args())
