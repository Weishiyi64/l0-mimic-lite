"""Plot source TN images beside curves evaluated by the actual Python function."""
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from l0_constants import MOTOR_SPECS,MOTOR_TN_TABLES,MOTOR_TN_RPM_TABLES
from motor_tn import interpolate_tn_limit

OUT=ROOT/'reports/tn_comparison'
OUT.mkdir(parents=True,exist_ok=True)
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'axes.titleweight':'bold',
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
items=[
 ('PA35-10-8','PA35-10-8.png','原图低速约 3 N·m；实际限幅受规格上限 2.4 N·m 约束。\n原图为非等间距标签折线图，右侧使用真实 rpm 数值坐标。'),
 ('RS06','RS06.png','原图仅展示约 280～430 rpm；低速水平补到 0，末端垂直降零。\nT-N 截止约 430 rpm；独立规格上限仍为 480 rpm。'),
 ('4310-10-40','PA4310-40.png','按用户最终修正：0～55 rpm 保持 24.5 N·m，之后下降。\n原图前六个横轴标签为 0；右侧不按这些重复标签的位置连线。'),
 ('4310-10-20.25','4310-10-20.25.png','原图从 95 rpm 开始；向左水平补到 0，150 rpm 垂直降零。\n图片读点约 12.4 N·m，实际输出仍限制在 12.37 N·m 以内。'),
 ('PJ2S-48XX22A','PJ2S48XX22A.png','原图在 150 rpm 处垂直降零，Python 保留该边界。\n独立规格上限仍为 160 rpm；150～160 rpm 的 T-N 限幅为零。'),
]
blue='#2563eb';green='#059669';gold='#d97706'
fig,axes=plt.subplots(5,2,figsize=(18,23),gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.045,right=.975,top=.91,bottom=.065,hspace=.60,wspace=.16)
fig.suptitle('V5 电机 T-N 曲线：原始图片与 Python 实现',fontsize=24,fontweight='bold',y=.985)
fig.text(.5,.957,'左：用户提供的曲线原图  ｜  右：直接调用 motor_tn.interpolate_tn_limit 得到的运行结果',ha='center',fontsize=13,color='#475569')
fig.legend(handles=[Line2D([0],[0],color=blue,lw=3,label='Python T-N 曲线（未叠加转矩上限）'),
 Line2D([0],[0],color=green,lw=2.3,ls='--',label='名义实际限幅 min(T-N, 最大转矩)'),
 Line2D([0],[0],color=gold,lw=1.5,ls=':',label='参数表最大转速')],loc='upper center',bbox_to_anchor=(.5,.946),ncol=3,frameon=False)
for i,(model,file,note) in enumerate(items):
    left,right=axes[i];left.imshow(Image.open(ROOT/'TN_curve'/file));left.axis('off')
    left.set_title(f'{i+1}. {model}  ·  原图',loc='left',pad=13,fontsize=14)
    spec=MOTOR_SPECS[model];curve=MOTOR_TN_TABLES[model];knots=MOTOR_TN_RPM_TABLES[model]
    cutoff=float(knots['rpm'][-1]);xmax=max(spec['rpm'],cutoff)*1.04
    # Include exact endpoints and the left limit so the vertical drop is visible.
    rpm=np.unique(np.concatenate([np.linspace(0,xmax,1800),np.array(knots['rpm'],dtype=float),[cutoff-1e-5,cutoff,55.]]))
    speed=torch.tensor(rpm*2*np.pi/60,dtype=torch.float64)
    raw=interpolate_tn_limit(speed,torch.tensor(curve['speed'],dtype=torch.float64),torch.tensor(curve['torque'],dtype=torch.float64)).numpy()
    effective=np.minimum(raw,spec['effort'])
    right.plot(rpm,raw,color=blue,lw=3,zorder=3)
    right.plot(rpm,effective,color=green,ls='--',lw=2.1,zorder=4)
    right.axvline(spec['rpm'],color=gold,ls=':',lw=1.6,zorder=2)
    right.axvspan(cutoff,xmax,color='#e2e8f0',alpha=.65,zorder=0)
    right.set_xlim(0,xmax);right.set_ylim(0,max(max(knots['torque']),spec['effort'])*1.17)
    right.set_xlabel('转速 / rpm');right.set_ylabel('转矩 / N·m')
    right.grid(True,color='#e2e8f0',lw=.7);right.set_axisbelow(True)
    right.set_title(f'Python  ·  上限 {spec["effort"]:g} N·m / {spec["rpm"]} rpm',loc='left',fontsize=13,pad=13)
    if model=='4310-10-40':
        right.scatter([55],[24.5],s=40,color=green,zorder=6)
        right.annotate('55 rpm, 24.5 N·m',xy=(55,24.5),xytext=(25,27),fontsize=10,
                       arrowprops={'arrowstyle':'->','color':green},color=green)
    right.text(0,-.29,note,transform=right.transAxes,va='top',fontsize=10,color='#475569',linespacing=1.5)
    np.savetxt(OUT/(model.replace('/','_')+'.csv'),np.column_stack([rpm,raw,effective]),delimiter=',',
               header='speed_rpm,python_tn_torque_Nm,nominal_limited_torque_Nm',comments='')
fig.text(.05,.032,'说明：原图是用户提供的参考资料，并非本次实测。曲线为图片近似读点；绿色曲线使用域随机化系数=1。\n图示为正转速/正转矩幅值，实际脚本按绝对转速对称限幅；不表示四象限制动特性。灰色区域为 T-N 截止之后。',
         fontsize=11,color='#475569',linespacing=1.7)
fig.savefig(OUT/'tn_comparison.png',dpi=160,facecolor='white')
fig.savefig(OUT/'tn_comparison.pdf',facecolor='white')
plt.close(fig)
print(OUT/'tn_comparison.png');print(OUT/'tn_comparison.pdf')
