from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
out=root/'figures'
out.mkdir(exist_ok=True)
clips=json.loads((root/'blender/com2/height_traces/clips.json').read_text())
cid=next(i for i,c in enumerate(clips) if 'L0_yoga_24fps_' in c['motion_path'])
d={l:np.load(root/f'{l}_derived.npz') for l in ['com2','com0']}
c={l:np.load(root/'blender'/l/'height_traces/com_00000.npz') for l in d}
h={l:np.load(root/'blender'/l/'height_traces/batch_00000.npz') for l in d}
ix=int(np.flatnonzero(d['com2']['clip_ids']==cid)[0])
n=int(h['com2']['flags'][:,ix,0,2].sum())
t=np.arange(n)*.02
fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
mask=d['com2']['single'][:n,ix]
for label,color in [('com2','#c15c27'),('com0','#2676ba')]:
    q=d[label]
    actual=np.where(mask & (q['actual_count'][:n,ix]==1),q['actdist'][:n,ix]*100,np.nan)
    axes[0].plot(t,actual,color=color,label=f'{label} actual outside distance')
    axes[1].plot(t,np.where(mask,q['inward'][:n,ix]*100,np.nan),color=color,label=f'{label} inward CoM shift')
    axes[2].plot(t,h[label]['values'][:n,ix,1,1]*100,color=color,label=f'{label} right sole')
axes[0].plot(t,np.where(mask,d['com2']['refdist'][:n,ix]*100,np.nan),'k--',label='reference (matched mass)')
axes[0].plot(t,np.where(mask,d['com2']['nomdist'][:n,ix]*100,np.nan),':',color='#777777',label='reference (nominal mass)')
axes[0].axhline(1,color='#999999',linestyle=':',label='1 cm tolerance')
axes[1].axhline(0,color='#999999',linestyle=':')
axes[2].plot(t,h['com2']['values'][:n,ix,1,0]*100,'k--',label='reference right sole')
for ax in axes:
    ax.fill_between(t,0,1,where=mask,transform=ax.get_xaxis_transform(),color='#b8daba',alpha=.2)
    ax.legend(fontsize=8,ncol=2)
    ax.grid(alpha=.2)
axes[0].set_ylabel('Outside polygon (cm)')
axes[1].set_ylabel('Inward shift (cm)')
axes[2].set_ylabel('Right sole height (cm)')
axes[-1].set_xlabel('Time (s)')
fig.suptitle('Yoga: support/CoM conflict and foot height — paired trial 1')
fig.tight_layout()
fig.savefig(out/'yoga_com_timeline.png',dpi=170)
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(12,4))
for ax,time in zip(axes,[1.4,3.8,10.0]):
    step=round(time/.02)
    side=int(d['com2']['ref_side'][step,ix])
    poly=c['com2']['polygons'][step,ix,0,side]
    center=poly.mean(0)
    delta=poly[0]-poly[3]
    angle=np.arctan2(delta[1],delta[0])
    rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    local=(poly-center)@rot.T*100
    ax.fill(local[:,0],local[:,1],color='#b8daba',alpha=.5,label='reference sole polygon')
    p=d['com2']['ref_local'][step,ix]*100
    ax.scatter(*p,c='black',marker='x',s=70,label='reference CoM')
    for label,color in [('com2','#c15c27'),('com0','#2676ba')]:
        a=d[label]['actual_local'][step,ix]*100
        ax.scatter(*a,c=color,s=45,label=f'{label} CoM')
        ax.annotate('',xy=a,xytext=p,arrowprops=dict(arrowstyle='->',color=color,alpha=.65))
    ax.set_title(f'{time:.1f}s; reference support: {["left","right"][side]}')
    ax.set_xlabel('Support-foot forward (cm)')
    ax.set_ylabel('Support-foot lateral (cm)')
    ax.axis('equal')
    ax.grid(alpha=.2)
axes[0].legend(fontsize=7)
fig.suptitle('Yoga: CoM relative to the reference-selected support foot (each policy foot frame)')
fig.tight_layout()
fig.savefig(out/'yoga_com_support_snapshots.png',dpi=170)
plt.close(fig)
