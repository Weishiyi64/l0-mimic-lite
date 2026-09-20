import sys
from pathlib import Path
import active_adaptation as aa
original=aa.init
def init(*args,**kwargs):
    result=original(*args,**kwargs)
    import reference_reward
    return result
aa.init=init
sys.path.insert(0,'/workspace/l0_mimic-lite/projects/mimic-lite/scripts')
import train
train.main()
