"""Process-local training change. Never patch the installed GR00T source."""
import os, runpy
from pathlib import Path
import torch

def lengths(batch_size,device):
    selected=int(os.environ['Q16_TICKS'])
    assert selected in (4,5,6)
    bucket=torch.randint(4,(batch_size,),device=device)
    varied=torch.randint(4,7,(batch_size,),device=device)
    return torch.where(bucket==0,0,torch.where(bucket==1,varied,selected))

if __name__=='__main__':
    from gr00t.model.gr00t_n1d7 import gr00t_n1d7 as model
    assert callable(model.g1_prefix_lengths)
    model.g1_prefix_lengths=lengths
    print('q16 prefix schedule',os.environ['Q16_TICKS'],flush=True)
    runpy.run_path(str(Path(__file__).resolve().parents[4]/'vla/tools/launch_finetune_testonly.py'),run_name='__main__')
