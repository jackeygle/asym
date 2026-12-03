from pathlib import Path
import numpy as np
import torch
from submission.keypoints import LandmarkNet

def main():
    torch.manual_seed(19)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=True
    all_images=[]; all_xy=[]
    for path in sorted(Path('runs/v2').glob('train-*.npz')):
        with np.load(path) as arr:
            all_images.append(arr['rgb']);all_xy.append(arr['xy'])
    assert len(all_xy)==10
    x=torch.from_numpy(np.concatenate(all_images)).to('cuda')
    y=torch.from_numpy(np.concatenate(all_xy)).to('cuda')/2
    print('training frames:',len(x),flush=True)
    net=LandmarkNet().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    epochs=24
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    grid=torch.arange(64,device='cuda')
    for ep in range(epochs):
        for ids in torch.randperm(len(x),device='cuda').split(96):
            im=x[ids].permute(0,3,1,2).float()/255
            im=(im*torch.empty(len(ids),3,1,1,device='cuda').uniform_(.82,1.18)).clamp(0,1)
            pts=y[ids]
            gx=(grid-pts[:,:,0,None]).square()
            gy=(grid-pts[:,:,1,None]).square()
            target=(-(gx[:,:,None,:]+gy[:,:,:,None])/1.8).flatten(2).softmax(2)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                logits=net(im)
            loss=-(logits.float().flatten(2).log_softmax(2)*target).sum(2).mean()
            opt.zero_grad();loss.backward();opt.step()
        sched.step()
        print(ep+1,loss.item(),flush=True)
        if ep+1 in (8,16,24):
            torch.save(dict(model=net.state_dict(),variant=9),'runs/v2/landmarks-%d.pt'%(ep+1))
if __name__=='__main__':main()
