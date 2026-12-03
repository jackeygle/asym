"""Estimate object and dock landmarks with a multiscale heatmap network."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from submission.controller import PushTeacher
from submission.staging import StagingController

def conv(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class LandmarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(3,16,2),conv(16,16))
        self.mid=nn.Sequential(conv(16,32,2),conv(32,32))
        self.deep=nn.Sequential(conv(32,48,2),conv(48,48),conv(48,64,2),conv(64,64))
        self.decode=conv(96,32)
        self.head=nn.Sequential(conv(48,24),nn.Conv2d(24,8,1))
    def forward(self,x):
        a=self.stem(x); b=self.mid(a); c=self.deep(b)
        fused=self.decode(torch.cat((b,F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False)),1))
        return self.head(torch.cat((a,F.interpolate(fused,size=a.shape[-2:],mode='bilinear',align_corners=False)),1))

def decode(heatmaps):
    flat=heatmaps.flatten(1);idx=flat.argmax(1)
    w=heatmaps.shape[2];h=heatmaps.shape[1]
    d=torch.arange(-2,3,device=flat.device)
    xs=((idx%w)[:,None]+d).clamp(0,w-1)
    ys=((idx//w)[:,None]+d).clamp(0,h-1)
    coords=ys[:,:,None]*w+xs[:,None,:]
    weights=flat.gather(1,coords.flatten(1)).softmax(1).reshape(-1,5,5)
    return 2*torch.stack(((weights.sum(1)*xs).sum(1),(weights.sum(2)*ys).sum(1)),1).cpu().numpy()

WORLD=np.array([[-.28,-.28],[.28,-.28],[.28,.28],[-.28,.28]])
def camera_map(corners):
    homogeneous=np.column_stack((corners,np.ones(4)))
    zeros=np.zeros_like(homogeneous)
    top=np.column_stack((homogeneous,zeros,-corners*WORLD[:,0,None]))
    bottom=np.column_stack((zeros,homogeneous,-corners*WORLD[:,1,None]))
    return np.append(np.linalg.solve(np.vstack((top,bottom)),WORLD.T.ravel()),1).reshape(3,3)

class LandmarkPolicy:
    def __init__(self,path,variant=None):
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.variant=state['variant'] if variant is None else variant
        self.net=LandmarkNet().eval()
        self.net.load_state_dict(state['model'])
        torch.set_num_threads(1)
        self.reset()

    def reset(self):
        if self.variant == 13:
            from submission.planned import PlannedController
            self.control = PlannedController()
        else:
            self.control=PushTeacher() if self.variant==9 else StagingController(self.variant)
        self.map=None
        self.dock=None

    @torch.inference_mode()
    def act(self,rgb,proprio):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1).unsqueeze(0).float()/255
        coords=decode(self.net(x)[0])
        if self.map is None:
            try: self.map=camera_map(coords[4:])
            except np.linalg.LinAlgError: return np.zeros(2,dtype=np.float32)
        world=np.column_stack((coords[:4],np.ones(4)))@self.map.T
        pts=world[:,:2]/world[:,2:]
        if self.dock is None: self.dock=pts[2:].copy()
        pos,edge=pts[:2];target,orientation=self.dock
        byaw=np.arctan2(*(edge-pos)[::-1]);yaw=np.arctan2(*(orientation-target)[::-1])
        err=abs(np.arctan2(np.sin(yaw-byaw),np.cos(yaw-byaw)))
        info=dict(block_pos=pos,target_pos=target,ee_pos=proprio[:2],block_yaw=byaw,target_yaw=yaw,yaw_err=err,
                  in_dock_zone=np.linalg.norm(pos-target)<.020 and err<.17)
        return self.control.act(info).astype(np.float32)
