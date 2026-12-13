"""One shuffled pass over all four-step NAV2 frames, with DDP and length-banded batches."""
import argparse
import collections
import contextlib
import datetime
import hashlib
import io
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

import nav2_lora_model_20261028 as lora
from bridge_model import Model
from egg4_prompt import prompt
from natural27 import MANIFEST_SHA as RELEASE_SHA, ALPHABET, action_targets

def write_json(path,doc):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,indent=2));tmp.replace(path)

class Frames:
    def __init__(self,release,processor):
        self.root = release.parent
        self.shards = json.loads((release/'shards.json').read_bytes())
        self.frames = np.load(release/'frames.npy', mmap_mode='r')
        self.episodes = json.loads((release/'episodes.json').read_bytes())
        self.processor=processor
        self.handles=collections.OrderedDict()

    def __len__(self):return len(self.frames)

    def __getitem__(self,index):
        f=self.frames[index]
        eid,text,expert=self.episodes[f['episode']]
        sid=int(f['shard']);step=int(f['step'])
        if sid not in self.handles:
            if len(self.handles)>=64:os.close(self.handles.popitem(last=False)[1])
            self.handles[sid]=os.open(self.root/self.shards[sid]['archive'],os.O_RDONLY)
        fd=self.handles[sid];self.handles.move_to_end(sid)
        jpg=os.pread(fd,int(f['size']),int(f['offset']))
        with Image.open(io.BytesIO(jpg)) as im:image=im.convert('RGB')
        target = action_targets(f)
        chat=prompt(self.processor,text,expert[max(0,step-16):step])
        return image,chat,f['heat'],target

    def batch(self,rows):
        images,chats,heat,actions=zip(*rows)
        inputs=self.processor(images=list(images),text=list(chats),padding=True,return_tensors='pt')
        return dict(inputs),torch.from_numpy(np.stack(heat)),torch.from_numpy(np.stack(actions))

def schedule(frames,bands,sizes,world):
    rng=np.random.default_rng(20261211)
    frame_bands=bands[frames['episode']]
    batches=[];tail=[]
    for b,size in enumerate(sizes):
        ids=np.flatnonzero(frame_bands==b)
        rng.shuffle(ids)
        complete=len(ids)//world*world
        tail.extend(ids[complete:])
        for begin in range(0,complete,world*size):
            batches.append((b,ids[begin:min(begin+world*size,complete)]))
    if tail:
        assert len(tail)%world==0
        batches.append((3,np.asarray(tail)))
    rng.shuffle(batches)
    order=np.concatenate([ids for _,ids in batches])
    assert np.array_equal(np.sort(order),np.arange(len(frames)))
    # A small true batch first gives an early, inexpensive resumable checkpoint.
    smallest=min(range(len(batches)),key=lambda i:len(batches[i][1]))
    batches[0],batches[smallest]=batches[smallest],batches[0]
    sig=hashlib.sha256()
    for b,ids in batches:
        sig.update(np.asarray([b,len(ids)],dtype='<i8').tobytes());sig.update(ids.astype('<i8',copy=False).tobytes())
    return batches,sig.hexdigest()

def run(args):
    from transformers import AutoModel, AutoProcessor
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    rank=dist.get_rank();world=dist.get_world_size();assert world == 2
    torch.manual_seed(20261211)
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    ds=Frames(args.release,processor);xy=np.load(args.release/'grid.npy');bands=np.load(args.work/'episode_band.npy')
    profiles=[json.loads((args.work/f'probe-{n}.json').read_text()) for n in range(4)]
    sizes=[p['micro'] for p in profiles]
    batches,plan_sha=schedule(ds.frames,bands,sizes,4)
    if plan_sha != 'b3d42a5551a602a99a033a5910c597bedb986b33c8ad6e56a78b103a0827ada5':
        raise ValueError('Frame order or length-band configuration differs from the reference run')
    net=Model(AutoModel.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True).cuda(),cell_xy=xy).cuda()
    assert len(net.targets)==40 and all(('lora_' in k)==p.requires_grad for k,p in net.backbone.named_parameters())
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=6e-5,weight_decay=.01)
    checkpoint=args.work/'resume.pt';start=0;seen=0
    if checkpoint.is_file():
        state=torch.load(checkpoint,weights_only=True,map_location='cpu',mmap=True)
        assert state['plan_sha']==plan_sha and state.get('release_sha256')==RELEASE_SHA
        assert torch.equal(state['model']['cell_xy_m'],torch.from_numpy(xy))
        net.head.load_state_dict(state['model']['head']);net.input_projection.load_state_dict(state['model']['input_projection'])
        lora.load_adapter(net,state['model']['adapter']);opt.load_state_dict(state['optimizer'])
        start=state['update'];seen=state['seen'];del state
    assert seen==sum(len(ids) for _,ids in batches[:start])
    net.train();ddp=DDP(net,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True)
    if rank==0:
        args.publish.mkdir(exist_ok=True,parents=True)
        config=dict(world=world,epochs=1,frames=len(ds),episodes=len(ds.episodes),release_sha256=RELEASE_SHA,plan_sha=plan_sha,
                    updates=len(batches),profiles=profiles,global_batches=[4*n for n in sizes],memory=False,
                    model=str(args.model),release=str(args.release),language_lora_targets=40,rank=8,alpha=16,history=16,
                    action_padding='ignore after first STOP',heat_pos_weight=10,peak_lr=6e-5,warmup=30,start=start)
        for root in [args.work,args.publish]:write_json(root/'training-config.json',config)
        print('TRAINING',json.dumps(config),flush=True)
    # A retry may split measured local batches without changing shuffle, effective batch or LR.
    pieces=[]
    slices=[]
    for band,ids in batches[start:]:
        local_ids=ids[rank::world]
        micro_cap=min(args.split,(128,96,64,48)[band])
        chunks=np.array_split(local_ids,math.ceil(len(local_ids)/micro_cap))
        pieces.extend(chunks);slices.append(len(chunks))
    loader=DataLoader(ds,batch_sampler=pieces,num_workers=args.workers,collate_fn=ds.batch,
                      pin_memory=True,persistent_workers=True,prefetch_factor=1)
    iterator=iter(loader)
    params=[p for p in net.parameters() if p.requires_grad]
    for pos,(b,ids) in enumerate(batches[start:],start):
        u=pos+1
        torch.cuda.reset_peak_memory_stats();at=time.monotonic()
        parts=[next(iterator) for _ in range(slices[pos-start])]
        nt=sum(int((a!=-100).sum()) for _,_,a in parts)
        count=torch.tensor(nt,device='cuda');dist.all_reduce(count)
        lr=6e-5*(u/30 if u<=30 else .5*(1+math.cos(math.pi*(u-30)/max(1,len(batches)-30))))
        for pg in opt.param_groups:pg['lr']=lr
        opt.zero_grad(set_to_none=True)
        hm_total=torch.zeros((),device='cuda');ac_total=torch.zeros_like(hm_total)
        for j,(inputs,heat,action) in enumerate(parts):
            with ddp.no_sync() if j+1<len(parts) else contextlib.nullcontext():
                x={k:v.cuda(non_blocking=True) for k,v in inputs.items()}
                h,a=ddp(x)
                lh=F.binary_cross_entropy_with_logits(h.float(),heat.cuda(non_blocking=True),pos_weight=h.new_tensor(10.),reduction='sum')/heat.shape[-1]
                la=F.cross_entropy(a.flatten(0,2).float(),action.cuda(non_blocking=True).flatten(),ignore_index=-100,reduction='sum')
                loss=lh*world/len(ids)+la*world/count.clamp_min(1)
                loss.backward()
                hm_total+=lh.detach();ac_total+=la.detach()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        metrics=torch.stack([hm_total/len(ids),ac_total/count.clamp_min(1)])
        dist.all_reduce(metrics)
        assert torch.isfinite(metrics).all()
        seen+=len(ids)
        peak=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],dtype=torch.int64,device='cuda')
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        if rank==0 and (u<=10 or u%10==0 or u==len(batches)):
            record=dict(update=u,total_updates=len(batches),frames=seen,band=b,global_batch=len(ids),ranks=world,micro_splits=len(parts),
                        heat_loss=metrics[0].item(),action_loss=metrics[1].item(),action_tokens=count.item(),lr=lr,
                        grad_norm=norm.item(),max_allocated_GiB=round(peak[0].item()/2**30,2),max_reserved_GiB=round(peak[1].item()/2**30,2),
                        seconds=round(time.monotonic()-at,3))
            print(json.dumps(record),flush=True)
            write_json(args.work/'progress.json',record)
            if u<=2 or u%50==0 or u==len(batches):write_json(args.publish/'progress.json',record)
        final=u==len(batches)
        save_now=u==1 or u%20==0 or final
        if save_now:
            if rank==0:
                state=net.checkpoint(u,dict(cell_xy_m=torch.from_numpy(xy),alphabet=ALPHABET,memory=False,backbone_path=str(args.model)))
                data=dict(model=state,optimizer=opt.state_dict(),update=u,seen=seen,release_sha256=RELEASE_SHA,plan_sha=plan_sha)
                tmp=checkpoint.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(checkpoint)
                reloaded=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
                assert reloaded['update']==u and torch.equal(reloaded['model']['cell_xy_m'],state['cell_xy_m'])
                del reloaded,data,state
                if u==1 or u%200==0 or final:
                    # Use alternating persistent slots; advance the pointer only after a complete copy.
                    slot=(u//200)%2 if not final else 1
                    dst=args.publish/f'resume-{slot}.pt'
                    shutil.copyfile(checkpoint,dst)
                    assert dst.stat().st_size==checkpoint.stat().st_size
                    write_json(args.publish/'latest.json',dict(file=dst.name,update=u,frames=seen,bytes=dst.stat().st_size,release_sha256=RELEASE_SHA))
                print('CHECKPOINT',u,checkpoint.stat().st_size,flush=True)
            dist.barrier()
    assert seen==648572
    if rank==0:
        write_json(args.publish/'COMPLETE.json',dict(updates=len(batches),frames=seen,release_sha256=RELEASE_SHA))
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','release','model','publish'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--split',type=int,default=1);p.add_argument('--workers',type=int,default=4)
    run(p.parse_args())
