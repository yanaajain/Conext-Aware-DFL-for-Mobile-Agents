"""Measured, synchronous, context-aware MNIST federation experiment."""
import argparse, copy, hashlib, json, math, sys, time, platform
from pathlib import Path
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.datasets import MNIST
from torchvision.transforms import functional as TF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import trange

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'location_based_dfl_mobile_agents_draft'))
from src.models.mnist_cnn import SmallMNISTCNN

CONTEXTS = ['Normal','Rain','Fog','Congestion','Narrow roads','Construction']
METHODS = ['CFL','DFL','Cached-DFL (LRU)','Context-Aware DFL']
COLORS = ['tab:blue','tab:orange','tab:green','tab:purple']
SWITCH_COLUMNS = ['round','agent_id','method','source_zone','destination_zone','source_context','destination_context','old_model_id','selected_model_id','pre_activation_accuracy','post_activation_accuracy','accuracy_delta_pp','accuracy_after_next_round','accuracy_after_three_rounds','cache_hit','selection_reason','recovery_time_rounds']
SELECTION_COLUMNS = ['method','round','agent_id','destination','observed_context','candidate_model_id','model_source','candidate_context','similarity','validation_accuracy','freshness','destination_relevance','utility_score','priority_tier','compatibility_passed','selected','rejection_reason','already_cached','trigger']
ZONES = [('City A','Normal',0,0),('City A','Congestion',1,0),
         ('City A','Construction',2,0),('Inter-city','Narrow roads',3,0),
         ('City B','Normal',4,0),('City B','Rain',5,0),('City B','Fog',6,0)]
ADJ = {i: [j for j in range(7) if abs(i-j)==1] for i in range(7)}

def observe(zone):
    """Replace this metadata sensor adapter with actual zone/sensor messages later."""
    city, context, x, y = ZONES[zone]
    return dict(city=city, context=context, x=x, y=y)

def transform(x, context, seed):
    g = torch.Generator().manual_seed(seed)
    if context == 'Rain':
        noise = torch.randn(x.shape, generator=g)*.16
        streak = (torch.rand((len(x),1,1,28),generator=g)>.91).float()*.22
        return (x+noise+streak).clamp(0,1)
    if context == 'Fog': return .3+.55*TF.gaussian_blur(x,[5,5],[1.5,1.5])
    if context == 'Narrow roads': return TF.resize(TF.center_crop(x,[24,24]),[28,28],antialias=True)
    if context == 'Construction': return TF.affine(x,angle=12,translate=[2,1],scale=.95,shear=3)
    return x.clone()

def similarity(a,b):
    if a==b: return 1.
    if {a,b} <= {'Normal','Congestion'}: return .8
    if {a,b} <= {'Rain','Fog'} or {a,b} <= {'Narrow roads','Construction'}: return .6
    return .2

def scores(entry,city,context,r):
    s=similarity(entry['context'],context)
    f=math.exp(-max(0,r-entry['round'])/10)
    d=.6*float(entry['city']==city)+.4*float(entry['context']==context)
    a=entry['accuracy']; u=.35*s+.25*a+.20*f+.20*d
    tier=1 if entry['city']==city and entry['context']==context else 2 if entry['context']==context else 3 if entry['city']==city else 4
    return s,a,f,d,u,tier

def average(states,weights):
    w=np.array(weights)/sum(weights)
    return {k:sum(s[k]*float(v) for s,v in zip(states,w)) for k in states[0]}

def routes(rounds,period,seed):
    rng=np.random.default_rng(seed); schedule=[]
    # Seeded valid walks, with an explicit backtrack ensuring revisits.
    for a,start in enumerate([0,1,5,6]):
        walk=[start]
        for b in range((rounds-1)//period+1):
            walk.append(walk[-2] if b==2 else int(rng.choice(ADJ[walk[-1]])))
        for r in range(1,rounds+1):
            b=(r-1)//period; z=walk[b]; nxt=walk[b+1]; o=observe(z)
            schedule.append(dict(round=r,agent_id=f'car{a+1}',city=o['city'],zone=z,
                environment=o['context'],next_zone=nxt,x_position=o['x'],y_position=o['y'],
                route_event='transition' if r>1 and (r-1)%period==0 else 'stay'))
    return pd.DataFrame(schedule)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--rounds',type=int,default=50)
    p.add_argument('--train-samples',type=int,default=12000); p.add_argument('--validation-samples',type=int,default=800)
    p.add_argument('--test-samples',type=int,default=500); p.add_argument('--full-data',action='store_true')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--local-epochs',type=int,default=1)
    p.add_argument('--batch-size',type=int,default=64); p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--cache-capacity',type=int,default=8); p.add_argument('--threshold',type=float,default=.55)
    p.add_argument('--local-weight',type=float,default=.7); p.add_argument('--transition-period',type=int,default=10)
    p.add_argument('--distance',type=float,default=1.1); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cpu'); p.add_argument('--output',default='results/non_iid_50_epochs')
    args=p.parse_args(); started=time.time(); out=ROOT/args.output
    if min(args.rounds,args.local_epochs,args.cache_capacity,args.batch_size,args.transition_period)<=0: p.error('Round, epoch, cache, batch and transition counts must be positive')
    if min(args.train_samples,args.validation_samples,args.test_samples)<10: p.error('Each sample budget must be at least 10')
    if args.train_samples+args.validation_samples>60000 and not args.full_data: p.error('Training and validation budgets exceed MNIST training population')
    for d in ['csv','graphs','checkpoints','config','logs']: (out/d).mkdir(parents=True,exist_ok=True)
    def status(state,**kw): (out/'config/status.json').write_text(json.dumps(dict(status=state,**kw),indent=2))
    status('running'); torch.set_num_threads(args.threads); torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True); device=torch.device(args.device)
    (out/'config/config.json').write_text(json.dumps(vars(args),indent=2))
    versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__)
    (out/'config/dependencies.json').write_text(json.dumps(versions,indent=2))
    train=MNIST(str(ROOT/'experiments/mnist_context_50/data'),train=True,download=True)
    test=MNIST(str(ROOT/'experiments/mnist_context_50/data'),train=False,download=True)
    rng=np.random.default_rng(args.seed); manifest=[]; train_ids=[[] for _ in range(4)]; val_ids=[]; test_ids=[]
    ntrain=60000-args.validation_samples if args.full_data else args.train_samples
    for d in range(10):
        ids=rng.permutation(np.where(train.targets.numpy()==d)[0]); nv=args.validation_samples//10
        val_ids.extend(ids[:nv]); chosen=ids[nv:nv+ntrain//10]
        # Each class has one dominant vehicle (76%); each other gets 8%.
        chunks=np.split(chosen,[int(len(chosen)*.76),int(len(chosen)*.84),int(len(chosen)*.92)])
        order=[d%4]+[a for a in range(4) if a!=d%4]
        for a,chunk in zip(order,chunks): train_ids[a].extend(chunk.tolist())
        test_ids.extend(rng.permutation(np.where(test.targets.numpy()==d)[0])[:args.test_samples//10])
    assert len(set(sum(train_ids,[])))==sum(map(len,train_ids))
    assert not set(sum(train_ids,[])) & set(val_ids)
    transform_config=json.dumps(dict(rain_noise=.16,rain_streak=.22,fog_sigma=1.5,fog_contrast=.55,crop=24,affine_angle=12,seed=args.seed))
    for a,ids in enumerate(train_ids):
        for i in ids: manifest.append(dict(sample_id=f'train:{i}',original_index=i,split='train',agent_id=f'car{a+1}',digit=int(train.targets[i]),context_transform_configuration=transform_config))
    for split,ids,base in [('validation',val_ids,train),('test',test_ids,test)]:
        for i in ids: manifest.append(dict(sample_id=f'{"test" if split=="test" else "train"}:{i}',original_index=int(i),split=split,agent_id='shared',digit=int(base.targets[i]),context_transform_configuration=transform_config))
    pd.DataFrame(manifest).to_csv(out/'csv/dataset_manifest.csv',index=False)
    dist=[]
    for a,ids in enumerate(train_ids):
        for d in range(10):
            n=int((train.targets[ids]==d).sum()); dist.append(dict(agent_id=f'car{a+1}',digit=d,sample_count=n,percentage=100*n/len(ids),partition_type='non-IID',seed=args.seed))
    pd.DataFrame(dist).to_csv(out/'csv/agent_dataset_distribution.csv',index=False)
    def tensors(base,ids,context,seed):
        x=transform(base.data[ids].float().unsqueeze(1)/255,context,seed); y=base.targets[ids]
        return x.to(device),y.to(device)
    # Fixed test and validation inputs; congestion uses a fixed subset favouring 0..3.
    def shifted(ids,base): return [i for i in ids if int(base.targets[i])<4 or int(i)%4==0]
    tests={c:tensors(test,shifted(test_ids,test) if c=='Congestion' else test_ids,c,args.seed+100) for c in CONTEXTS}
    vals={c:tensors(train,shifted(val_ids,train) if c=='Congestion' else val_ids,c,args.seed+200) for c in CONTEXTS}
    locals_={(a,c):tensors(train,ids,c,args.seed+300+a) for a,ids in enumerate(train_ids) for c in CONTEXTS}
    # Congestion changes frequencies through weighted sampling without sharing or duplicating IDs between agents.
    net=SmallMNISTCNN().to(device); initial=copy.deepcopy(net.state_dict())
    model_bytes=sum(v.numel()*v.element_size() for v in initial.values())
    def evaluate(state,data):
        net.load_state_dict(state); net.eval(); correct=loss=0.; x,y=data
        with torch.no_grad():
            for b in range(0,len(y),256):
                z=net(x[b:b+256]); loss+=nn.functional.cross_entropy(z,y[b:b+256],reduction='sum').item(); correct+=(z.argmax(1)==y[b:b+256]).sum().item()
        return correct/len(y),loss/len(y)
    def train_local(state,a,c,r):
        net.load_state_dict(state); net.train(); opt=torch.optim.Adam(net.parameters(),lr=args.lr)
        x,y=locals_[a,c]; g=torch.Generator().manual_seed(args.seed+1000*r+a)
        total=count=0
        for _ in range(args.local_epochs):
            ix=torch.multinomial(torch.where(y.cpu()<4,4.,1.),len(y),replacement=True,generator=g) if c=='Congestion' else torch.randperm(len(y),generator=g)
            for b in range(0,len(y),args.batch_size):
                sel=ix[b:b+args.batch_size].to(device); opt.zero_grad(); z=net(x[sel]); loss=nn.functional.cross_entropy(z,y[sel]); loss.backward(); opt.step()
                total+=loss.item()*len(sel); count+=len(sel)
        return copy.deepcopy(net.state_dict()),total/count
    route=routes(args.rounds,args.transition_period,args.seed); route.to_csv(out/'csv/vehicle_routes.csv',index=False)
    rows=[]; diagnostic=[]; switches=[]; decisions=[]; transfers=[]; timings={}; verification={}
    def save_rows(name,data):
        columns=SWITCH_COLUMNS if name=='context_switch_accuracy' else SELECTION_COLUMNS if name=='model_selection_log' else None
        pd.DataFrame(data,columns=columns).to_csv(out/f'csv/{name}.csv',index=False)
    def entry(state,a,r,z,acc):
        o=observe(z); return dict(id=f'car{a+1}-{r}-{z}',source=f'car{a+1}',city=o['city'],context=o['context'],round=r,version=r,accuracy=acc,samples=len(train_ids[a]),access=r,state=copy.deepcopy(state))
    def transfer(m,r,sender,receiver,e,kind,context,accepted,reason,trigger):
        transfers.append(dict(method=m,round=r,sender=sender,receiver=receiver,model_id=e['id'],transfer_type=kind,source_context=e['context'],destination_context=context,model_size_bytes=model_bytes if kind!='local cache activation' else 0,accepted=accepted,rejection_reason=reason,trigger=trigger))
    def put(cache,e,city,c,r,aware):
        # Replace versions of the same source/context, preserving other contexts.
        for key in list(cache):
            old=cache[key]
            if (old['source'],old['city'],old['context'])==(e['source'],e['city'],e['context']): del cache[key]
        incoming=copy.deepcopy(e); incoming['access']=r
        cache[e['id']]=incoming; cache.move_to_end(e['id'])
        while len(cache)>args.cache_capacity:
            k=min(cache,key=lambda k:scores(cache[k],city,c,r)[4]) if aware else next(iter(cache))
            del cache[k]
    # Invariant checks on score/gate; further measured checks below.
    dummy=entry(initial,0,0,0,.5)
    assert scores(dummy,'City A','Normal',0)[4]>scores(dummy,'City B','Rain',20)[4]
    assert similarity('Normal','Rain')<args.threshold
    verification.update(disjoint_training=True,validation_disjoint=True,utility_changes=True,incompatible_gate=True)
    assert all(len(set(train.targets[ids].tolist()))==10 for ids in train_ids)
    assert len({tuple((train.targets[ids]==d).sum().item() for d in range(10)) for ids in train_ids})==4
    for c in CONTEXTS:
        probe=train.data[:2].float().unsqueeze(1)/255
        assert torch.equal(transform(probe,c,args.seed),transform(probe,c,args.seed))
    for a in route.agent_id.unique():
        walk=route[route.agent_id==a].zone.tolist()
        assert all(v==u or v in ADJ[u] for u,v in zip(walk,walk[1:]))
    verification.update(distinct_label_skews=True,fixed_transform_reproducibility=True,graph_valid_routes=True)
    for m in METHODS:
        mt=time.time(); states=[copy.deepcopy(initial) for _ in range(4)]; active=['initial']*4; caches=[OrderedDict() for _ in range(4)]; lastzones=[None]*4
        for r in trange(1,args.rounds+1,desc=m):
            rr=route[route['round']==r].set_index('agent_id'); zones=[int(rr.loc[f'car{a+1}','zone']) for a in range(4)]
            observations=[observe(z) for z in zones]
            reachable=lambda a,b: a!=b and abs(observations[a]['x']-observations[b]['x'])<=args.distance
            aware=m==METHODS[3]; cached=m in METHODS[2:]
            # Handoff activation uses only the cache populated in prior rounds.
            for a,o in enumerate(observations):
                if lastzones[a] is not None and zones[a]!=lastzones[a]:
                    old=active[a]; pre=evaluate(states[a],tests[o['context']])[0]; hit=False; reason='no switching baseline'
                    candidates=list(caches[a].values()); selected=None
                    if cached and candidates:
                        selected=max(candidates,key=lambda e:e['access']) if not aware else min(candidates,key=lambda e:(scores(e,o['city'],o['context'],r)[5],-scores(e,o['city'],o['context'],r)[4]))
                        if aware and similarity(selected['context'],o['context'])<args.threshold: selected=None
                    if aware:
                        for e in candidates:
                            s,v,f,d,u,t=scores(e,o['city'],o['context'],r)
                            decisions.append(dict(method=m,round=r,agent_id=f'car{a+1}',destination=o['city'],observed_context=o['context'],candidate_model_id=e['id'],model_source=e['source'],candidate_context=e['context'],similarity=s,validation_accuracy=v,freshness=f,destination_relevance=d,utility_score=u,priority_tier=t,compatibility_passed=s>=args.threshold,selected=e is selected,rejection_reason='' if e is selected else 'lower tier/utility' if s>=args.threshold else 'incompatible',already_cached=True,trigger='after entering destination'))
                    if selected:
                        states[a]=copy.deepcopy(selected['state']); active[a]=selected['id']; hit=True; selected['access']=r; caches[a].move_to_end(selected['id'])
                        reason='most recently accessed cached weights' if not aware else f'priority tier {scores(selected,o["city"],o["context"],r)[5]}, then utility'
                        transfer(m,r,f'car{a+1}',f'car{a+1}',selected,'local cache activation',o['context'],True,'','handoff')
                    elif cached: reason='cache miss: no compatible available weights' if aware else 'cache miss: empty cache'
                    post=evaluate(states[a],tests[o['context']])[0]
                    switches.append(dict(round=r,agent_id=f'car{a+1}',method=m,source_zone=lastzones[a],destination_zone=zones[a],source_context=observe(lastzones[a])['context'],destination_context=o['context'],old_model_id=old,selected_model_id=active[a],pre_activation_accuracy=pre,post_activation_accuracy=post,accuracy_delta_pp=100*(post-pre),accuracy_after_next_round=np.nan,accuracy_after_three_rounds=np.nan,cache_hit=hit if cached else 'N/A',selection_reason=reason,recovery_time_rounds=np.nan))
                lastzones[a]=zones[a]
            trained=[]; losses=[]; entries=[]
            for a,o in enumerate(observations):
                st,loss=train_local(states[a],a,o['context'],r); trained.append(st); losses.append(loss)
                va=evaluate(st,vals[o['context']])[0]; entries.append(entry(st,a,r,zones[a],va))
            if r==1: verification[m+'_weights_changed']=any(not torch.equal(initial[k],trained[0][k]) for k in initial)
            if m=='CFL':
                global_state=average(trained,list(map(len,train_ids))); states=[copy.deepcopy(global_state) for _ in range(4)]; active=[f'global-{r}']*4
                for a,e in enumerate(entries):
                    transfer(m,r,e['source'],'central',e,'infrastructure upload',e['context'],True,'','FedAvg')
                    transfer(m,r,'central',e['source'],dict(e,id=f'global-{r}'),'infrastructure download',e['context'],True,'','FedAvg')
            else:
                states=copy.deepcopy(trained); active=[e['id'] for e in entries]
                for a,o in enumerate(observations):
                    if cached: put(caches[a],entries[a],o['city'],o['context'],r,aware)
                    accepted=[]
                    for b,e in enumerate(entries):
                        if not reachable(a,b): continue
                        ok=not aware or similarity(e['context'],o['context'])>=args.threshold
                        transfer(m,r,e['source'],f'car{a+1}',e,'V2V exchange',o['context'],ok,'' if ok else 'compatibility below threshold','round exchange')
                        if ok:
                            accepted.append(e['state'])
                            if cached: put(caches[a],e,o['city'],o['context'],r,aware)
                    if accepted:
                        states[a]=average([trained[a],average(accepted,[1]*len(accepted))],[args.local_weight,1-args.local_weight]) if aware else average([trained[a]]+accepted,[1]*(1+len(accepted)))
                        active[a]=f'car{a+1}-mixed-{r}'
                # Snapshot actual mixed weights for later handoffs.
                if cached:
                    for a,o in enumerate(observations):
                        e=entry(states[a],a,r,zones[a],evaluate(states[a],vals[o['context']])[0]); e['id']=active[a]
                        put(caches[a],e,o['city'],o['context'],r,aware)
                # Prefetch only previously trained weights held by a reachable peer.
                if aware and r%args.transition_period==0 and r<args.rounds:
                    snapshot=copy.deepcopy(caches)
                    for a in range(4):
                        dest=observe(int(rr.loc[f'car{a+1}','next_zone'])); options=[]
                        for b in range(4):
                            if reachable(a,b):
                                options.extend((b,e) for e in snapshot[b].values() if e['id'] not in caches[a])
                        pick=min(options,key=lambda be:(scores(be[1],dest['city'],dest['context'],r)[5],-scores(be[1],dest['city'],dest['context'],r)[4])) if options else None
                        if pick and similarity(pick[1]['context'],dest['context'])<args.threshold: pick=None
                        for b,e in options:
                            s,v,f,d,u,t=scores(e,dest['city'],dest['context'],r); chosen=pick is not None and e['id']==pick[1]['id'] and b==pick[0]
                            decisions.append(dict(method=m,round=r,agent_id=f'car{a+1}',destination=dest['city'],observed_context=dest['context'],candidate_model_id=e['id'],model_source=f'car{b+1}',candidate_context=e['context'],similarity=s,validation_accuracy=v,freshness=f,destination_relevance=d,utility_score=u,priority_tier=t,compatibility_passed=s>=args.threshold,selected=chosen,rejection_reason='' if chosen else 'incompatible' if s<args.threshold else 'lower tier/utility',already_cached=False,trigger='before entering destination'))
                        if pick:
                            b,e=pick; put(caches[a],e,dest['city'],dest['context'],r,True)
                            transfer(m,r,f'car{b+1}',f'car{a+1}',e,'prefetch',dest['context'],True,'','before entering destination')
            for a,o in enumerate(observations):
                acc,loss=evaluate(states[a],tests[o['context']]); rows.append(dict(round=r,method=m,agent_id=f'car{a+1}',partition_type='non-IID',active_city=o['city'],active_context=o['context'],test_accuracy=acc,test_loss=loss,local_train_loss=losses[a],active_model_id=active[a]))
                for c in CONTEXTS[:4]: diagnostic.append(dict(round=r,method=m,agent_id=f'car{a+1}',context=c,test_accuracy=evaluate(states[a],tests[c])[0]))
                for sw in switches:
                    if sw['method']==m and sw['agent_id']==f'car{a+1}' and sw['round']<=r:
                        age=r-sw['round']; destination_acc=evaluate(states[a],tests[sw['destination_context']])[0] if age<=3 else None
                        if age==1: sw['accuracy_after_next_round']=destination_acc
                        if age==3: sw['accuracy_after_three_rounds']=destination_acc
                        if pd.isna(sw['recovery_time_rounds']) and o['context']==sw['destination_context']:
                            # Recovery threshold is the pre-handoff destination accuracy.
                            da=destination_acc if destination_acc is not None else evaluate(states[a],tests[sw['destination_context']])[0]
                            if da>=sw['pre_activation_accuracy']: sw['recovery_time_rounds']=age
            save_rows('accuracy_by_round',rows); save_rows('context_switch_accuracy',switches)
            print(f'{m} round {r}: mean accuracy {np.mean([x["test_accuracy"] for x in rows[-4:]]):.4f}',flush=True)
            with (out/'logs/run.log').open('a',encoding='utf-8') as log_file:
                log_file.write(f'{m},round={r},mean_accuracy={np.mean([x["test_accuracy"] for x in rows[-4:]]):.8f}\n')
        timings[m]=time.time()-mt
        torch.save(dict(states=states,caches=caches,active_ids=active),out/'checkpoints'/f'{METHODS.index(m)}_final.pt')
    save_rows('model_selection_log',decisions); save_rows('model_transfers',transfers); save_rows('diagnostic_accuracy_by_round',diagnostic)
    df=pd.DataFrame(rows); sw=pd.DataFrame(switches,columns=SWITCH_COLUMNS); tx=pd.DataFrame(transfers)
    assert len(df)==args.rounds*4*4 and df.test_accuracy.between(0,1).all()
    for row in tx[tx.transfer_type.isin(['V2V exchange','prefetch'])].itertuples():
        send=route[(route['round']==row.round)&(route.agent_id==row.sender)].iloc[0]
        recv=route[(route['round']==row.round)&(route.agent_id==row.receiver)].iloc[0]
        assert abs(send.x_position-recv.x_position)<=args.distance
    verification.update(every_method_every_round=True,transfers_obey_links=True)
    wide=df.groupby(['round','method']).test_accuracy.mean().unstack().reindex(columns=METHODS)
    wide.rename(columns={METHODS[2]:'Cached_DFL_LRU',METHODS[3]:'Context_Aware_DFL'}).to_csv(out/'csv/comparison_50_rounds.csv')
    summary=[]
    for m in METHODS:
        s=sw[sw.method==m]; t=tx[(tx.method==m)&(tx.transfer_type!='local cache activation')]; curve=wide[m]
        summary.append(dict(method=m,final_accuracy=curve.iloc[-1],best_accuracy=curve.max(),average_accuracy=curve.mean(),mean_post_transition_accuracy=s.post_activation_accuracy.mean(),average_transition_accuracy_delta_pp=s.accuracy_delta_pp.mean(),worst_transition_accuracy=s.post_activation_accuracy.min(),accuracy_after_one_round=s.accuracy_after_next_round.mean(),accuracy_after_three_rounds=s.accuracy_after_three_rounds.mean(),cache_hit_rate=s.cache_hit.astype(float).mean() if m in METHODS[2:] else 'N/A',negative_transfer_frequency=(s.accuracy_delta_pp<0).mean(),mean_recovery_rounds=s.recovery_time_rounds.mean(),unrecovered_transitions=s.recovery_time_rounds.isna().sum(),accepted_model_transfers=int(t.accepted.sum()),rejected_model_transfers=int((~t.accepted).sum()),total_transmitted_model_bytes=int(t.loc[t.accepted,'model_size_bytes'].sum()),training_time_seconds=timings[m],max_cache_weight_bytes=args.cache_capacity*model_bytes if m in METHODS[2:] else 0))
    summary=[{k:('N/A' if isinstance(v,float) and math.isnan(v) else v) for k,v in row.items()} for row in summary]
    save_rows('experiment_summary',summary)
    (out/'config/verification.json').write_text(json.dumps(verification,indent=2))
    (out/'config/evaluation.json').write_text(json.dumps(dict(train_counts=list(map(len,train_ids)),validation_counts={c:len(v[1]) for c,v in vals.items()},test_counts={c:len(v[1]) for c,v in tests.items()},model_bytes=model_bytes),indent=2))
    plot(out)
    elapsed=time.time()-started; (out/'logs/timing.json').write_text(json.dumps(dict(total_seconds=elapsed,method_seconds=timings),indent=2)); status('complete',elapsed_seconds=elapsed)
    print(pd.DataFrame(summary).to_string(index=False)); print(f'Total elapsed seconds: {elapsed:.2f}')

def plot(out):
    """All quantitative plots are reconstructed exclusively from saved CSV files."""
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/f'graphs/{name}.png',dpi=300); fig.savefig(out/f'graphs/{name}.pdf'); plt.close(fig)
    df=pd.read_csv(out/'csv/accuracy_by_round.csv'); route=pd.read_csv(out/'csv/vehicle_routes.csv')
    fig,ax=plt.subplots(figsize=(9,5))
    for m,c in zip(METHODS,COLORS):
        v=df[df.method==m].groupby('round').test_accuracy.mean(); ax.plot(v.index,v.values,label=m,color=c)
    for i,r in enumerate(sorted(route[route.route_event=='transition']['round'].unique())): ax.axvline(r,color='gray',linestyle='--',alpha=.5,label='Context transition' if i==0 else None)
    ax.set(xlabel='Epoch / Communication Round',ylabel='Classification accuracy',ylim=(0,1),title='Non-IID MNIST: mean accuracy in current vehicle contexts'); ax.grid(alpha=.25); ax.legend(); save(fig,'non_iid_accuracy_50_epochs')
    diag=pd.read_csv(out/'csv/diagnostic_accuracy_by_round.csv'); fig,axes=plt.subplots(4,1,figsize=(9,11),sharex=True)
    for ax,context in zip(axes,CONTEXTS[:4]):
        for m,c in zip(METHODS,COLORS):
            v=diag[(diag.method==m)&(diag.context==context)].groupby('round').test_accuracy.mean(); ax.plot(v.index,v.values,color=c,label=m)
        ax.set(title=context+' — fixed held-out diagnostic',ylabel='Accuracy',ylim=(0,1)); ax.grid(alpha=.25)
    axes[0].legend(ncol=2); axes[-1].set_xlabel('Communication round'); save(fig,'non_iid_context_comparison')
    dist=pd.read_csv(out/'csv/agent_dataset_distribution.csv'); counts=dist.pivot(index='agent_id',columns='digit',values='sample_count'); pct=dist.pivot(index='agent_id',columns='digit',values='percentage')
    fig,ax=plt.subplots(figsize=(9,5)); counts.plot.bar(stacked=True,ax=ax,colormap='tab10'); ax.set(ylabel='Training samples',xlabel='Vehicle'); ax.legend(title='Digit',ncol=5); save(fig,'agent_dataset_stacked')
    fig,ax=plt.subplots(figsize=(10,4)); im=ax.imshow(pct,cmap='Blues'); ax.set(xticks=range(10),yticks=range(4),yticklabels=counts.index,xlabel='Digit',title='Non-IID training counts (percentage within vehicle)')
    for a in range(4):
        for d in range(10): ax.text(d,a,f'{counts.iloc[a,d]}\n{pct.iloc[a,d]:.1f}%',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='Percentage'); save(fig,'agent_dataset_heatmap')
    fig,ax=plt.subplots(figsize=(10,5))
    for a,c in zip(route.agent_id.unique(),COLORS):
        sub=route[route.agent_id==a]; ax.plot(sub['round'],sub.zone,marker='.',color=c,label=a)
    ax.set(yticks=range(7),yticklabels=[f'{z[0]}: {z[1]}' for z in ZONES],xlabel='Round',title='Seeded graph-valid vehicle routes'); ax.legend(); ax.grid(alpha=.2); save(fig,'vehicle_routes')
    sw=pd.read_csv(out/'csv/context_switch_accuracy.csv'); fig,ax=plt.subplots(figsize=(9,5)); cols=['pre_activation_accuracy','post_activation_accuracy','accuracy_after_next_round','accuracy_after_three_rounds']
    for m,c in zip(METHODS,COLORS): ax.plot(range(4),sw[sw.method==m][cols].mean(),marker='o',color=c,label=m)
    ax.set(xticks=range(4),xticklabels=['Before handoff','After activation','+1 round','+3 rounds'],ylabel='Destination accuracy',title='Measured handoff accuracy (same destination test examples)'); ax.legend(); ax.grid(alpha=.25); save(fig,'handoff_accuracy_comparison')
    log=pd.read_csv(out/'csv/model_selection_log.csv')
    if len(log):
        event=log[log.selected==True].iloc[0] if log.selected.any() else log.iloc[0]
        sub=log[(log['round']==event['round'])&(log.agent_id==event.agent_id)&(log.trigger==event.trigger)].drop_duplicates('candidate_model_id')
        fig,ax=plt.subplots(figsize=(max(8,len(sub)*.7),5)); bottom=np.zeros(len(sub))
        for col,w in [('similarity',.35),('validation_accuracy',.25),('freshness',.2),('destination_relevance',.2)]:
            v=sub[col].to_numpy()*w; ax.bar(range(len(sub)),v,bottom=bottom,label=f'{col} × {w}'); bottom+=v
        ax.set(xticks=range(len(sub)),xticklabels=[f'{x.candidate_model_id}\n{"selected" if x.selected else "rejected"}\nU={x.utility_score:.3f}' for x in sub.itertuples()],ylabel='Utility contribution',title=f'Real selection: {event.agent_id}, round {event["round"]}, {event.observed_context}'); ax.tick_params(axis='x',labelrotation=35); ax.legend(); save(fig,'utility_score_breakdown')
    base=MNIST(str(ROOT/'experiments/mnist_context_50/data'),train=False,download=False); x=base.data[:1].float().unsqueeze(1)/255
    fig,axes=plt.subplots(1,6,figsize=(12,3))
    for ax,c in zip(axes,CONTEXTS): ax.imshow(transform(x,c,42)[0,0],cmap='gray',vmin=0,vmax=1); ax.set_title(c); ax.axis('off')
    fig.suptitle('Same digit; congestion changes sampling frequencies only'); save(fig,'mnist_context_examples')

if __name__=='__main__': main()
