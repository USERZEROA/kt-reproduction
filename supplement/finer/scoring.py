"""Compare the native test loop with the study's all-row prediction path.

Only the first route supplies main scores. The other route supplies all and
later. A disagreement remains a failed cross-route check.
"""
from pathlib import Path
import json
import numpy as np
import torch
from engine import weights

def validate(m, trace, private, fit):
    record = trace[fit]
    epochs = record['epochs']
    assert [e['epoch'] for e in epochs] == list(range(1,26))
    assert all(np.isfinite([x['train_loss'], x['valid']]).all() for x in epochs)
    best = max(epochs, key=lambda e:e['valid'])
    assert (record['best_epoch'], record['valid']) == (best['epoch'], best['valid'])
    assert record['init'] == trace['reuse']['init']
    assert [e['order'] for e in epochs] == [e['order'] for e in trace['reuse']['epochs']]
    for tag, field in [('_init','init'), ('','selected')]:
        path = private / (fit+tag+'.pt')
        assert path.resolve() == path.absolute() and path.is_file()
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert all(torch.isfinite(x).all() for x in state.values())
        m.load_state_dict(state, strict=True)
        assert weights(m) == record[field]

def compare_routes(native, all_rows, main, values, full, original):
    x = native[main].astype(float)
    y = all_rows[main].astype(float)
    d = np.abs(x-y)
    return dict(positions=len(d), unequal=int((d!=0).sum()),
                moved=int((d>1e-6).sum()), mae=float(d.mean()), maximum=float(d.max()),
                flip=int(((x>=.5)!=(y>=.5)).sum()), prefix_auc=full['auc'],
                prefix_correct=full['correct'], native_correct=values['correct'],
                prefix_accuracy=full['correct']/full['n'],
                auc_error=float(full['auc']-original[0]),
                accuracy_error=float(full['correct']/full['n']-original[1]),
                native_auc_error=float(values['auc']-original[0]),
                native_accuracy_error=float(values['correct']/values['n']-original[1]))

def delta(left,right,main):
    x=left[main].astype(float)
    y=right[main].astype(float)
    d=np.abs(x-y)
    return dict(unequal=int((d!=0).sum()),moved=int((d>1e-6).sum()),
                mae=float(d.mean()),maximum=float(d.max()),
                flip=int(((x>=.5)!=(y>=.5)).sum()))

def measure(a, private, out):
    from holder import emit, subsets, scores, FITS, ARMS
    trace = json.loads((out/'training.json').read_text())
    assert set(trace)==set(FITS) and a.params.batch_size==32
    with np.load(private/'test.npz',allow_pickle=False) as test:
        q,qa=test['q'],test['qa']
    mask=subsets(qa)
    nmain=len(q)//32*32
    assert q.shape==qa.shape and q.shape[1]==200 and nmain>0
    seen={}
    for arm in FITS:
        m,_=a.model()
        validate(m,trace,private,arm)
        for name in ARMS:
            key=arm+'_'+name
            print('CHECK begin',key,flush=True)
            with np.load(private/('test_'+name+'.npz'),allow_pickle=False) as z:
                f=[z['arr_'+str(i)] for i in range(4)]
            fn=m.forward
            captured=[]
            metric_inputs=[]
            same_batch=[]
            logits=[]
            def capture(module,args,output):
                logits.append(output.detach().clone())
            hook=m.predict_linear.register_forward_hook(capture)
            routes=[]
            # The native loop sends the filtered output pair to its metrics.
            # Check both values and order against the full output and labels.
            native_call=True
            def observe(*args,**kw):
                start=len(captured)*32
                ix=np.arange(start,start+32)
                ix[ix>=len(q)]-=len(q)
                ts=[args[0],args[1],*args[2]]
                assert len(ts)==6
                for src,t in zip([q,qa,*f],ts,strict=True):
                    x=t.detach().cpu().numpy()
                    assert np.array_equal(x,src[ix].astype(x.dtype))
                assert not m.training
                modes.add(bool(torch.is_grad_enabled()))
                assert not logits
                res=fn(*args,**kw)
                assert len(logits)==1
                z=logits.pop()
                full=torch.sigmoid(z).reshape(32,200)
                assert torch.equal(full,res[3][1])
                if native_call:
                    label=a.s['label'](qa[ix])
                    use=label>=0
                    vals=[t.detach().cpu().numpy() for t in (args[3],res[1],res[2],res[3][1])]
                    assert np.array_equal(vals[0].reshape(-1),label.reshape(-1))
                    assert np.array_equal(vals[2].reshape(-1),label[use])
                    index=torch.as_tensor(use.reshape(-1),dtype=torch.bool)
                    z_selected=torch.masked_select(z.reshape(-1),index)
                    assert torch.equal(torch.sigmoid(z_selected),res[1].reshape(-1))
                    metric_inputs.append(vals[1].reshape(-1).copy())
                    try:
                        assert np.array_equal(vals[1].reshape(-1),vals[3][use])
                    except AssertionError:
                        same_batch.append(False)
                    else:
                        same_batch.append(True)
                captured.append([t.detach().cpu().numpy().copy() for t in [args[0],args[1],res[3][1]]])
                return res
            modes=set()
            m.forward=observe
            try:
                _,acc,auc,_=a.rr.run_one_epoch('test',m,a.params,[q,qa],f)
                assert len(captured)==nmain//32 and len(modes)==1
                routes.append(modes.pop())
                qp,qap,pp=[np.concatenate([v[j] for v in captured]) for j in range(3)]
                captured.clear()
                native_call=False
                p=a.predict(m,q,qa,f)
                assert len(captured)==(len(q)+31)//32 and len(modes)==1
                routes.append(modes.pop())
                assert np.array_equal(np.concatenate([v[2] for v in captured])[:len(q)],p)
            finally:
                hook.remove()
                m.forward=fn
            assert weights(m)==trace[arm]['selected']
            for x,shape in [(p,q.shape),(pp,q[:nmain].shape)]:
                assert x.shape==shape and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
            native=np.full(q.shape,np.nan,dtype=pp.dtype)
            # Restore only the actual filtered inputs to the native metrics.
            native[mask['main']]=np.concatenate(metric_inputs)
            assert np.array_equal(native[mask['main']],np.concatenate(metric_inputs))
            aux=np.full(q.shape,np.nan,dtype=pp.dtype)
            aux[:nmain]=pp
            assert np.isfinite(native[mask['main']]).all()
            assert np.isnan(native[~mask['main']]).all()
            assert len(same_batch)==nmain//32
            assert all(same_batch)==np.array_equal(native[mask['main']],aux[mask['main']])
            assert np.array_equal(qp,q[:nmain]) and np.array_equal(qap,qa[:nmain])
            assert np.array_equal(a.s['label'](qap), np.where(qap>0,(qa[:nmain]>110).astype(int),-1))
            views={k:scores(q,qa,native if k=='main' else p,v) for k,v in mask.items()}
            full=scores(q,qa,p,mask['main'])
            c=dict(batches=nmain//32,q=np.array_equal(qp,q[:nmain]),
                   qa=np.array_equal(qap,qa[:nmain]),prob=np.array_equal(pp,p[:nmain]),
                   native=float(auc),native_acc=float(acc),native_grad=routes[0],
                   predict_grad=routes[1],features=True,filtered=True,
                   **compare_routes(native,p,mask['main'],views['main'],full,(auc,acc)))
            c.update(auxiliary_auc=scores(q,qa,aux,mask['main'])['auc'],
                     filtered_auxiliary_assertion='PASS' if all(same_batch) else 'FAIL',
                     failed_batches=same_batch.count(False),logit_check=True)
            for tag,left,right in [('aux_native',aux,native),('aux_prefix',aux,p)]:
                c.update({tag+'_'+k:v for k,v in delta(left,right,mask['main']).items()})
            assert c['q'] and c['qa'] and abs(c['native_auc_error'])<1e-10
            assert abs(c['native_accuracy_error'])<1e-10
            # Exact probability identity and the original AUC criterion are
            # reported for every pair, including failures. No larger tolerance.
            try:
                assert c['q'] and c['qa'] and c['prob'] and abs(c['auc_error'])<1e-10
            except AssertionError:
                c['original_assertion']='FAIL'
            else:
                c['original_assertion']='PASS'
            seen[key]=dict(views=views,check=c)
            for suffix,x in [('',p),('_main',native),('_aux',aux)]:
                with (private/(key+suffix+'.npy')).open('xb') as w:np.save(w,x,allow_pickle=False)
            emit(out/'scores.json',seen)
            print('CHECK complete',key,flush=True)
    assert len(seen)==6
    return seen
