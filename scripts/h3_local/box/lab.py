"""The box side of scripts/h3_local/h3.py: runs QUEUE.jsonl against ComfyUI, one job at a time, re-reading the file after
each job. Results go to results.jsonl; an id found there never runs again. Restarts ComfyUI if it died."""
import fcntl,json,os,sys,time,subprocess,urllib.request,urllib.error
L=os.path.dirname(os.path.abspath(__file__));B='http://127.0.0.1:8188';RES=L+'/results.jsonl'
def http(p,d=None,t=30):
    r=urllib.request.Request(B+p,json.dumps(d).encode() if d is not None else None,{'Content-Type':'application/json'})
    b=urllib.request.urlopen(r,timeout=t).read();return json.loads(b) if b else None
def up():
    try: http('/system_stats',t=10);return True
    except Exception: return False
def ensure():
    for a in range(3):
        for _ in range(6):
            if up(): return True
            time.sleep(5)
        print('ComfyUI down, restarting in tmux comfy',flush=True)
        subprocess.run(['tmux','kill-session','-t','comfy'],stderr=subprocess.DEVNULL);time.sleep(5)
        subprocess.run(['tmux','new-session','-d','-s','comfy','bash -ic comfy; exec bash'])
        for _ in range(40):
            time.sleep(5)
            if up(): return True
    return False
def mem():
    g=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).split()[0])
    m={l.split(':')[0]:int(l.split()[1])//1024 for l in open('/proc/meminfo')}
    return g,m['MemTotal']-m['MemAvailable'],m['SwapTotal']-m['SwapFree']
def run(j):
    p=json.load(open(f"{L}/base/{j['base']}.json"))
    for n in j.get('drop',[]): p.pop(n,None)
    p.update(j.get('add',{}))
    for k in j.get('dropin',[]): n,i=k.split('.',1);p[n]['inputs'].pop(i,None)
    for k,v in j.get('set',{}).items():
        n,i=k.split('.',1);p[n]['inputs'][i]=v
    for n in p.values():
        if n['class_type'] in('SaveVideo','SaveImage') : n['inputs']['filename_prefix']='h3_lab/'+(j['folder']+'/' if j.get('folder') else '')+j['id']
    r=dict(id=j['id'],status='?',meta=j.get('meta'))
    try: pid=http('/prompt',{'prompt':p,'client_id':'h3lab'})['prompt_id']
    except urllib.error.HTTPError as e: r.update(status='rejected',error=e.read().decode()[:1500]);return r
    t0=time.time();pk=[0,0,0];dead=0
    while True:
        time.sleep(2);pk=[max(a,b) for a,b in zip(pk,mem())]
        el=time.time()-t0
        if el>j.get('timeout',5400): http('/interrupt',{});r.update(status='timeout');time.sleep(20);break
        try: h=http('/history/'+pid).get(pid);dead=0
        except Exception:
            dead+=1
            if dead>20: r.update(status='crashed');break
            continue
        if h and h['status'].get('status_str') in('success','error'):
            r['status']=h['status']['status_str'];m=h['status']['messages']
            r['error']=next((f"{v.get('node_type')}: {v.get('exception_message','')}"[:600] for k,v in m if k=='execution_error'),None)
            r['files']=[os.path.relpath(os.path.join(x.get('subfolder',''),x['filename']),'h3_lab') for o in h['outputs'].values() for v in o.values() if isinstance(v,list) for x in v if isinstance(x,dict) and x.get('type')=='output']
            break
    r.update(sec=round(time.time()-t0),vram=pk[0],ram=pk[1],swap=pk[2]);return r
def main(q,until=None):
    lock=open(L+'/lab.lock','w');fcntl.flock(lock,fcntl.LOCK_EX)   # a second runner waits here
    bad=set()
    while True:
        done={}
        if os.path.exists(RES): done={(d:=json.loads(l))['id']:d for l in open(RES)}
        jobs=[json.loads(l) for l in open(q) if l.strip()]
        for j in jobs:
            if j.get('group') and done.get(j['id'],{}).get('status','success')!='success': bad.add(j['group'])
        j=next((j for j in jobs if j['id'] not in done and j.get('group') not in bad),None)
        if not j: break
        if until and time.time()>until: print('stop time reached, jobs left in the queue');return
        if not ensure(): print('ComfyUI will not start; stopping');return
        print(time.strftime('%F %T'),'start',j['id'],flush=True)
        try: r=run(j)
        except Exception as e: r=dict(id=j['id'],status='rejected',error=f'{type(e).__name__}: {e}'[:600],meta=j.get('meta'))   # a bad job must not stop the queue
        r['at']=time.strftime('%F %T')
        open(RES,'a').write(json.dumps(r)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='meta'}),flush=True)
    print('ALL-DONE')
main(sys.argv[1],time.mktime(time.strptime(sys.argv[2],'%Y-%m-%dT%H:%M')) if len(sys.argv)>2 else None)
