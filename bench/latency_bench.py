#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, time, statistics, requests
from bench.common import now_iso, detect_env, detect_engine, write_json

def one(base_url, model, prompt, max_tokens, temperature=0.0):
    url = base_url.rstrip('/') + '/v1/chat/completions'
    payload = {"model": model, "messages":[{"role":"user","content":prompt}], "max_tokens": max_tokens, "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
    t0=time.perf_counter(); ttft=None; usage={}; chunks=0; last=t0
    with requests.post(url, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith('data:'): continue
            data=line[len('data:'):].strip()
            if data=='[DONE]': break
            obj=json.loads(data)
            if obj.get('usage'): usage=obj['usage']
            delta=(obj.get('choices') or [{}])[0].get('delta',{})
            if delta.get('content') is not None:
                now=time.perf_counter(); chunks+=1
                if ttft is None: ttft=now-t0
                last=now
    total=time.perf_counter()-t0
    pt=usage.get('prompt_tokens'); ct=usage.get('completion_tokens')
    return {"ttft_s":ttft,"total_s":total,"prompt_tokens":pt,"completion_tokens":ct,"tokens_per_s": (ct/(total-ttft) if ct and ttft and total>ttft else None),"wall_tokens_per_s": (ct/total if ct and total>0 else None),"chunks":chunks}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    p.add_argument('--model',required=True)
    p.add_argument('--prompt',default='Write a detailed 1200-word essay on machine learning and reinforcement learning, covering supervised learning, unsupervised learning, RL basics, key algorithms, and real-world applications.')
    p.add_argument('--max-tokens',type=int,default=1024)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--label',default='')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--server-cmd',default=None)
    args=p.parse_args()
    env=detect_env(); engine=detect_engine(args.base_url)
    for i in range(args.warmup):
        one(args.base_url,args.model,args.prompt,args.max_tokens)
    rows=[one(args.base_url,args.model,args.prompt,args.max_tokens) for _ in range(args.repeats)]
    def stat(k):
        vals=[r[k] for r in rows if r.get(k) is not None]
        return {"mean":statistics.mean(vals),"p50":statistics.median(vals),"min":min(vals),"max":max(vals),"n":len(vals)} if vals else {}
    out={"experiment":"latency_bench","timestamp_utc":now_iso(),"model":args.model,"label":args.label,"server_cmd":args.server_cmd,"env":env,"engine_info":engine,"prompt_chars":len(args.prompt),"max_tokens":args.max_tokens,"repeats":args.repeats,"warmup":args.warmup,"samples":rows,
         "summary":{"ttft_s":stat('ttft_s'),"total_s":stat('total_s'),"tokens_per_s":stat('tokens_per_s'),"wall_tokens_per_s":stat('wall_tokens_per_s'),"completion_tokens":stat('completion_tokens')}}
    name=f"latency_bench_{args.model.replace('/','_')}_{args.label+'_' if args.label else ''}{now_iso().replace(':','-')}.json"
    write_json(f"{args.output_dir}/{name}",out)
    print(name)
    print(json.dumps(out['summary'], indent=2))
if __name__=='__main__':
    main()
