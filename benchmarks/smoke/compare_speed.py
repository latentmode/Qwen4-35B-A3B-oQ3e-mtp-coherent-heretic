"""Identical paired code prompts and a cold context retrieval check for oMLX."""
import argparse, hashlib, json, os
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlparse

CODE="Write an async Python in-memory key-value server. Include a TTL clock, pipelining, transactions, a bounded connection pool, and type annotations. Return only complete Python code."
VARIANTS=("Use asyncio streams and RESP2.","Include a periodic expiry sweep.","Include the MULTI and EXEC commands.","Expose server lifecycle methods for tests.","Support pipelined requests on a single connection.")
CORPUS=Path(os.environ.get('OMLX_BENCH_CORPUS', '/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt'))

def main():
 p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('out',type=Path);p.add_argument('--context-only',action='store_true');p.add_argument('--long',action='store_true');a=p.parse_args()
 url=os.environ.get("OMLX_BASE_URL","http://127.0.0.1:8000/v1").rstrip("/")
 if urlparse(url).hostname not in ("127.0.0.1","localhost","::1"): raise ValueError("Expected local oMLX endpoint")
 headers={"Content-Type":"application/json"}
 if key:=os.environ.get("OMLX_API_KEY"): headers["Authorization"]=f"Bearer {key}"
 prompts=[] if a.context_only else [(f'code-{i}',f'{CODE}\n{v}',1024,None) for i,v in enumerate(VARIANTS,1)]
 for target in ([65536] if a.long else [16384]):
  corpus=CORPUS.read_text(); chars=round(target*3.15); filler=(corpus*((chars//len(corpus))+1))[:chars]
  needle='ONYX-'+str(target)+'-LANTERN'; cut=int(len(filler)*.58)
  needle_line=f"\n# RECORD_LABEL = '{needle}'\n"
  user=f'[paired-coherent-context-{target}] Read this excerpt. Begin your answer with the exact value of RECORD_LABEL alone on line one. Then explain the code in about 250 words.\n'+filler[:cut]+needle_line+filler[cut:]+'\nGive the label first, then the explanation.'
  prompts.append((f'ctx-{target}',user,256,needle))
 with a.out.open('x') as out:
  for name,prompt,budget,needle in prompts:
   data={'model':a.model,'messages':[{'role':'user','content':prompt}],'max_tokens':budget,'temperature':0,'chat_template_kwargs':{'enable_thinking':False,'reasoning_effort':'off'}}
   with urlopen(Request(url+'/chat/completions',data=json.dumps(data).encode(),headers=headers),timeout=600) as reply: obj=json.load(reply)
   assert obj['model']==a.model
   ch=obj['choices'][0];ans=ch['message'].get('content') or ''
   record={'name':name,'model':a.model,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'usage':obj['usage'],'finish':ch['finish_reason'],'output_sha256':hashlib.sha256(ans.encode()).hexdigest()}
   if needle: record['first_line']=ans.strip().splitlines()[0] if ans.strip() else '';record['needle_exact']=record['first_line']==needle
   print(json.dumps(record),file=out,flush=True);print(name,record['usage'].get('generation_tokens_per_second'),record.get('needle_exact'),flush=True)
if __name__=='__main__':main()
