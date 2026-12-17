"""Stage 06/07. Local GPU only. Preserve the five retrieval results in order."""
import argparse
import concurrent.futures as futures
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time
import urllib.request
from generator_setup import BASE, BIN, BUILD, GGUF, REV, ROOT, SERVER, ASSETS, sha

RESULTS = ROOT / "results"
OUT = RESULTS / "generation"
PROMPT = ROOT / "protocol/prompt.txt"
TOP = RESULTS / "top5.jsonl"
CONTEXT = 6144
SLOTS = 3
SEED = 20261217
OPTIONS = dict(n_predict=128, temperature=0.0, top_k=1, seed=SEED, stream=False,
               cache_prompt=True, return_tokens=True)
FORMAT = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
ARGS = ["-ngl","all","-fa","on","-np",str(SLOTS),"-c",str(SLOTS*CONTEXT),
        "-b","2048","-ub","512","--no-context-shift","--no-webui","--cors-origins","localhost"]
ORDER = ("BM25","E5","RRF")
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def hash_text(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def dump(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True)


def save(path,obj):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")
    tmp.replace(path)


def load_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def key(r):
    return f'{r["qid"]}_{r["size"]}_{r["method"]}'


def attach(template,question,passages):
    if len(passages)!=5 or not all(p.strip() for p in passages):
        raise ValueError("Each prompt requires five complete passages")
    text=template.format(question=question,**{f"passage_{i}":p for i,p in enumerate(passages,1)})
    if "<|" in text:
        raise ValueError("Unexpected chat marker in source text")
    return FORMAT.format(user=text)


def inputs():
    if sha(TOP)!="d1c9df74860d2215e3f2c014b8d56ad54c1de452282274ef1181d96b525471c7":
        raise ValueError("The original top five lists changed")
    template=PROMPT.read_text(encoding="utf8").strip()
    meta=json.loads((RESULTS/"audit.json").read_text())
    chunks={}
    for size in (128,256,512):
        path=RESULTS/f"chunks_{size}.jsonl"
        if sha(path)!=meta["sizes"][str(size)]["sha256"]:
            raise ValueError("Chunk digest mismatch")
        chunks.update({c["id"]:c["text"] for c in load_lines(path)})
    rows=load_lines(TOP)
    assert len(rows)==len(set(map(key,rows)))==522
    for r in rows:
        assert set(r)=={"qid","size","method","question","chunks"}
        assert len(set(r["chunks"]))==5
        r["prompt"]=attach(template,r["question"],[chunks[i] for i in r["chunks"]])
        r["prompt_sha256"]=hash_text(r["prompt"])
    return rows


def request(url,endpoint,data=None,timeout=360):
    body=None if data is None else dump(data).encode("utf8")
    req=urllib.request.Request(url+endpoint,data=body,headers={"Content-Type":"application/json"})
    with LOCAL.open(req,timeout=timeout) as resp:
        return json.load(resp)


def gpu():
    return subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,utilization.gpu",
                                   "--format=csv,noheader,nounits"],text=True).strip()


def power_guard():
    if os.name != "nt":
        return
    import ctypes
    buf=(ctypes.c_ubyte*12)()
    warned=False
    while ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(buf)) and buf[0]==0 and buf[2]<=15:
        if not warned:
            print("Battery at or below 15%. Waiting for AC power.",flush=True)
            warned=True
        time.sleep(15)


@contextmanager
def serve():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    log=BASE/"server.log"
    with log.open("ab") as f:
        proc=subprocess.Popen([str(SERVER),"-m",str(GGUF),"--host","127.0.0.1","--port",str(port),*ARGS],
                              cwd=BIN,stdout=f,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("Server failed. Inspect runtime/server.log")
                try:
                    if request(url,"/health",timeout=3).get("status")=="ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Server did not become ready")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def tokens(url,text):
    return request(url,"/tokenize",dict(content=text,parse_special=True,add_special=False))["tokens"]


def infer(url,ids):
    if not ids or len(ids)+OPTIONS["n_predict"]>CONTEXT:
        raise ValueError("Prompt exceeds token budget")
    start=stamp()
    t=time.monotonic()
    result=request(url,"/completion",dict(prompt=ids,**OPTIONS))
    elapsed=round(time.monotonic()-t,3)
    if result.get("truncated") or result["tokens_evaluated"]!=len(ids):
        raise ValueError(f'Unexpected prompt consumption {result["tokens_evaluated"]} vs {len(ids)}')
    if result["stop_type"] not in ("limit","eos","word") or not result["content"].strip():
        raise ValueError("Empty output or invalid termination")
    return dict(text=result["content"].strip(),input_tokens=len(ids),output_tokens=result["tokens_predicted"],
                stop_type=result["stop_type"],limit_reached=result["stop_type"]=="limit",started_utc=start,
                wall_seconds=elapsed,token_ids=result.get("tokens",[]),timings=result["timings"])


def pilots(url,longest):
    template=PROMPT.read_text(encoding="utf8").strip()
    context=["Fuarın adı Kitap Günleri.","Fuar 12 Nisan tarihinde açılacak.","Salon numarası 7.",
             "Ana giriş kuzey kapısındadır.","Kapanış töreni pazartesi yapılacak."]
    checks=[]
    for question in ("Fuar ne zaman açılacak?","Fuarın bilet ücreti kaç liradır?"):
        text=attach(template,question,context)
        checks.append(dict(question=question,**infer(url,tokens(url,text))))
    # Synthetic context with the same token count as the longest real prompt.
    probe=attach(template,"Fuar ne zaman açılacak?",context)
    base=tokens(url,probe)
    fill=tokens(url," bilgi")
    pos=base.index(151645)
    probe_ids=base[:pos]+(fill*(longest-len(base)))[:longest-len(base)]+base[pos:]
    assert len(probe_ids)==longest
    checks.append(dict(question="synthetic length check",**infer(url,probe_ids)))
    return checks


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot-only",action="store_true")
    args=parser.parse_args()
    rows=inputs()
    OUT.mkdir(exist_ok=True)
    records=OUT/"records"
    records.mkdir(exist_ok=True)
    if sha(GGUF)!=ASSETS[GGUF.name][1]:
        raise RuntimeError("Model checksum mismatch")
    binaries=json.loads((BASE/"binaries.json").read_text())
    assert all(sha(BIN/n)==h for n,h in binaries.items())
    config=dict(model=GGUF.name,revision=REV,gguf_sha256=ASSETS[GGUF.name][1],build=BUILD,
                runtime_hashes=binaries,chat_format=FORMAT,server_args=ARGS,options=OPTIONS,
                top5_sha256=sha(TOP),template_sha256=sha(PROMPT),slot_context=CONTEXT,slots=SLOTS)
    run_id=hash_text(dump(config))[:16]
    manifest=OUT/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["run_id"]!=run_id:
        raise ValueError("Different experiment. Archive the previous output folder first.")
    print("Launching",run_id,gpu(),flush=True)
    with serve() as url:
        with futures.ThreadPoolExecutor(max_workers=4) as workers:
            ids=list(workers.map(lambda r:tokens(url,r["prompt"]),rows))
        by_key={key(r):z for r,z in zip(rows,ids,strict=True)}
        longest=max(map(len,ids))
        assert longest+128<=CONTEXT
        print("Prompt length range",min(map(len,ids)),longest,flush=True)
        meta=dict(run_id=run_id,config=config,device=gpu(),utc=stamp(),max_input=longest,
                  min_input=min(map(len,ids)),total_input=sum(map(len,ids)))
        if not manifest.exists():
            save(manifest,meta)
        if not (OUT/"pilot.json").exists():
            pilot=pilots(url,longest)
            save(OUT/"pilot.json",dict(run_id=run_id,checks=pilot))
            print("Pilot",[(r["text"],r["stop_type"]) for r in pilot],flush=True)
        if args.pilot_only:
            return
        queue=[]
        for r in rows:
            target=records/(key(r)+".json")
            if target.exists():
                saved=json.loads(target.read_text(encoding="utf8"))
                assert saved["run_id"]==run_id and saved["prompt_sha256"]==r["prompt_sha256"]
            else:
                queue.append(r)
        # Group identical query and chunk cap to benefit from shared prompt prefixes.
        groups=sorted({(r["size"],r["qid"]) for r in queue})
        random.Random(SEED).shuffle(groups)
        group_order={g:i for i,g in enumerate(groups)}
        queue.sort(key=lambda r:(group_order[(r["size"],r["qid"])],ORDER.index(r["method"])))
        def task(r):
            power_guard()
            for attempt in range(3):
                try:
                    result=infer(url,by_key[key(r)])
                    break
                except (OSError,ValueError) as exc:
                    if attempt==2:raise
                    print("Retry",key(r),str(exc),flush=True)
                    time.sleep(2)
            row={k:r[k] for k in ("qid","method","size","chunks","prompt_sha256")}
            save(records/(key(r)+".json"),dict(**row,**result,run_id=run_id))
            return key(r)
        start=time.monotonic()
        count=len(rows)-len(queue)
        with futures.ThreadPoolExecutor(max_workers=SLOTS) as workers:
            jobs=[workers.submit(task,r) for r in queue]
            try:
                for f in futures.as_completed(jobs):
                    f.result()
                    count+=1
                    if count%20==0 or count==len(rows):
                        print(count,"of 522",round(time.monotonic()-start,1),"s",gpu(),flush=True)
            except BaseException:
                for f in jobs:f.cancel()
                raise
    print("Generation complete",stamp(),flush=True)


if __name__=="__main__":
    main()
