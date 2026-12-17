"""Verify generation records against immutable inputs. No correctness/faithfulness scoring."""
import collections
import csv
import json
import statistics
import re
from datetime import datetime
from .generate import inputs, OUT, key, save, dump, OPTIONS, sha, PROMPT, TOP, hash_text, FORMAT, ASSETS, GGUF


def validate(row,r,meta):
    for field in ("qid","method","size","chunks","prompt_sha256"):
        if row[field]!=r[field]:
            raise ValueError(f"{key(r)} field mismatch: {field}")
    assert row["run_id"]==meta["run_id"]
    assert row["text"].strip() and row["wall_seconds"]>0
    assert row["stop_type"] in {"limit","eos","word"}
    assert row["limit_reached"]==(row["stop_type"]=="limit")
    assert 0<row["output_tokens"]<=128
    assert 0<row["input_tokens"]<=meta["config"]["slot_context"]-128
    assert datetime.fromisoformat(row["started_utc"]).tzinfo is not None
    if "predicted_n" in row["timings"]:
        assert row["timings"]["predicted_n"]==row["output_tokens"]


def check():
    raw=inputs()
    records=OUT/"records"
    meta=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
    conf=meta["config"]
    assert meta["run_id"]==hash_text(dump(conf))[:16]
    assert conf["options"]==OPTIONS and conf["chat_format"]==FORMAT
    assert conf["template_sha256"]==sha(PROMPT) and conf["top5_sha256"]==sha(TOP)
    assert conf["gguf_sha256"]==ASSETS[GGUF.name][1]
    pilot=json.loads((OUT/"pilot.json").read_text(encoding="utf8"))
    assert pilot["run_id"]==meta["run_id"] and len(pilot["checks"])==3
    assert pilot["checks"][-1]["input_tokens"]==meta["max_input"]
    assert set(p.stem for p in records.glob("*.json"))=={key(r) for r in raw}
    all_rows=[]
    groups=collections.defaultdict(list)
    for r in raw:
        row=json.loads((records/(key(r)+".json")).read_text(encoding="utf8"))
        validate(row,r,meta)
        all_rows.append(row)
        groups[(row["size"],row["method"])].append(row)
    assert len(groups)==9 and all(len({r["qid"] for r in entries})==58 for entries in groups.values())
    assert sum(r["input_tokens"] for r in all_rows)==meta["total_input"]
    assert max(r["input_tokens"] for r in all_rows)==meta["max_input"]
    assert min(r["input_tokens"] for r in all_rows)==meta["min_input"]
    return meta,all_rows,groups


def stats(rows):
    return dict(n=len(rows),mean_input=round(statistics.mean(r["input_tokens"] for r in rows),1),
                mean_output=round(statistics.mean(r["output_tokens"] for r in rows),1),
                limit_stops=sum(r["limit_reached"] for r in rows),
                literal_abstentions=sum(r["text"]=="Yeterli kanıt yok." for r in rows),
                with_marker=sum(bool(re.search(r"\[[1-5]\]",r["text"])) for r in rows))


def main():
    meta,rows,groups=check()
    output=OUT/"answers.jsonl"
    output.write_text("".join(dump(r)+"\n" for r in rows),encoding="utf8",newline="\n")
    table=[dict(size=k[0],method=k[1],**stats(group)) for k,group in groups.items()]
    with (OUT/"run_summary.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    summary=dict(run_id=meta["run_id"],**stats(rows),total_input=meta["total_input"],
                 total_output=sum(r["output_tokens"] for r in rows),
                 unique_prompts=len({r["prompt_sha256"] for r in rows}),
                 first_request=min(r["started_utc"] for r in rows),
                 last_request=max(r["started_utc"] for r in rows),sha256=sha(output))
    save(OUT/"checks.json",summary)
    print(summary)
    print(*table,sep="\n")


if __name__=="__main__":
    main()
