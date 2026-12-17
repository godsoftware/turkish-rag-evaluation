"""Offline, opt-in view of the answer alongside its five ranked passages."""
from .generate import ROOT,OUT,RESULTS,key,load_lines,sha
import json


def build():
    source=(RESULTS/"incele.html").read_text(encoding="utf8")
    audit=json.loads((OUT/"checks.json").read_text())
    assert sha(OUT/"answers.jsonl")==audit["sha256"]
    records=load_lines(OUT/"answers.jsonl")
    answers={key(r):{k:r[k] for k in ("text","input_tokens","output_tokens","limit_reached","chunks")} for r in records}
    runs=load_lines(RESULTS/"top5.jsonl")
    assert len(answers)==len(runs)==522 and all(answers[key(r)]["chunks"]==r["chunks"] for r in runs)
    payload=json.dumps(answers,ensure_ascii=False).replace("<",r"\u003c")
    assert source.count("const data=")==1
    source=source.replace("const data=","const outputs="+payload+";\nconst data=",1)
    source=source.replace("Türkçe RAG deneylerinde kanıt arama","Türkçe RAG deneylerinde model yanıtları")
    source=source.replace("Bu ekran yalnızca erişim sonuçlarını gösterir. Üretilmiş yanıt veya tıbbi öneri içermez.",
                          "Yanıtlar deney amaçlıdır. Tıbbi tavsiye değildir. Atıfların doğruluğu henüz incelenmedi.")
    source=source.replace('<div id="passages">','''<details id="response">
<summary>Model yanıtını göster</summary>
<small>İnsan değerlendirmesi bekleniyor. Kısa referansları hazırlıyorsanız bu bölümü kapalı tutun.</small>
<p id="answer" style="white-space:pre-wrap"></p><small id="usage"></small>
</details><div id="passages">''')
    source=source.replace(' el("passages").replaceChildren', ''' const record=outputs[[run.qid,run.size,run.method].join("_")];
 el("response").open=false;
 el("answer").textContent=record.text;
 el("usage").textContent="Qwen3-4B-Instruct-2507 · "+record.input_tokens+" giriş tokenı · "+record.output_tokens+" çıkış tokenı"+(record.limit_reached?" · Üretim sınırına ulaşıldı":"");
 el("passages").replaceChildren''')
    target=OUT/"yanitlar.html"
    target.write_text(source,encoding="utf8")
    print("Saved",target)


if __name__=="__main__":
    build()
