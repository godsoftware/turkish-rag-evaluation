"""Download immutable input files from Hugging Face. Only safe model weights are used."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = "d166363bd8d906154b56fbb7009787f2a8591fbe"
MODEL = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = {
    "data": ("datasets/RizgarOzan/turkish-rag-eval", DATA,
             ["README.md", "queries.jsonl", "qrels/test.jsonl", "corpus.jsonl"]),
    "model": ("intfloat/multilingual-e5-small", MODEL,
              ["config.json", "modules.json", "1_Pooling/config.json", "sentence_bert_config.json",
               "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json",
               "sentencepiece.bpe.model", "model.safetensors"])
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch():
    lock = ROOT / "inputs.sha256.json"
    expected = json.loads(lock.read_text()) if lock.exists() else {}
    hashes = {}
    for folder, (repo, rev, names) in FILES.items():
        for name in names:
            key = f"{folder}/{name}"
            path = ROOT / key
            if not path.is_file():
                print("Downloading", key, flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
                subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30",
                                "-o", str(tmp), url], check=True)
                if key in expected and digest(tmp) != expected[key]:
                    raise ValueError(f"Unexpected SHA-256 for {key}")
                tmp.replace(path)
            hashes[key] = digest(path)
    if lock.exists() and hashes != expected:
        raise ValueError("Input checksum mismatch. Inspect local files before rerunning.")
    if not lock.exists():
        lock.write_text(json.dumps(hashes, indent=2) + "\n")
    print("Verified", len(hashes), "files.")


if __name__ == "__main__":
    fetch()
