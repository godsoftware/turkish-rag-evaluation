"""Fetch the pinned Windows x64 CUDA runtime and GGUF, verifying SHA-256 before use."""
from pathlib import Path
import hashlib
import subprocess
import zipfile
import shutil
import json

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "runtime"
BIN = BASE / "bin"
SERVER = BIN / "llama-server.exe"
GGUF = BASE / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
REV = "a06e946bb6b655725eafa393f4a9745d460374c9"
BUILD = "b13413"
HF = "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/" + REV
GH = "https://github.com/ggml-org/llama.cpp/releases/download/" + BUILD
ASSETS = {
    GGUF.name: (HF,"3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    "llama-b13413-bin-win-cuda-13.5-x64.zip": (GH,"f8575aae69aa203b07ffce893c400ead52d39f6fafbad8aa412572b49fc63efa"),
    "cudart-llama-bin-win-cuda-13.5-x64.zip": (GH,"c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba")
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup():
    BASE.mkdir(exist_ok=True)
    BIN.mkdir(exist_ok=True)
    for name,(origin,expected) in ASSETS.items():
        path=BASE/name
        if not path.exists():
            partial=path.with_suffix(".part")
            subprocess.run(["curl.exe","-fSL","-C","-","--retry","4","-o",str(partial),origin+"/"+name],check=True)
            if sha(partial)!=expected:
                raise RuntimeError("Failed integrity check for "+name)
            partial.replace(path)
        if sha(path)!=expected:
            raise RuntimeError("Invalid SHA-256 for "+name)
        print("Verified",name,flush=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                for item in archive.infolist():
                    file=Path(item.filename).name
                    if file.endswith(".dll") or file=="llama-server.exe":
                        with archive.open(item) as source, (BIN/file).open("wb") as target:
                            shutil.copyfileobj(source,target)
    assert SERVER.exists()
    subprocess.run([str(SERVER),"--version"],check=True)
    files={f.name:sha(f) for f in sorted(BIN.iterdir()) if f.suffix==".dll" or f==SERVER}
    (BASE/"binaries.json").write_text(json.dumps(files,indent=2))


if __name__=="__main__":
    setup()
