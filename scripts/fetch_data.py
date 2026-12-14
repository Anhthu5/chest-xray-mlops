import hashlib
import json
import shutil
import urllib.request
from pathlib import Path


def md5(path: Path) -> str:
    checksum = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    metadata = json.loads(Path("configs/dataset.json").read_text(encoding="utf-8"))
    destination = Path(metadata["path"])
    if destination.is_file() and md5(destination) == metadata["md5"]:
        print(f"Verified {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial")
    try:
        with urllib.request.urlopen(metadata["url"], timeout=90) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        if md5(temporary) != metadata["md5"]:
            raise ValueError("Download did not match the upstream dataset checksum.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded and verified {destination}")


if __name__ == "__main__":
    main()
