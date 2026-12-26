#!/usr/bin/env python3
"""核对 ModelScope 下载文件的尺寸、SHA256、分片索引与 safetensors 数据范围。

不加载模型、不导入 PyTorch，也不占用 GPU。
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--remote-files", required=True, help="魔搭 repo/files API 原始 JSON")
    args = parser.parse_args()
    root = Path(args.model_dir).resolve()
    remote = json.loads(Path(args.remote_files).read_text())["Data"]["Files"]
    entries = []
    for info in remote:
        name = info.get("Path") or info["Name"]
        path = root / name
        assert path.is_file(), f"缺失文件: {name}"
        size = path.stat().st_size
        assert size == info["Size"], f"尺寸不匹配: {name}"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        assert actual == info["Sha256"], f"SHA256 不匹配: {name}"
        entries.append({"path": name, "bytes": size, "sha256": actual,
                        "source_file_revision": info.get("Revision")})
        print(f"SHA256 OK {name} ({size} bytes)", flush=True)

    index = json.loads((root / "model.safetensors.index.json").read_text())
    dtypes = Counter()
    tensors = {}
    total_bytes = 0
    for shard in sorted(set(index["weight_map"].values())):
        with (root / shard).open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            assert 0 < header_size < 32 * 1024 * 1024
            header = json.loads(stream.read(header_size))
        payload_size = (root / shard).stat().st_size - 8 - header_size
        offsets = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            assert name not in tensors and index["weight_map"][name] == shard
            start, end = tensor["data_offsets"]
            assert 0 <= start <= end <= payload_size
            offsets.append((start, end))
            total_bytes += end - start
            tensors[name] = shard
            dtypes[tensor["dtype"]] += 1
        offsets.sort()
        assert offsets[0][0] == 0 and offsets[-1][1] == payload_size
        assert all(a[1] == b[0] for a, b in zip(offsets, offsets[1:]))
    assert set(tensors) == set(index["weight_map"])
    assert total_bytes == index["metadata"]["total_size"]
    assert set(dtypes) == {"BF16"}, f"不是预期 BF16 权重: {dtypes}"
    config = json.loads((root / "config.json").read_text())
    assert config["model_type"] == "qwen3_vl"
    assert any("visual" in name for name in tensors)
    assert any("language_model" in name for name in tensors)
    manifest = {"model_id": "Qwen/Qwen3-VL-4B-Instruct", "source": "ModelScope",
                "source_url": "https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct",
                "local_path": str(root), "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                "verification": "all_remote_sizes_and_sha256_and_safetensors_index_passed",
                "weight_dtype": dict(dtypes), "tensor_count": len(tensors),
                "tensor_data_bytes": total_bytes, "files": entries,
                "inference_tested": False}
    (root / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
