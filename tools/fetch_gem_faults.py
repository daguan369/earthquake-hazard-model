"""下载 GEM 全球活动断层数据（GAF-DB），并构建 0.5° 断层先验网格。

为什么需要单独跑这一步：
    GEM GAF-DB 采用 CC-BY-SA-4.0，允许再分发但带"相同方式共享"义务，
    与本项目的非商用许可不完全兼容。因此仓库不直接分发该数据及其派生的
    fault_prior_05deg.npz，改由使用者在本机下载、派生，许可义务由使用者承担。

用法：
    python tools/fetch_gem_faults.py            # 下载 + 构建
    python tools/fetch_gem_faults.py --check    # 只检查本地是否就绪

数据来源：https://github.com/GEMScienceTools/gem-global-active-faults
许可：CC-BY-SA-4.0（引用时请署名 GEM Foundation）
"""

import argparse
import json
import os
import sys
import urllib.request

GEOJSON_URL = (
    "https://raw.githubusercontent.com/GEMScienceTools/"
    "gem-global-active-faults/master/geojson/gem_active_faults.geojson"
)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEM_DIR = os.path.join(ROOT, "data", "gem")
GEOJSON_PATH = os.path.join(GEM_DIR, "gem_active_faults.geojson")
NPZ_PATH = os.path.join(GEM_DIR, "fault_prior_05deg.npz")


def download(url=GEOJSON_URL, dest=GEOJSON_PATH, min_bytes=5_000_000):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    print(f"[1/2] 下载 {url}")
    with urllib.request.urlopen(url, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total:
                    pct = got * 100 // total
                    print(f"\r      {got/1e6:6.1f}/{total/1e6:.1f} MB  {pct:3d}%",
                          end="", flush=True)
    print()

    size = os.path.getsize(tmp)
    if size < min_bytes:
        os.remove(tmp)
        raise SystemExit(f"下载不完整（{size} 字节），请检查网络或代理后重试")

    with open(tmp, encoding="utf-8") as f:
        obj = json.load(f)
    n = len(obj.get("features", []))
    if n < 1000:
        os.remove(tmp)
        raise SystemExit(f"要素数异常（{n}），文件可能不可用")

    os.replace(tmp, dest)
    print(f"      完成：{size/1e6:.1f} MB，{n} 条断层")
    return n


def build():
    sys.path.insert(0, ROOT)
    from backend.core.fault_prior import get_fault_grid

    print("[2/2] 构建 0.5° 断层先验")
    grid = get_fault_grid(ROOT)
    if grid is None:
        raise SystemExit("先验构建失败，见上方日志")

    for name, data in grid["variants"].items():
        print(f"      {name:<6}: {grid['counts'][name]:>6} 条  "
              f"非零格={int((data > 0).sum())}")
    print(f"      地表覆盖率：{grid['coverage'].mean() * 100:.1f}%")
    print(f"      输出：{NPZ_PATH}")
    print("\n注意：该文件派生自 GEM GAF-DB（CC-BY-SA-4.0），"
          "再分发需遵循相同方式共享条款。")


def check():
    gj = os.path.exists(GEOJSON_PATH)
    npz = os.path.exists(NPZ_PATH)
    print(f"geojson: {'OK' if gj else 'MISSING'}  {GEOJSON_PATH}")
    print(f"npz    : {'OK' if npz else 'MISSING'}  {NPZ_PATH}")
    if gj:
        print(f"          {os.path.getsize(GEOJSON_PATH)/1e6:.1f} MB")
    return gj and npz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查本地是否就绪")
    ap.add_argument("--url", default=GEOJSON_URL)
    args = ap.parse_args()

    if args.check:
        raise SystemExit(0 if check() else 1)
    if not os.path.exists(GEOJSON_PATH):
        download(args.url)
    else:
        print(f"[1/2] 已存在，跳过下载：{GEOJSON_PATH}")
    build()


if __name__ == "__main__":
    main()
