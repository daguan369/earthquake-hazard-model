#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
前兆场历史快照存档（数据工程基础）
====================================
背景：审计发现 geomagnetic/tec/gps_strain 等前兆场都是**静态快照**（单一时点），
没有历史序列，因此无法做"震前场异常 → 后续地震"的时序盲测。

本脚本每日把当前各场 + 精确时间戳存入带日期的存档目录，日积月累后即可：
  1. 对每个场重建历史时序；
  2. 用与 stress 盲测相同的预注册协议，检验电磁/热红外/TEC 是否真有短临信号。

用法：
  python archive_field_snapshots.py            # 存今天的快照
  python archive_field_snapshots.py --status   # 查看已存档覆盖情况
  python archive_field_snapshots.py --verify   # 校验存档完整性

注意：这是**数据积累**，本身不产生任何预测能力；它的价值在于让未来的检验成为可能。
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROJECT = Path(__file__).resolve().parent
CACHE = PROJECT / 'data' / 'cache'
ARCHIVE = PROJECT / 'data' / 'field_archive'
CST = timezone(timedelta(hours=8))

# 要存档的场（含来源文件）
FIELDS = {
    'geomagnetic': 'geomagnetic.npy',
    'ionospheric_tec': 'ionospheric_tec.npy',
    'gps_strain': 'gps_strain.npy',
    'stress_1day': 'stress_1day.npy',
    'stress_3day': 'stress_3day.npy',
    'stress_7day': 'stress_7day.npy',
    'seismicity_prior': 'seismicity_prior.npy',
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def archive_today() -> Path:
    now_cst = datetime.now(CST)
    day_dir = ARCHIVE / now_cst.strftime('%Y-%m-%d')
    day_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        'archived_at_cst': now_cst.isoformat(timespec='seconds'),
        'archived_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'fields': {},
        'purpose': '前兆场历史时序积累，供预注册盲测；本身不含预测能力',
    }

    for name, fname in FIELDS.items():
        src = CACHE / fname
        if not src.exists():
            manifest['fields'][name] = {'status': 'missing'}
            continue
        a = np.load(src)
        dst = day_dir / fname
        shutil.copy2(src, dst)
        manifest['fields'][name] = {
            'status': 'ok',
            'shape': list(a.shape),
            'dtype': str(a.dtype),
            'min': float(a.min()),
            'max': float(a.max()),
            'nonzero': int(np.count_nonzero(a)),
            'source_mtime_cst': datetime.fromtimestamp(
                src.stat().st_mtime, CST).isoformat(timespec='seconds'),
            'sha256': sha256_file(src),
        }

    (day_dir / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[存档] {day_dir.name}: {sum(1 for v in manifest["fields"].values() if v["status"]=="ok")}'
          f'/{len(FIELDS)} 场已存档')
    return day_dir


def show_status():
    if not ARCHIVE.exists():
        print('尚无存档。')
        return
    days = sorted(p for p in ARCHIVE.iterdir() if p.is_dir())
    print(f'已存档 {len(days)} 天:')
    for d in days:
        mf = d / 'manifest.json'
        if mf.exists():
            m = json.loads(mf.read_text(encoding='utf-8'))
            ok = sum(1 for v in m['fields'].values() if v['status'] == 'ok')
            print(f'  {d.name}: {ok} 场 @ {m["archived_at_cst"]}')
        else:
            print(f'  {d.name}: 无 manifest')


def verify():
    if not ARCHIVE.exists():
        print('尚无存档。')
        return
    bad = 0
    for d in sorted(p for p in ARCHIVE.iterdir() if p.is_dir()):
        mf = d / 'manifest.json'
        if not mf.exists():
            print(f'  {d.name}: 缺 manifest')
            bad += 1
            continue
        m = json.loads(mf.read_text(encoding='utf-8'))
        for name, info in m['fields'].items():
            if info.get('status') != 'ok':
                continue
            f = d / FIELDS[name]
            if not f.exists() or sha256_file(f) != info['sha256']:
                print(f'  {d.name}/{name}: 哈希不符或缺失')
                bad += 1
    print(f'校验完成: {"全部通过" if bad == 0 else f"{bad} 项异常"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    if args.status:
        show_status()
    elif args.verify:
        verify()
    else:
        archive_today()
