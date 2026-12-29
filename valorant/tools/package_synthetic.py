"""Запуск из каталога, где лежит valorant_synthetic_5124. Нужен только Python."""
from pathlib import Path
from collections import Counter
import csv, io, zipfile, math

data = Path('valorant_synthetic_5124')
archive = Path('valorant_synthetic_5124.zip')
if archive.exists():
    raise FileExistsError('Готовый ZIP уже существует. Выберите другую папку или сохраните его отдельно.')
with (data / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
expected = Counter(copy_paste=3843, brightness=427, contrast=427, crop=427)
if Counter(r['method'] for r in rows) != expected or len({r['id'] for r in rows}) != 5124:
    raise ValueError('Неверные количества или повторяющиеся id')
images = {p.stem for p in (data/'images').glob('*.png')}
labels = {p.stem for p in (data/'labels').glob('*.txt')}
if images != labels or images != {r['id'] for r in rows}:
    raise ValueError('Имена PNG, TXT и id манифеста не совпадают')
counts = Counter()
for r in rows:
    name = r['id']
    if not r['background'] or (r['method']=='copy_paste' and not r['donor']):
        raise ValueError(f'Отсутствует источник у {name}')
    if (data/'images'/f'{name}.png').stat().st_size == 0:
        raise ValueError(f'Пустой PNG {name}')
    for line in (data/'labels'/f'{name}.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        cl, *coords = line.split()
        x,y,w,h = map(float, coords)
        if int(cl) not in range(4) or not all(map(math.isfinite,[x,y,w,h])) or min(w,h)<=0 or min(x-w/2,y-h/2)<-2e-6 or max(x+w/2,y+h/2)>1.000002:
            raise ValueError(f'Некорректная рамка {name}: {line}')
        counts[int(cl)]+=1
print('Рамки по классам', sorted(counts.items()))
tmp=archive.with_suffix('.zip.part')
with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    # Не переносим столбец original с локальным путём пользователя.
    fields = [k for k in ('id','method','background','donor','cutout','sha256','status') if k in rows[0]]
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    z.writestr('valorant_synthetic_5124/manifest.csv', buf.getvalue().encode('utf-8-sig'))
    for r in rows:
        for folder,ext in [('images','.png'),('labels','.txt')]:
            z.write(data/folder/(r['id']+ext))
with zipfile.ZipFile(tmp) as z:
    if z.testzip() is not None: raise ValueError('Ошибка проверки ZIP')
tmp.rename(archive)
print('Готово', archive.resolve())
