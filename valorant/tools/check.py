"""Проверка итоговых данных без CUDA и исходных видеозаписей."""
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
def read(name):
    return pd.read_csv(root / 'results' / (name + '.csv'))

def check(condition, message):
    if not condition:
        raise ValueError(message)

names = ['baseline', 'manual', 'synthetic_small', 'combined_small', 'synthetic_full', 'combined_full']
keys = ['fold','variant']
metrics = read('metrics').set_index(keys).sort_index()
expected = pd.MultiIndex.from_product([range(1,6),sorted(names)], names=keys)
check(metrics.index.equals(expected), 'Неверный список запусков')
fresh = read('metrics_new').set_index(keys).sort_index()
pd.testing.assert_frame_equal(metrics.loc[(slice(None), names[1::2]), :].sort_index(), fresh)
history = read('epochs')
noise = read('noise_by_fold')
for table, field, values in [(history,'epoch',list(range(1,41))), (noise,'sigma',[0,10,20])]:
    groups = table.groupby(keys)[field].apply(lambda x: sorted(x))
    check(groups.index.equals(expected) and all(x==values for x in groups), field)
pd.testing.assert_frame_equal(metrics, noise.query('sigma == 0').drop(columns='sigma').set_index(keys).sort_index())
summary = read('summary').set_index('variant').sort_index()
avg = metrics.groupby('variant').mean()
np.testing.assert_allclose(avg, summary[avg.columns])
np.testing.assert_allclose(100*(avg.mAP50_95-avg.loc['baseline','mAP50_95']),summary.delta_pp,atol=1e-8)
np.testing.assert_allclose(history.query('epoch == 40').groupby('variant').time.sum()/60, read('minutes').set_index('variant').sort_index()['sum'])
np.testing.assert_allclose(noise.groupby(['variant','sigma']).mAP50_95.mean().unstack(),read('noise_summary').set_index('variant').sort_index()[['0','10','20']])
print('30 моделей, 1 200 эпох, 90 оценок. Средние значения и время совпадают.')

ann = root/'annotations'
images = ET.parse(ann/'final.xml').findall('image')
classes = ['dropped spike','enemy','planted spike','teammate']
check(len(images)==len({x.get('name') for x in images})==261,'Число кадров')
check(sum(len(x.findall('box')) for x in images)==369,'Число рамок')
for im in images:
    path = ann/'labels'/Path(im.get('name')).with_suffix('.txt')
    rows = []
    for b in im.findall('box'):
        l,t,r,d = [float(b.get(k)) for k in ('xtl','ytl','xbr','ybr')]
        check(0<=l<r<=416 and 0<=t<d<=416, path)
        rows.append([classes.index(b.get('label')),(l+r)/832,(t+d)/832,(r-l)/416,(d-t)/416])
    labels = [[float(z) for z in line.split()] for line in path.read_text().splitlines() if line.strip()]
    np.testing.assert_allclose(rows, labels, atol=1e-9, rtol=0)
print('261 кадр и 369 рамок. Координаты XML и YOLO совпадают.')

cp = pd.read_csv(root/'copy_paste_code/reference.csv').set_index('id')
holdouts = set()
all_frames = []
for i in range(1,6):
    def files(name):
        lines = (root/'folds'/f'f{i}'/(name+'.txt')).read_text().splitlines()
        check(len(lines)==len(set(lines)), 'Повтор в списке '+name)
        return set(lines)
    base, hold, small, full = map(files, ['base','holdout','small','full'])
    check(not base & hold and not holdouts & hold, 'Пересечение отложенных кадров')
    holdouts.update(hold)
    all_frames.append(base|hold)
    check(len(small)==261 and small<=full, 'Малая выборка')
    for group in [small,full]:
        ids = {Path(x).stem for x in group} & set(cp.index)
        subset = cp.loc[list(ids)]
        check(set(subset.background)|set(subset.donor) <= base, 'Источник вне обучения')
        check(4*len(ids)>=3*len(group), 'Доля обычных аугментаций')
check(len(holdouts)==3007 and all(x==holdouts for x in all_frames),'Разбиение train')
print('Пять фолдов. Для Copy-Paste фоны и доноры входят в обучение своего фолда.')
