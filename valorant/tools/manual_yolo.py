"""Собрать YOLO-разметку из итоговых аннотаций. Запуск из корня проекта."""
from pathlib import Path
import xml.etree.ElementTree as ET
names = ['dropped spike','enemy','planted spike','teammate']
folder = Path('manual_labels_export')
folder.mkdir(exist_ok=False)
for image in ET.parse('annotations/final.xml').findall('image'):
    w,h = int(image.get('width')), int(image.get('height'))
    rows=[]
    for box in image.findall('box'):
        k=names.index(box.get('label'))
        l,t,r,b=[float(box.get(a)) for a in ('xtl','ytl','xbr','ybr')]
        assert 0<=l<r<=w and 0<=t<b<=h
        rows.append(f'{k} {(l+r)/(2*w):.10f} {(t+b)/(2*h):.10f} {(r-l)/w:.10f} {(b-t)/h:.10f}\n')
    (folder/(Path(image.get('name')).stem+'.txt')).write_text(''.join(rows), encoding='utf8')
