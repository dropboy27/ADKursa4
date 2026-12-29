from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import csv, io, json, random, zipfile, shutil, hashlib, math
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


DATA = Path('valorant_clean_yolo') / 'train'
PACKS = ['valorant_real_cutouts', 'valorant_cutouts_v2', 'valorant_cutouts_v3', 'valorant_cutouts_v4']
NAMES = ['dropped spike', 'enemy', 'planted spike', 'teammate']
QUOTA = {0:510,1:1500,2:333,3:1500}
SEED = 417
FOLD = None  # Например, Path('fold1_train.txt')
SIZE = 416
UPRIGHT = ['valorant_cutouts_v2/2_planted_spike/planted_spike_v2_04.png', 'valorant_cutouts_v4/2_planted_spike/planted_spike_v4_01.png', 'valorant_real_cutouts/2_planted_spike/planted_spike_05.png']
def digest(data):
    return hashlib.sha256(data).hexdigest()

def parse(text):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        c, *nums = line.split()
        c = int(c)
        x,y,w,h = map(float, nums)
        coords = (x-w/2, y-h/2, x+w/2, y+h/2)
        if c not in range(4) or not (w>0 and h>0 and all(-2e-6 <= v <= 1.000002 for v in coords)):
            raise ValueError(line)
        rows.append((c, tuple(max(0,min(1,v))*SIZE for v in coords)))
    return rows

allowed = None if FOLD is None else {Path(x.strip()).name for x in Path(FOLD).read_text(encoding='utf-8-sig').splitlines()}
frames = {}
for path in sorted((DATA/'images').glob('*')):
    if path.suffix.lower() not in {'.png','.jpg','.jpeg','.webp'} or (allowed is not None and path.name not in allowed):
        continue
    txt = DATA/'labels'/(path.stem+'.txt')
    if not txt.exists():
        continue
    raw = txt.read_text(encoding='utf-8-sig').strip()
    if raw:
        frames[path.name] = (path,raw,parse(raw))
if not frames:
    raise FileNotFoundError(f'Нет размеченных кадров в {DATA.resolve()}')

def read_pack(pack):
    folder = Path(pack)
    if (folder/'manifest.csv').is_file():
        for r in csv.DictReader((folder/'manifest.csv').read_text(encoding='utf-8-sig').splitlines()):
            yield r, (folder/r['file']).read_bytes()
    else:
        with zipfile.ZipFile(pack+'.zip') as z:
            name = next(n for n in z.namelist() if n.split('/')[-1]=='manifest.csv')
            for r in csv.DictReader(z.read(name).decode('utf-8-sig').splitlines()):
                yield r, z.read(name[:-12]+r['file'])

bank = defaultdict(list)
donors = set()
for pack in PACKS:
    for r,data in read_pack(pack):
        name = Path(r['source']).name
        donors.add(name)
        if name not in frames:
            continue
        path,_,objects = frames[name]
        if digest(path.read_bytes()) != r['source_sha256']:
            raise ValueError(f'Изменился исходник {name}')
        c,box = objects[int(r['label_row'])-1]
        if c != int(r['class_id']):
            raise ValueError(name)
        pic = Image.open(io.BytesIO(data)).convert('RGBA')
        l,t,right,bottom = pic.getchannel('A').getbbox()
        if 'body_x' in r:
            x,y,w,h = [int(r['body_'+k]) for k in 'xywh']
            box = (x,y,x+w,y+h)
        else:
            box = [v-int(r[k]) for v,k in zip(box,'xyxy')]
        body = (max(l,box[0]),max(t,box[1]),min(right,box[2]),min(bottom,box[3]))
        if min(body[2]-body[0],body[3]-body[1]) <= 0:
            raise ValueError(r['file'])
        bank[c].append((pic,body,name,pack+'/'+r['file']))
# Отбор по оси центральной части прозрачной маски.
def lean(pic):
    alpha = np.asarray(pic.getchannel('A'))
    ys = np.arange(round(pic.height*.20),round(pic.height*.67))
    centers = [np.flatnonzero(alpha[j]>120).mean() for j in ys]
    return abs(float(np.polyfit(ys,centers,1)[0]))

bank[2] = [item for item in bank[2] if item[3] in UPRIGHT and lean(item[0])<=.02]
print('Вырезки по классам', {NAMES[c]:len(bank[c]) for c in range(4)})
print('Размеченных кадров', len(frames))
if any(not bank[c] for c in QUOTA if QUOTA[c]):
    raise ValueError('Не хватает доноров в train. Проверь имена изображений и выбранный фолд.')
def free(rect, objects):
    x,y,r,b = rect
    return all(r+5<=l or x>=u+5 or b+5<=t or y>=v+5 for _,(l,t,u,v) in objects)

def paste(bg,item,pos):
    score,x,y,w,h,base = pos
    pic,body,_,_ = item
    layer = pic.resize((w,h),Image.Resampling.LANCZOS)
    mask = layer.getchannel('A')
    lum = np.asarray(layer.convert('L'))[np.asarray(mask)>128]
    patch = np.asarray(bg.crop((x,y,x+w,y+h)).convert('L'))
    gain = float(np.clip(1+(patch.mean()-lum.mean())/650,.91,1.09))
    rgb = ImageEnhance.Brightness(layer.convert('RGB')).enhance(gain)
    result = bg.copy()
    result.paste(rgb,(x,y),mask)
    a,b,d,e = [v*s+offset for v,s,offset in zip(body,[w/pic.width,h/pic.height]*2,[x,y]*2)]
    norm = [(a+d)/2/SIZE,(b+e)/2/SIZE,(d-a)/SIZE,(e-b)/SIZE]
    return result,norm,(x,y,w,h,base,round(gain,5),round(score,3))
def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

# Участки с бирюзовой проекцией Spike исключены из новой партии.
bank[0]=[it for it in bank[0] if not ('_v4_' in it[3] and int(it[3][-6:-4]) in (1,2,3,4,5,7))]
BASE=Path(__file__).resolve().parent
root=Path('copy_paste')
for d in ['images','labels']:
    (root/d).mkdir(parents=True,exist_ok=True)
rng=random.Random(SEED)
skip=set((BASE/'excluded.txt').read_text().splitlines())
history=list(csv.DictReader((BASE/'pilots.csv').open(encoding='utf-8-sig')))
prior=defaultdict(list)
for r in history:
    prior[r['background']].append(r)
    if r['vote']=='-1' and r['class_id'] in ('1','3'):
        skip.add(r['background'])
rows=[]
used=defaultdict(list)
counts=Counter()
hashes=set()
def save(bg,img,r):
    n=r['background']
    key=r['id']
    old=frames[n][1]
    line=r['yolo']
    assert len(parse(old+'\n'+line))==len(frames[n][2])+1
    sha=digest(img.tobytes())
    assert sha not in hashes and sha!=digest(bg.tobytes())
    hashes.add(sha)
    if r['sha256']:assert r['sha256']==sha
    r['sha256']=sha
    (root/'labels'/(key+'.txt')).write_text(old+'\n'+line+'\n',encoding='utf-8')
    if not (root/'images'/(key+'.png')).exists() or digest(Image.open(root/'images'/(key+'.png')).tobytes())!=sha: img.save(root/'images'/(key+'.png'),compress_level=1)
    used[n].append(r)
    rows.append(r)
    counts[r['cutout']]+=1

for r0 in history:
    if r0['vote']!='1':continue
    r=r0.copy()
    del r['vote']
    r['status']='accepted'
    r['class_id']=int(r['class_id'])
    assert r['donor'] in frames
    bg=Image.open(frames[r['background']][0]).convert('RGB')
    pic=bg.copy()
    pic.paste(Image.open(BASE/'patches'/(r['id']+'.png')),(int(r['x']),int(r['y'])))
    save(bg,pic,r)
print('Пилоты',len(rows))
left=Counter(QUOTA)
left.subtract(Counter(r['class_id'] for r in rows))

def eligible(objects):
    if len(objects)!=1:return False
    k,(l,t,r,b)=objects[0]
    return k in (1,3) and 27<=b-t<=150 and 193<=b<=306 and .13<=(r-l)/(b-t)<=.57 and 53<l<348 and r<380

def positions(arr,box):
    l,t,r,b=box
    height=b-t
    # Ярко-бирюзовые силуэты за стеной не годятся как ориентир для ног.
    roi=arr[round(t):round(b),round(l):round(r)]
    red,g,blue=roi.transpose(2,0,1)
    if ((g>red+42)&(blue>red+24)&(g>120)).mean()>.23:return []
    ref=arr[round(b)+2:round(b)+8,round(l):round(r)].mean((0,1))
    mid=round((l+r)/2)
    res=[]
    for dy in (4,9,15):
        y=round(b)+dy
        if y>313:continue
        for sign in (-1,1):
            for gap in (12,19,29,42,56,72):
                x=round(l-gap if sign<0 else r+gap)
                if x<88 or x>320 or (x>265 and y>275):continue
                foot=arr[y-4:y+6,x-7:x+8]
                mean=foot.mean((0,1))
                diff=abs(mean-ref).mean()
                spread=foot.std((0,1)).mean()
                if diff>36 or spread>30:continue
                strip=arr[y:y+5,min(mid,x):max(mid,x)+1].mean(0)
                edge=abs(np.diff(strip,axis=0)).mean(1).max()
                if edge>48:continue
                score=float(diff+.7*spread+.38*edge+.12*gap+.22*abs(dy-8))
                res.append((score,x,y,gap))
    return sorted(res)

options={}
for n,(p,_,objs) in frames.items():
    if n in skip or not eligible(objs): continue
    pts=positions(np.asarray(Image.open(p).convert('RGB'),dtype=np.float32),objs[0][1])
    if pts:options[n]=pts
print('Фоны',len(options),'Осталось',left,flush=True)
def attempt(n,c):
    path,_,objs=frames[n]
    l,t,r,b=objs[0][1]
    h0=b-t
    if c%2==0 and (h0<40 or b<204 or b>292 or h0>115):return
    if c==2 and h0<49:return
    items=[it for it in bank[c] if it[2]!=n and all(it[3]!=u['cutout'] for u in prior[n]+used[n])]
    rng.shuffle(items)
    items.sort(key=lambda it:counts[it[3]])
    ratio={0:.243,2:.616}.get(c,1.)
    factor=rng.uniform(.97,1.04)
    for score,cx,cy,gap in options[n]:
        if c%2==0 and (score>41 or gap>56 or cy>300):continue
        if score>59:continue
        if any(abs(cx-int(u['x'])-int(u['w'])/2)<max(10,h0*.19) for u in used[n]):continue
        if any(u['vote']=='-1' and abs(cx-int(u['x'])-int(u['w'])/2)<16 for u in prior[n]):continue
        target=h0*ratio*factor*(1+min(.12,(cy-b)/h0*.55))
        for pic,body,donor,cut in items:
            scale=target/(body[3]-body[1])
            if scale>1.05:continue
            w,h=round(pic.width*scale),round(pic.height*scale)
            x,y=cx-w//2,cy-h
            if w<5 or h<10 or x<78 or x+w>340 or y<59 or not free((x,y,x+w,cy),objs):continue
            return (pic,body,donor,cut),(score,x,y,w,h,h0)

def add(n,c,it,pos):
    bg=Image.open(frames[n][0]).convert('RGB')
    img,norm,meta=paste(bg,it,pos)
    new_line=str(c)+' '+' '.join(f'{v:.8f}' for v in norm)
    key=f'bulk_{SEED}_{len(rows)-233:05d}'
    r=dict(id=key,class_id=c,added=NAMES[c],background=n,donor=it[2],cutout=it[3],seed=SEED,
           **dict(zip(('x','y','w','h','anchor_h','brightness','score'),meta)),yolo=new_line,sha256='',status='generated')
    save(bg,img,r)
    left[c]-=1

# Сначала отбираем ограниченные по масштабу классы. На каждом фоне
# допускается только один вариант каждого состояния Spike.
for c in [2,0]:
    pool=list(options)
    rng.shuffle(pool)
    pool.sort(key=lambda n:(len(used[n]), options[n][0][0]//10))
    for n in pool:
        if not left[c]:break
        if any(u['class_id']==c for u in used[n]):continue
        choice=attempt(n,c)
        if choice:add(n,c,*choice)
    print(c,left,flush=True)
for limit in range(1,4):
    pool=list(options)
    rng.shuffle(pool)
    for n in pool:
        if len(used[n])>=limit:continue
        classes=[c for c in (1,3) if left[c]>0]
        classes.sort(key=lambda c:(sum(u['class_id']==c for u in used[n]),-left[c]/QUOTA[c]+rng.random()*.15))
        for c in classes:
            choice=attempt(n,c)
            if choice:
                add(n,c,*choice)
                break
    print(limit,left,Counter(len(a) for a in used.values()),flush=True)
    if not sum(left.values()):break
write_csv(root/'manifest.csv',rows)
assert not sum(left.values())
