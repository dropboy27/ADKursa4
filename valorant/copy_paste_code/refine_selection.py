from pathlib import Path
src=Path('bulk/generate.py').read_text().replace('Path(__file__).resolve().parent',"Path('bulk')")
exec(src[:src.index('def save')])
left=Counter()
exec(src[src.index('def eligible'):src.index('# Сначала')])
rs=list(csv.DictReader(open('copy_paste/manifest.csv',encoding='utf-8-sig')))
bad=set(Path('badlist').read_text().splitlines())
unsafe={r['background'] for r in rs if r['id'] in bad}
good=[r for r in rs if r['id'] not in bad]
for r in good:
 r['class_id']=int(r['class_id'])
 used[r['background']].append(r)
 counts[r['cutout']]+=1
left=Counter()
pool=[n for n in options if n not in unsafe and not n.lower().startswith(('teamm','ennemy','enemy2','defuser'))]
out={}
def save(bg,img,r):
 r['sha256']=digest(img.tobytes())
 img.save(root/'images'/(key+'.png'),compress_level=2)
 (root/'labels'/(key+'.txt')).write_text(frames[r['background']][1]+'\n'+r['yolo']+'\n',encoding='utf-8')
 used[r['background']].append(r)
 counts[r['cutout']]+=1
 out[key]=r
for r in rs:
 if r['id'] not in bad:continue
 key=r['id'];c=int(r['class_id'])
 rng.shuffle(pool)
 pool.sort(key=lambda n:(len(used[n]), options[n][0][0]))
 for n in pool:
  if len(used[n])>=4 or (c%2==0 and any(u['class_id']==c for u in used[n])):continue
  choice=attempt(n,c)
  if choice:
   add(n,c,*choice)
   out[key]['id']=key
   break
 else:raise RuntimeError(key)
print(len(out),Counter(len(v)for v in used.values()))
write_csv(Path('copy_paste/manifest.csv'),[out.get(r['id'],r) for r in rs])
