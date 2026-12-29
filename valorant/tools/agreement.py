from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile, numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score
ROOT = Path(__file__).resolve().parents[1]
def read(path):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z: root=ET.fromstring(z.read('annotations.xml'))
    else:root=ET.parse(path).getroot()
    images=root.findall('image')
    data={Path(i.get('name')).name:[(b.get('label'),[float(b.get(k)) for k in ('xtl','ytl','xbr','ybr')]) for b in i.findall('box')] for i in images}
    assert len(data)==len(images)==261
    return data
def iou(a,b):
    def area(x):return (x[2]-x[0])*(x[3]-x[1])
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/(area(a)+area(b)-inter)
A=read(ROOT / 'annotations/A.xml')
B=read(ROOT / 'annotations/B.xml')
assert A.keys()==B.keys()
table=[];detail=[]
for c in ['dropped spike','enemy','planted spike','teammate']:
    xs=[];ys=[];matches=[]
    for name in sorted(A):
        x=[b for k,b in A[name] if k==c]
        y=[b for k,b in B[name] if k==c]
        xs.append(int(bool(x)));ys.append(int(bool(y)))
        if x and y:
            m=np.array([[iou(a,b) for b in y] for a in x])
            r,k=linear_sum_assignment(-m)
            matches.extend(m[r,k])
            for i,j in zip(r,k):detail.append([name,c,i,j,m[i,j]])
    a,b=np.array(xs),np.array(ys)
    table.append([c,sum(a*b),sum(a*(1-b)),sum(b*(1-a)),sum((1-a)*(1-b)),np.mean(a==b),cohen_kappa_score(a,b),len(matches),np.mean(matches),sum(np.array(matches)>=.5)])
df=pd.DataFrame(table,columns=['class','both','A_only','B_only','neither','agreement','kappa','pairs','mean_iou','iou_ge_05'])
print(df.to_string(index=False))
df.to_csv(ROOT / 'results/agreement.csv',index=False)
pd.DataFrame(detail,columns=['file','class','a','b','iou']).to_csv(ROOT / 'results/iou.csv',index=False)
