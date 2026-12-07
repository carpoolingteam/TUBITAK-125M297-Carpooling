import pandas as pd, json, numpy as np
import sys
# Ham anket yanıtları kişisel veri içerdiğinden depoda paylaşılmamaktadır.
# Kullanım: python ahp_tutarlilik.py <anket_yanitlari.xlsx> [cikti.xlsx]
d=pd.read_excel(sys.argv[1])
C=['Cinsiyet','Medeni hâl','Yaş / nesil','Eğitim seviyesi','Çalışan pozisyonu / meslek düzeyi','Sigara kullanımı','Müzik tercihleri','Sessizlik tercihi','Dakiklik']
RI=1.45
def mat(js):
    A=np.ones((9,9))
    for e in json.loads(js):
        l,r=C.index(e['left']),C.index(e['right']); v=float(e['ratio'])
        a = 1 if e['preferred']=='Eşit' else (v if e['preferred']==e['left'] else 1/v)
        A[l,r]=a; A[r,l]=1/a
    return A
def ahp(A):
    val,vec=np.linalg.eig(A); k=np.argmax(val.real); lam=val[k].real
    w=np.abs(vec[:,k].real); w/=w.sum(); CR=((lam-9)/8)/RI
    return w,lam,CR
cols=[c for c in d.columns if c!='timestamp']
d['Excel_satir']=np.arange(len(d))+2
d['tekrar']=d.duplicated(subset=cols)
res=[ahp(mat(j)) for j in d.ahp_pairwise_json]
d['lambda_max']=[r[1] for r in res]; d['CR']=[r[2] for r in res]
W=np.array([r[0] for r in res])
u=d[~d.tekrar]
print('tum satir:',len(d),'benzersiz:',len(u))
for t in [0.10,0.15,0.20]:
    print(f'CR<={t}: benzersiz {int((u.CR<=t).sum())}, tum satir {int((d.CR<=t).sum())}')
print(u.CR.describe().round(3))
old=d.iloc[:30]; print('eski 30: CR<=0.10 olan', int((old.CR<=0.10).sum()), ' benzersiz', int((~old.tekrar).sum()))
print('CR dagilimi (benzersiz):', np.histogram(u.CR,[0,.05,.1,.15,.2,.3,.5,1,5])[0])
key=pd.util.hash_pandas_object(d[cols].astype(str),index=False)
d['grup']=key.map({k:i+1 for i,k in enumerate(dict.fromkeys(key))})
g=d.groupby('grup').agg(n=('grup','size'),CR=('CR','first'),ilk=('Excel_satir','first'),ts0=('timestamp','min'),ts1=('timestamp','max')).sort_values('n',ascending=False)
print(g.head(10).to_string())
alleq=[all(e['preferred']=='Eşit' for e in json.loads(j)) for j in d.ahp_pairwise_json]
d['hep_esit']=alleq; print('tum karsilastirmalari Esit olan benzersiz:', int(d[~d.tekrar].hep_esit.sum()))
uu=d[~d.tekrar]; print(uu[uu.CR<=0.10][['Excel_satir','CR','hep_esit']].to_string())
uu=d[~d.tekrar & ~d.hep_esit]
print('bilgilendirici benzersiz:',len(uu))
for t in [.1,.15,.2,.25,.3,.35,.4]: print(t, int((uu.CR<=t).sum()))
out=d[['Excel_satir','timestamp','grup','tekrar','hep_esit','lambda_max','CR']].copy()
out['Tutarli_CR<=0.10']=out.CR<=0.10
for k,c in enumerate(['w_cinsiyet','w_medeni_hal','w_yas','w_egitim','w_pozisyon','w_sigara','w_muzik','w_sessizlik','w_dakiklik']): out[c]=W[:,k].round(5)
out['CR']=out.CR.round(4); out['lambda_max']=out.lambda_max.round(4)
out.to_excel(sys.argv[2] if len(sys.argv)>2 else 'AHP_tutarlilik_sonuclari.xlsx',index=False)
