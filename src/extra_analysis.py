import pandas as pd, numpy as np, joblib, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import *
F='reports/figures/'; B,O='#1d4f7a','#bc7a1a'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
tr,va,te=[pd.read_csv(f'data/splits/{n}.csv') for n in ['train','validation','test']]
def save(n): plt.tight_layout(); plt.savefig(F+n+'.png'); plt.close()
# EDA
fig,a=plt.subplots(1,2,figsize=(10,3.8))
c=tr.income.value_counts(); a[0].bar(c.index,c.values,color=[B,O]); a[0].set_title('Phân bố nhãn (Train)'); a[0].set_ylabel('Số mẫu')
for i,v in enumerate(c.values): a[0].text(i,v,f'{v:,} ({v/len(tr):.1%})',ha='center',va='bottom')
m=tr[['workclass','occupation','native-country']].isna().mean()*100; a[1].bar(m.index,m.values,color=B); a[1].set_title('Tỷ lệ thiếu (Train)'); a[1].set_ylabel('%'); save('eda_label_missing')
fig,a=plt.subplots(1,2,figsize=(10,3.8))
for ax,col,t,bins in [(a[0],'age','Tuổi',range(17,95,4)),(a[1],'hours-per-week','Số giờ làm/tuần',range(0,105,5))]:
    for lab,cl in [('<=50K',B),('>50K',O)]: ax.hist(tr[tr.income==lab][col],bins=bins,alpha=.6,color=cl,label=lab,density=True)
    ax.set_xlabel(t); ax.set_ylabel('Mật độ'); ax.legend()
save('eda_age_hours')
pos=tr.income.eq('>50K')
fig,a=plt.subplots(1,2,figsize=(10,4.8))
for ax,col,t in [(a[0],'education','Trình độ học vấn'),(a[1],'occupation','Nghề nghiệp')]:
    g=pos.groupby(tr[col].fillna('Missing')).mean().sort_values()*100; ax.barh(g.index,g.values,color=B); ax.set_title(t); ax.set_xlabel('Tỷ lệ >50K (%)'); ax.tick_params(labelsize=9)
save('eda_edu_occ')
# threshold
pk=joblib.load('models/logistic_with_sensitive.joblib'); P=pk['pipeline']; i=list(P.classes_).index('>50K')
pv=P.predict_proba(va[pk['features']])[:,i]; pt=P.predict_proba(te[pk['features']])[:,i]; yv=va.income.eq('>50K'); yt=te.income.eq('>50K')
ts=np.linspace(.05,.95,91)
for f,l,cl in [(precision_score,'Precision',B),(recall_score,'Recall',O),(f1_score,'F1','#2e8b57')]: plt.plot(ts,[f(yv,pv>=t,zero_division=0) for t in ts],label=l,color=cl)
plt.gcf().set_size_inches(7,4)
for t in [.35,.5,.65]: plt.axvline(t,ls=':',c='gray')
plt.xlabel('Ngưỡng'); plt.ylabel('Giá trị'); plt.legend(); save('val_threshold')
best=max(ts,key=lambda t:f1_score(yv,pv>=t)); print('finegrid best',best,f1_score(yv,pv>=best))
fig,a=plt.subplots(1,2,figsize=(10,4.2))
x,y,_=roc_curve(yt,pt); a[0].plot(x,y,c=B); a[0].plot([0,1],[0,1],'--',c='gray'); a[0].set(xlabel='FPR',ylabel='TPR',title=f'ROC (AUC = {roc_auc_score(yt,pt):.3f})')
p,r,_=precision_recall_curve(yt,pt); a[1].plot(r,p,c=O); a[1].axhline(yt.mean(),ls='--',c='gray'); a[1].set(xlabel='Recall',ylabel='Precision',title=f'Precision–Recall (AP = {average_precision_score(yt,pt):.3f})')
save('test_roc_pr')
# coefficients
names=P[0].get_feature_names_out(); co=P[-1].coef_[0]; o=np.argsort(co); o=np.r_[o[:10],o[-10:]]
plt.figure(figsize=(8,6)); plt.barh([names[k].split('__')[1] for k in o],co[o],color=[O if co[k]<0 else B for k in o]); plt.xlabel('Hệ số (log-odds)'); plt.tick_params(labelsize=9); save('coefficients')
# error probs
pred=pt>=.35
plt.figure(figsize=(7,3.8)); plt.hist([pt[pred&~yt],pt[~pred&yt]],bins=np.arange(0,1.05,.05),label=['False Positive','False Negative'],color=[O,B]); plt.axvline(.35,c='k',ls=':'); plt.xlabel('Xác suất >50K'); plt.ylabel('Số mẫu'); plt.legend(); save('error_probs')
# fairness with Wilson CI
def wil(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return p,c-h,c+h
fig,a=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for ax,title,mask_pos in [(a[0],'TPR',yt),(a[1],'FPR',~yt)]:
    groups=[(g,te.sex==g) for g in ['Female','Male']]+[(g,te.race==g) for g in ['White','Black','Asian-Pac-Islander','Amer-Indian-Eskimo','Other']]
    for k,(g,m) in enumerate(groups):
        n=(m&mask_pos).sum(); p,lo,hi=wil((m&mask_pos&pred).sum(),n); ax.errorbar(p,k,xerr=[[p-lo],[hi-p]],fmt='o',color=B,capsize=3); print(title,g,n,round(p,4),round(lo,3),round(hi,3))
    ax.set_yticks(range(7),[g for g,_ in groups]); ax.set_title(title+' (KTC 95%)'); ax.set_xlim(0,1)
a[0].invert_yaxis(); save('fairness_ci')
# with vs without sensitive (validation)
for name in ['logistic_without_sensitive','logistic_with_sensitive']:
    q=joblib.load(f'models/{name}.joblib'); pr=q['pipeline'].predict_proba(va[q['features']])[:,1]; h=pr>=.35
    print(name,q['C'],'acc',accuracy_score(yv,h),'f1',f1_score(yv,h),'prauc',average_precision_score(yv,pr))
    for g in ['Female','Male']:
        m=va.sex==g; print('  ',g,'TPR',h[m&yv].mean(),'FPR',h[m&~yv].mean(),'sel',h[m].mean())
# data checks
full=pd.concat([tr,va,te]); print('dup all',full.duplicated().sum(),'dup train',tr.duplicated().sum(),'test rows in train',te.merge(tr.drop_duplicates(),how='inner').shape[0])
print(full.isna().sum()[lambda s:s>0], full.isna().any(axis=1).sum())
print(pd.crosstab(tr.relationship,tr.sex)); print(pd.read_csv('reports/results/train_iqr_outliers.csv').to_string())
e=te.copy(); e['p']=pt; fp=e[pred&~yt]; fn=e[~pred&yt]
cols=['age','education','occupation','marital-status','sex','hours-per-week','capital-gain','p']
for n,d in [('FPhi',fp.nlargest(1,'p')),('FNlo',fn.nsmallest(1,'p')),('near',fn.nlargest(1,'p'))]: print(n,d[cols].to_dict('records'))
for n,d in [('FP',fp),('FN',fn),('TP',e[pred&yt]),('TN',e[~pred&~yt])]: print(n,len(d),'married',(d['marital-status']=='Married-civ-spouse').mean(),'edu',d['education-num'].mean(),'male',(d.sex=='Male').mean(),'medp',d.p.median(),'gain>0',(d['capital-gain']>0).mean())

# Hình 6.1 và 8.1: vẽ từ kết quả của evaluate.py và fairness.py
m=pd.read_csv('reports/results/final_test_metrics.csv').iloc[0]
s=pd.read_csv('reports/results/fairness_by_sex.csv').set_index('group').loc[['Female','Male']]
plt.figure(figsize=(6.2,3.255))
bars=plt.bar(['Accuracy','Precision','Recall','F1','ROC-AUC','PR-AUC'],[m[k] for k in ['accuracy','precision','recall','f1','roc_auc','pr_auc']],color=B)
plt.bar_label(bars,fmt='%.3f',fontsize=9); plt.ylim(0,1.05); plt.title('Hiệu năng trên tập Test'); save('test_metrics')
plt.figure(figsize=(5.7,3.353))
for k,(col,cl) in enumerate([('TPR',B),('FPR',O)]):
    bars=plt.bar(np.arange(2)+(k-.5)*.36,s[col]*100,.36,label=col,color=cl); plt.bar_label(bars,fmt='%.1f%%',fontsize=9)
plt.xticks([0,1],['Nữ','Nam']); plt.ylim(0,100); plt.ylabel('%'); plt.title('TPR và FPR theo giới tính (Test)'); plt.legend(); save('test_fairness_sex')
