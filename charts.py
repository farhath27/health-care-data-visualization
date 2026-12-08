import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9','#D55E00']
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left'})
df=pd.read_csv('patients_clean.csv')
# chart1
med=df.groupby('Diagnosis').Age.median().sort_values()
print(med, df.groupby('Diagnosis').Age.agg(['count','mean']))
fig,axes=plt.subplots(2,4,figsize=(12,5.5),sharex=True,sharey=True)
for ax,d in zip(axes.flat,med.index):
    a=df.loc[df.Diagnosis==d,'Age'].dropna()
    ax.hist(a,bins=range(18,109,10),color=P[0],edgecolor='white')
    ax.axvline(a.median(),color=P[5],lw=1.5,ls='--')
    ax.set_title(f'{d} (n = {len(a)})',fontsize=9)
fig.supxlabel('Age (years); dashed line = median'); fig.supylabel('Patients')
hi,lo=med.index[-1],med.index[0]
t1=f'{hi} patients are oldest (median {med.iloc[-1]:.0f}); {lo} youngest (median {med.iloc[0]:.0f})'
fig.suptitle(t1,x=0.01,ha='left',fontweight='bold'); plt.tight_layout(); fig.savefig('chart1.png',dpi=160); plt.close()
# chart2
d2=df.dropna(subset=['Sex'])
cnt=pd.crosstab(d2.Sex,d2.TreatmentOutcome)[['Improved','Stable','Worsened']]
sh=cnt.div(cnt.sum(1),axis=0)*100; print(cnt,sh.round(1))
from scipy.stats import chi2_contingency
chi=chi2_contingency(cnt); print('chi p',chi[1])
fig,ax=plt.subplots(figsize=(8,3.2))
sh.plot(kind='barh',stacked=True,color=[P[2],P[1],P[5]],ax=ax,width=0.6)
for b in ax.containers: ax.bar_label(b,fmt='%.0f%%',label_type='center',color='white',fontweight='bold')
ax.set_yticklabels([f'{s} (n = {cnt.loc[s].sum()})' for s in sh.index]); ax.set_ylabel('')
ax.set_xlabel('Share of patients (%)'); ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(0.5,-0.3),frameon=False)
t2=f'Outcomes are almost the same for women and men ({sh.loc["Female","Improved"]:.0f}% vs {sh.loc["Male","Improved"]:.0f}% improved)'
ax.set_title(t2); plt.tight_layout(); fig.savefig('chart2.png',dpi=160); plt.close()
# chart3
cols=['Age','Systolic','Diastolic','HeartRate','WeightKg','BMI','ComorbidityCount','PriorAdmissions12M','LengthOfStayDays']
corr=df[cols].corr(); print(corr.round(2))
fig,ax=plt.subplots(figsize=(8,6.5)); im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
ax.set_xticks(range(9)); ax.set_xticklabels(cols,rotation=45,ha='right'); ax.set_yticks(range(9)); ax.set_yticklabels(cols)
for i in range(9):
    for j in range(9): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(corr.iloc[i,j])>0.6 else 'black')
fig.colorbar(im,ax=ax,label='Correlation (r)')
ax.set_title('Older age goes with longer stays, higher BP and more conditions',fontsize=11)
plt.tight_layout(); fig.savefig('chart3.png',dpi=160)
c=corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack().sort_values(key=abs,ascending=False); print(c.head(6))
open('top.txt','w').write(c.head(6).to_string())
plt.close()
import pickle; pickle.dump(dict(t1=t1,t2=t2,cnt=cnt,sh=sh,p=chi[1],corr=corr,c=c,med=med),open('res.pkl','wb'))
