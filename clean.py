import pandas as pd, numpy as np
raw=pd.read_csv('/home/claude/kit/workora-healthcare-pharmacy-data-analytics-task-2/patients_admissions_raw.csv')
log={}
log['raw_rows']=len(raw)
df=raw.drop_duplicates().copy(); log['exact_dups']=len(raw)-len(df)
n=len(df); df=df.drop_duplicates('PatientID',keep='first'); log['id_dups']=n-len(df)
log['rows_after_dedup']=len(df)
s=df.Sex.str.strip().str.lower().map({'male':'Male','m':'Male','female':'Female','f':'Female'})
log['sex_unknown']=int(s.isna().sum()); df['Sex']=s
dm={'cva':'Stroke','t2dm':'Type 2 Diabetes','type 2 diabetes':'Type 2 Diabetes','chf':'Heart Failure','heart failure':'Heart Failure','htn':'Hypertension','hypertension':'Hypertension','copd':'COPD','stroke':'Stroke','pneumonia':'Pneumonia','asthma':'Asthma','chronic kidney disease':'Chronic Kidney Disease'}
df['Diagnosis']=df.Diagnosis.str.strip().str.lower().map(dm); assert df.Diagnosis.notna().all()
for c in ['AdmissionDate','DischargeDate','DateOfBirth']:
    def _p(x):
        if not isinstance(x,str) or not x.strip(): return pd.NaT
        x=x.strip()
        return pd.to_datetime(x,errors='coerce') if x[:4].isdigit() else pd.to_datetime(x,errors='coerce',dayfirst=True)
    df[c]=pd.to_datetime(df[c].map(_p))
age_dob=((df.AdmissionDate-df.DateOfBirth).dt.days/365.25).apply(np.floor)
bad=(df.Age<18)|(df.Age>110)
log['age_invalid']=int(bad.sum())
log['age_mismatch_valid']=int(((df.Age-age_dob).abs()>1)[~bad].sum())
df.loc[bad,'Age']=age_dob[bad]
df['Age']=df.Age.where(df.Age.between(18,110))
los=(df.DischargeDate-df.AdmissionDate).dt.days
log['los_mismatch']=int(((df.LengthOfStayDays-los).abs()>0).sum())
badlos=(df.LengthOfStayDays<0)|(df.LengthOfStayDays>120)
log['los_invalid']=int(badlos.sum())
df['LengthOfStayDays']=df.LengthOfStayDays.where(~badlos)
df.loc[df.LengthOfStayDays.isna()&los.between(0,120),'LengthOfStayDays']=los
h=df.HeightCm; log['height_metres']=int((h<3).sum()); df.loc[h<3,'HeightCm']=h*100
df['HeightCm']=df.HeightCm.where(df.HeightCm.between(100,220))
df['WeightKg']=df.WeightKg.where(df.WeightKg.between(25,250),np.nan)
df['HeartRate']=df.HeartRate.where(df.HeartRate.between(30,220),np.nan)
df['HbA1c']=df.HbA1c.where(df.HbA1c.between(3,20),np.nan)
bp=df.BloodPressure.str.extract(r'(\d+)\s*/\s*(\d+)').astype(float)
df['Systolic']=bp[0]; df['Diastolic']=bp[1]
df['Systolic']=df.Systolic.where(df.Systolic.between(60,260)); df['Diastolic']=df.Diastolic.where(df.Diastolic.between(30,160))
df['BMI']=df.WeightKg/(df.HeightCm/100)**2
log['bmi_out']=int(((df.BMI<12)|(df.BMI>70)).sum()); 
df['BMI']=df.BMI.where(df.BMI.between(12,70))
df['FollowUpBooked']=df.FollowUpBooked.str.strip().str.lower().str[0].map({'y':'Yes','n':'No'})
df.to_csv('patients_clean.csv',index=False)
import json; json.dump(log,open('log.json','w'),indent=1); print(log)
print(df.isna().sum()[lambda x:x>0]); print(df[['Age','HeartRate','WeightKg','HeightCm','BMI','LengthOfStayDays','Systolic','Diastolic']].describe().round(1).T)
