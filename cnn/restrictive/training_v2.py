from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef, cohen_kappa_score, roc_auc_score,
    confusion_matrix)

PROJECT_ROOT = Path(r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
FEATURE_ROOT = PROJECT_ROOT / "datasets" / "restrictive" / "logmel_features"
SYNTHETIC_ROOT = PROJECT_ROOT / "datasets" / "restrictive" / "synthetic_v2_logmel_features"
MODEL_ROOT = PROJECT_ROOT / "models" / "restrictive" / "CNN_BiLSTM_SYNTHETIC_V2"
RESULT_ROOT = PROJECT_ROOT / "results" / "Restrictive" / "CNN_BiLSTM_SYNTHETIC_V2"
MODEL_ROOT.mkdir(parents=True, exist_ok=True)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

SEED=42; EPOCHS=50; BATCH_SIZE=8; LEARNING_RATE=1e-3; WEIGHT_DECAY=1e-4
PATIENCE=10; NUM_WORKERS=0; N_MELS=64; TIME_BINS=126; CNN_FEATURES=128
LSTM_HIDDEN=128; LSTM_LAYERS=1; DROPOUT=0.35; NUM_CLASSES=2


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

set_seed(SEED)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_real_manifest(fold, split):
    path=FEATURE_ROOT/f"fold_{fold}"/split/f"{split}_logmel_manifest.csv"
    if not path.exists(): raise FileNotFoundError(f"Manifest not found:\n{path}")
    df=pd.read_csv(path)
    required=["fold","split","subject_id","recording_id","target","lungbeat_index","feature_path"]
    missing=[c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Missing columns in {path}: {missing}")
    return df


def load_synthetic_manifest(fold):
    path=SYNTHETIC_ROOT/f"fold_{fold}"/"train"/"synthetic_v2_fibrosis_logmel_manifest.csv"
    if not path.exists(): raise FileNotFoundError(f"Synthetic V2 manifest not found:\n{path}")
    df=pd.read_csv(path)
    required=["fold","split","source_type","target","label","subject_id","recording_id","lungbeat_index","augmentation_type","feature_path"]
    missing=[c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Missing synthetic columns: {missing}")
    return df


def build_real_recordings(df):
    rows=[]
    for (subject_id, recording_id), group in df.groupby(["subject_id","recording_id"], sort=False):
        group=group.sort_values("lungbeat_index")
        targets=group["target"].astype(str).str.strip().unique()
        if len(targets)!=1: raise ValueError(f"Mixed target in {subject_id}/{recording_id}: {targets}")
        target=targets[0]
        if target.lower()=="normal": label=0
        elif target.lower()=="fibrosis": label=1
        else: raise ValueError(f"Unexpected target '{target}' in {subject_id}/{recording_id}")
        if group["lungbeat_index"].duplicated().any():
            raise ValueError(f"Duplicate LungBeat index in {subject_id}/{recording_id}")
        paths=group["feature_path"].tolist()
        if not paths: raise ValueError(f"No features for {subject_id}/{recording_id}")
        rows.append(dict(subject_id=str(subject_id), recording_id=str(recording_id), target=target,
                         label=label, feature_paths=paths, source_type="real", augmentation_type=0))
    return pd.DataFrame(rows)


def build_synthetic_recordings(df):
    rows=[]
    for (subject_id, recording_id, aug), group in df.groupby(["subject_id","recording_id","augmentation_type"], sort=False):
        group=group.sort_values("lungbeat_index")
        targets=group["target"].astype(str).str.strip().unique()
        labels=group["label"].astype(int).unique()
        if len(targets)!=1 or targets[0].lower()!="fibrosis": raise ValueError(f"Invalid synthetic target in {subject_id}/{recording_id}/AUG{aug}")
        if len(labels)!=1 or int(labels[0])!=1: raise ValueError(f"Invalid synthetic label in {subject_id}/{recording_id}/AUG{aug}")
        if group["lungbeat_index"].duplicated().any(): raise ValueError(f"Duplicate synthetic LungBeat index in {subject_id}/{recording_id}/AUG{aug}")
        rows.append(dict(subject_id=str(subject_id), recording_id=f"{recording_id}_V2_AUG{int(aug)}",
                         target="Fibrosis", label=1, feature_paths=group["feature_path"].tolist(),
                         source_type="synthetic_v2", augmentation_type=int(aug)))
    return pd.DataFrame(rows)


def build_training_recordings(fold):
    real=build_real_recordings(load_real_manifest(fold,"train"))
    syn=build_synthetic_recordings(load_synthetic_manifest(fold))
    normal=real[real.label==0]
    fibrosis=real[real.label==1]
    train=pd.concat([normal,fibrosis,syn],ignore_index=True)
    return train,real,syn


class RecordingDataset(Dataset):
    def __init__(self, dataframe): self.df=dataframe.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self,index):
        row=self.df.iloc[index]; seq=[]
        for fp in row.feature_paths:
            path=Path(fp)
            if not path.is_absolute(): path=PROJECT_ROOT/path
            if not path.exists(): raise FileNotFoundError(f"Feature not found:\n{path}")
            a=np.load(path).astype(np.float32)
            if a.shape!=(N_MELS,TIME_BINS): raise ValueError(f"Invalid shape {a.shape}: {path}")
            a=np.nan_to_num(a,nan=0.0,posinf=0.0,neginf=0.0)
            seq.append(torch.from_numpy(a))
        return torch.stack(seq),torch.tensor(int(row.label),dtype=torch.long),str(row.subject_id),str(row.recording_id)


def collate(batch):
    seqs=[b[0] for b in batch]; labels=[b[1] for b in batch]; subjects=[b[2] for b in batch]; recs=[b[3] for b in batch]
    lengths=[x.shape[0] for x in seqs]; order=sorted(range(len(lengths)),key=lambda i:lengths[i],reverse=True)
    seqs=[seqs[i] for i in order]; labels=[labels[i] for i in order]; subjects=[subjects[i] for i in order]; recs=[recs[i] for i in order]; lengths=[lengths[i] for i in order]
    padded=torch.zeros((len(seqs),max(lengths),N_MELS,TIME_BINS),dtype=torch.float32)
    for i,s in enumerate(seqs): padded[i,:s.shape[0]]=s
    return padded,torch.stack(labels),torch.tensor(lengths,dtype=torch.long),subjects,recs


class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.network=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(inplace=True),nn.AdaptiveAvgPool2d((1,1)))
    def forward(self,x): return self.network(x).flatten(1)


class RestrictiveCNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=CNNEncoder(); self.lstm=nn.LSTM(CNN_FEATURES,LSTM_HIDDEN,LSTM_LAYERS,batch_first=True,bidirectional=True,dropout=0.0)
        self.classifier=nn.Sequential(nn.Dropout(DROPOUT),nn.Linear(LSTM_HIDDEN*2,128),nn.ReLU(inplace=True),nn.Dropout(0.25),nn.Linear(128,NUM_CLASSES))
    def forward(self,x,lengths):
        b,t=x.size(0),x.size(1); z=x.reshape(b*t,1,N_MELS,TIME_BINS); z=self.encoder(z).reshape(b,t,CNN_FEATURES)
        packed=nn.utils.rnn.pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=True)
        packed_out,_=self.lstm(packed); out,_=nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True,total_length=t)
        idx=torch.arange(t,device=x.device); mask=(idx.unsqueeze(0)<lengths.to(x.device).unsqueeze(1)).unsqueeze(-1).float()
        feat=(out*mask).sum(1)/lengths.to(x.device).float().unsqueeze(1)
        return self.classifier(feat)


def class_weights(df):
    counts=df.label.value_counts().to_dict(); n=int(counts.get(0,0)); f=int(counts.get(1,0))
    if n==0 or f==0: raise ValueError("Both classes must be present in training")
    total=n+f
    return torch.tensor([total/(2*n),total/(2*f)],dtype=torch.float32,device=DEVICE)


def metrics(y_true,y_pred,y_prob):
    m={"accuracy":accuracy_score(y_true,y_pred),"balanced_accuracy":balanced_accuracy_score(y_true,y_pred),
       "precision":precision_score(y_true,y_pred,pos_label=1,zero_division=0),"recall":recall_score(y_true,y_pred,pos_label=1,zero_division=0),
       "f1":f1_score(y_true,y_pred,pos_label=1,zero_division=0),"mcc":matthews_corrcoef(y_true,y_pred),"cohen_kappa":cohen_kappa_score(y_true,y_pred)}
    m["roc_auc"]=roc_auc_score(y_true,y_prob) if len(np.unique(y_true))==2 else np.nan
    tn,fp,fn,tp=confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
    m.update(normal_specificity=tn/(tn+fp) if tn+fp else 0.0,fibrosis_sensitivity=tp/(tp+fn) if tp+fn else 0.0,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    return m


def train_epoch(model,loader,criterion,optimizer):
    model.train(); total=0.; yt=[]; yp=[]
    for x,y,lengths,_,_ in loader:
        x,y,lengths=x.to(DEVICE),y.to(DEVICE),lengths.to(DEVICE); optimizer.zero_grad(); logits=model(x,lengths); loss=criterion(logits,y); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step(); total+=loss.item()*x.size(0); pred=logits.argmax(1); yt.extend(y.detach().cpu().numpy()); yp.extend(pred.detach().cpu().numpy())
    return total/len(loader.dataset),metrics(np.asarray(yt),np.asarray(yp),np.asarray(yp))


@torch.no_grad()
def evaluate(model,loader,criterion):
    model.eval(); total=0.; yt=[]; yp=[]; prob=[]; rows=[]
    for x,y,lengths,subjects,recs in loader:
        x,y,lengths=x.to(DEVICE),y.to(DEVICE),lengths.to(DEVICE); logits=model(x,lengths); loss=criterion(logits,y); total+=loss.item()*x.size(0)
        p=torch.softmax(logits,1); pred=p.argmax(1); tv=y.cpu().numpy(); pv=pred.cpu().numpy(); pp=p[:,1].cpu().numpy(); yt.extend(tv); yp.extend(pv); prob.extend(pp)
        for i in range(len(subjects)): rows.append({"subject_id":subjects[i],"recording_id":recs[i],"true_label":int(tv[i]),"predicted_label":int(pv[i]),"prob_fibrosis":float(pp[i]),"sequence_length":int(lengths[i].item())})
    yt=np.asarray(yt); yp=np.asarray(yp); prob=np.asarray(prob)
    return total/len(loader.dataset),metrics(yt,yp,prob),pd.DataFrame(rows)


def verify_subject_separation(train_df,val_df,test_df):
    a=set(train_df.subject_id.astype(str)); b=set(val_df.subject_id.astype(str)); c=set(test_df.subject_id.astype(str))
    if a&b: raise RuntimeError(f"TRAIN/VALIDATION subject leakage: {a&b}")
    if a&c: raise RuntimeError(f"TRAIN/TEST subject leakage: {a&c}")
    if b&c: raise RuntimeError(f"VALIDATION/TEST subject leakage: {b&c}")
    print("Subject-level leakage check: PASSED")


def train_fold(fold):
    print("\n"+"="*80+f"\nFOLD {fold}\n"+"="*80)
    train,real_train,syn_train=build_training_recordings(fold)
    val=build_real_recordings(load_real_manifest(fold,"validation")); test=build_real_recordings(load_real_manifest(fold,"test"))
    verify_subject_separation(train,val,test)
    print("\nTraining composition:")
    print("Real Normal recordings   :",int((real_train.label==0).sum()))
    print("Real Fibrosis recordings :",int((real_train.label==1).sum()))
    print("Synthetic V2 recordings  :",len(syn_train))
    print("Total training recordings:",len(train))
    print("Validation recordings    :",len(val)); print("Test recordings          :",len(test))
    print("Training targets:"); print(train.label.value_counts().sort_index().rename(index={0:"Normal",1:"Fibrosis"}))

    tr=DataLoader(RecordingDataset(train),batch_size=BATCH_SIZE,shuffle=True,num_workers=NUM_WORKERS,collate_fn=collate)
    va=DataLoader(RecordingDataset(val),batch_size=BATCH_SIZE,shuffle=False,num_workers=NUM_WORKERS,collate_fn=collate)
    te=DataLoader(RecordingDataset(test),batch_size=BATCH_SIZE,shuffle=False,num_workers=NUM_WORKERS,collate_fn=collate)
    model=RestrictiveCNNBiLSTM().to(DEVICE); w=class_weights(train); print("\nClass weights:",float(w[0]),float(w[1])); criterion=nn.CrossEntropyLoss(weight=w)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=0.5,patience=3)
    best=-np.inf; best_epoch=0; wait=0; history=[]; ckpt=MODEL_ROOT/f"fold_{fold}_best.pt"
    for epoch in range(1,EPOCHS+1):
        tl,tm=train_epoch(model,tr,criterion,optimizer); vl,vm,_=evaluate(model,va,criterion); scheduler.step(vm["balanced_accuracy"]); lr=optimizer.param_groups[0]["lr"]
        history.append({"fold":fold,"epoch":epoch,"train_loss":tl,"val_loss":vl,"train_balanced_accuracy":tm["balanced_accuracy"],"val_balanced_accuracy":vm["balanced_accuracy"],"val_sensitivity":vm["fibrosis_sensitivity"],"val_specificity":vm["normal_specificity"],"learning_rate":lr})
        print(f"Epoch {epoch:02d} | Train Loss {tl:.4f} | Val Loss {vl:.4f} | Val BA {vm['balanced_accuracy']:.4f} | Val Sens {vm['fibrosis_sensitivity']:.4f} | Val Spec {vm['normal_specificity']:.4f}")
        if vm["balanced_accuracy"]>best:
            best=vm["balanced_accuracy"]; best_epoch=epoch; wait=0
            torch.save({"fold":fold,"epoch":epoch,"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"best_val_balanced_accuracy":best,"configuration":{"n_mels":N_MELS,"time_bins":TIME_BINS,"cnn_features":CNN_FEATURES,"lstm_hidden":LSTM_HIDDEN,"dropout":DROPOUT,"synthetic_v2":True}},ckpt)
        else: wait+=1
        if wait>=PATIENCE: print(f"Early stopping at epoch {epoch}."); break
    pd.DataFrame(history).to_csv(RESULT_ROOT/f"fold_{fold}_training_history.csv",index=False)
    state=torch.load(ckpt,map_location=DEVICE); model.load_state_dict(state["model_state_dict"])
    vl,vm,vpred=evaluate(model,va,criterion); tl,tm,tpred=evaluate(model,te,criterion)
    vpred.to_csv(RESULT_ROOT/f"fold_{fold}_validation_predictions.csv",index=False); tpred.to_csv(RESULT_ROOT/f"fold_{fold}_test_predictions.csv",index=False)
    r={"fold":fold,"best_epoch":best_epoch,"best_val_balanced_accuracy":best,"test_loss":tl,**{k:tm2 for k,tm2 in []}}
    r.update({"accuracy":tm["accuracy"],"balanced_accuracy":tm["balanced_accuracy"],"precision":tm["precision"],"sensitivity":tm["fibrosis_sensitivity"],"specificity":tm["normal_specificity"],"f1":tm["f1"],"mcc":tm["mcc"],"cohen_kappa":tm["cohen_kappa"],"roc_auc":tm["roc_auc"],"tn":tm["tn"],"fp":tm["fp"],"fn":tm["fn"],"tp":tm["tp"],"real_normal_train":int((real_train.label==0).sum()),"real_fibrosis_train":int((real_train.label==1).sum()),"synthetic_fibrosis_train":len(syn_train)})
    print("\nFinal test metrics:"); print(pd.Series(r).to_string())
    return r


def main():
    print("="*80); print("RESTRICTIVE LUNG FIBROSIS"); print("CNN-BiLSTM V2 WITH TRAINING-ONLY SYNTHETIC AUGMENTATION"); print("="*80)
    print("\nDevice:",DEVICE); print("Real features:",FEATURE_ROOT); print("Synthetic V2:",SYNTHETIC_ROOT); print("Results:",RESULT_ROOT)
    results=[]
    for fold in range(1,5): set_seed(SEED+fold); results.append(train_fold(fold))
    df=pd.DataFrame(results); df.to_csv(RESULT_ROOT/"cross_fold_results.csv",index=False)
    cols=["accuracy","balanced_accuracy","precision","sensitivity","specificity","f1","mcc","cohen_kappa","roc_auc"]
    summary=pd.DataFrame([{"metric":c,"mean":df[c].mean(),"std":df[c].std(ddof=1),"minimum":df[c].min(),"maximum":df[c].max()} for c in cols])
    summary.to_csv(RESULT_ROOT/"cross_fold_summary.csv",index=False)
    print("\n"+"="*80+"\nV2 CROSS-FOLD SUMMARY\n"+"="*80); print(summary.to_string(index=False)); print("\nResults:",RESULT_ROOT)

if __name__=="__main__": main()