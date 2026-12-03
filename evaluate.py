import argparse, json, math
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
from model import resnet18
from data import make_loader
from corruption import CORRUPTIONS, RandomCorruption


def main():
    p=argparse.ArgumentParser(); p.add_argument('--test-dir',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--corruption', choices=CORRUPTIONS)
    p.add_argument('--probability', type=float, default=0.5)
    p.add_argument('--severity', type=int, choices=range(1,6), default=1)
    p.add_argument('--corruption-seed', type=int, default=1)
    a=p.parse_args()
    corruption=RandomCorruption(a.corruption,a.probability,a.severity,a.corruption_seed) if a.corruption else None
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=resnet18(num_classes=5).to(device)
    state=torch.load(a.checkpoint,map_location=device,weights_only=True)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
    model.eval(); truth=[]; pred=[]
    with torch.no_grad():
        for x,y in make_loader(a.test_dir,False,a.batch_size,corruption=corruption):
            truth.extend(y.tolist()); pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
    labels=list(range(5)); cm=confusion_matrix(truth,pred,labels=labels)
    report=classification_report(truth,pred,labels=labels,output_dict=True,zero_division=0)
    for i in labels:
        fp=cm[:,i].sum()-cm[i,i]; tn=cm.sum()-cm[i,:].sum()-fp
        report[str(i)]['specificity']=float(tn/(tn+fp)) if tn+fp else None
    acc=accuracy_score(truth,pred); n=len(truth); z=1.959963984540054
    center=(acc+z*z/(2*n))/(1+z*z/n); half=z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/(1+z*z/n)
    print(json.dumps({'corruption':a.corruption,'application_probability':a.probability if corruption else None,'severity':a.severity if corruption else None,'corruption_seed':a.corruption_seed if corruption else None,'corrupted_count':corruption.applied if corruption else 0,'accuracy':acc,'macro_f1':f1_score(truth,pred,labels=labels,average='macro',zero_division=0),'balanced_accuracy':balanced_accuracy_score(truth,pred),'quadratic_kappa':cohen_kappa_score(truth,pred,labels=labels,weights='quadratic'),'image_level_wilson_95_ci':[center-half,center+half],'confusion_matrix':cm.tolist(),'class_report':report},indent=2))

if __name__=='__main__': main()
