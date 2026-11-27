from pathlib import Path
import csv, json
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GESTURES = ["anticlockwise", "backward", "clockwise", "down", "forward", "left", "right", "up", "wave"]
N_PER_CLASS = 5
SEQ_LEN, FEAT_DIM, IMG_SIZE = 30, 1280, 224
DEVICE = torch.device("cpu")
MODEL_EFF = ROOT / "models/gesture/efficientnet_b0_webcam_gesture_best.pth"
MODEL_LSTM = ROOT / "models/gesture/bilstm_temporal_gesture_best.pth"
OUT_CSV = ROOT / "results/gesture/phase5q10_full_live_validation.csv"
OUT_JSON = ROOT / "reports/phase5/phase5q10_full_live_validation_summary.json"

class BiLSTMGestureClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=FEAT_DIM, hidden_size=128, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=0.30)
        self.classifier = nn.Linear(256, len(GESTURES))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])

def load_state(path):
    ckpt = torch.load(path, map_location=DEVICE)
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt: ckpt = ckpt["state_dict"]
        elif "model_state_dict" in ckpt: ckpt = ckpt["model_state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict): ckpt = ckpt["model"]
    return {k.removeprefix("module."): v for k, v in ckpt.items()}

def load_extractor():
    net = models.efficientnet_b0(weights=None)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(GESTURES))
    net.load_state_dict(load_state(MODEL_EFF), strict=True)
    net.to(DEVICE).eval()
    return nn.Sequential(net.features, net.avgpool, nn.Flatten()).to(DEVICE).eval()

def extract(frame, extractor, transform):
    h, w = frame.shape[:2]
    roi = frame[int(h*.10):int(h*.90), int(w*.15):int(w*.85)]
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    x = transform(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): feat = extractor(x)
    arr = feat.squeeze(0).cpu().numpy().astype(np.float32)
    if arr.shape != (FEAT_DIM,): raise ValueError(f"Bad feature shape: {arr.shape}")
    return arr

def div(a,b): return float(a/b) if b else 0.0

def metrics(records):
    idx = {g:i for i,g in enumerate(GESTURES)}
    cm = np.zeros((9,9), dtype=np.int64)
    for r in records: cm[idx[r["ground_truth"]], idx[r["prediction"]]] += 1
    pc, ps, rs, fs = {}, [], [], []
    for i,g in enumerate(GESTURES):
        tp=int(cm[i,i]); fp=int(cm[:,i].sum()-tp); fn=int(cm[i,:].sum()-tp)
        p=div(tp,tp+fp); r=div(tp,tp+fn); f=div(2*p*r,p+r)
        pc[g]={"support":int(cm[i,:].sum()),"correct":tp,"accuracy":r,"precision":p,"recall":r,"f1":f}
        ps.append(p); rs.append(r); fs.append(f)
    correct=sum(int(r["correct"]) for r in records); n=len(records)
    return {"total_trials":n,"correct_trials":correct,"overall_accuracy":div(correct,n),
            "macro_precision":float(np.mean(ps)) if n else 0.0,
            "macro_recall":float(np.mean(rs)) if n else 0.0,
            "macro_f1":float(np.mean(fs)) if n else 0.0,
            "per_class":pc,"confusion_matrix":cm.tolist()}

def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True); OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    planned=[(g,r) for g in GESTURES for r in range(1,N_PER_CLASS+1)]
    print("="*70, "\nPHASE 5Q.10 - FULL CONTROLLED LIVE GESTURE VALIDATION\n", "="*70)
    print("45 planned trials; 5 per gesture; 30 fresh frames per trial.")
    print("SPACE=start trial | R=reset collection | Q=quit and save completed trials")
    print("Perform only the displayed gesture, consistently through all 30 frames.")
    print("\n[1/3] Loading EfficientNet-B0...")
    extractor=load_extractor(); print("    EfficientNet loaded: PASS")
    print("[2/3] Loading BiLSTM...")
    lstm=BiLSTMGestureClassifier().to(DEVICE)
    lstm.load_state_dict(load_state(MODEL_LSTM), strict=True); lstm.eval()
    print("    BiLSTM loaded: PASS")
    transform=transforms.Compose([transforms.Resize((IMG_SIZE,IMG_SIZE)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    print("[3/3] Opening webcam...")
    cap=cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Could not open webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    print("    Webcam opened: PASS")
    records=[]; i=0; buf=[]; collecting=False; last=""
    try:
        while i < len(planned):
            ok, frame=cap.read()
            if not ok: print("ERROR: webcam frame read failed"); break
            gt,rep=planned[i]; display=frame.copy(); h,w=frame.shape[:2]
            cv2.rectangle(display,(int(w*.15),int(h*.10)),(int(w*.85),int(h*.90)),(255,255,255),2)
            cv2.putText(display,f"Trial {i+1}/45",(20,35),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2)
            cv2.putText(display,f"GROUND TRUTH: {gt.upper()}",(20,72),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
            cv2.putText(display,f"Repetition: {rep}/{N_PER_CLASS}",(20,108),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            if collecting:
                cv2.putText(display,f"COLLECTING {len(buf)}/{SEQ_LEN}",(20,h-25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
                try: buf.append(extract(frame,extractor,transform))
                except Exception as e: print("Feature error:",e)
                if len(buf)==SEQ_LEN:
                    x=torch.from_numpy(np.stack(buf).astype(np.float32)).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        prob=torch.softmax(lstm(x),dim=1); conf,pred=prob.max(dim=1)
                    prediction=GESTURES[int(pred.item())]; c=float(conf.item()); good=prediction==gt
                    records.append({"trial_id":len(records)+1,"ground_truth":gt,"prediction":prediction,
                                    "confidence":c,"correct":int(good),"feature_count":len(buf)})
                    last=f"GT={gt} PRED={prediction} CONF={c*100:.2f}% {'CORRECT' if good else 'WRONG'}"
                    print(f"\nTrial {len(records)}: GT={gt}, Pred={prediction}, Conf={c*100:.2f}%, Correct={good}")
                    i+=1; buf=[]; collecting=False
            else: cv2.putText(display,"READY - SPACE to start",(20,h-25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
            if last: cv2.putText(display,last,(20,150),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
            cv2.imshow("Phase 5Q.10 - Full Live Validation",display); key=cv2.waitKey(1)&0xFF
            if key==ord("q"): print("\nQ pressed; saving completed trials."); break
            if key==ord("r"): buf=[]; collecting=False; last=""; print("\nCurrent collection reset; ground truth remains",gt)
            if key==ord(" ") and not collecting: buf=[]; collecting=True; last=""; print(f"\nSTARTING trial {i+1}/{len(planned)}: GT={gt}")
    finally:
        cap.release(); cv2.destroyAllWindows()
    fields=["trial_id","ground_truth","prediction","confidence","correct","feature_count"]
    with open(OUT_CSV,"w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(records)
    m=metrics(records); confs=[r["confidence"] for r in records]
    summary={"phase":"5Q.10","description":"Full controlled live validation of all nine gestures",
        "planned_trials":len(planned),"completed_trials":len(records),"trials_per_gesture_planned":N_PER_CLASS,
        "gesture_order":GESTURES,"sequence_length":SEQ_LEN,"feature_dimension":FEAT_DIM,**m,
        "average_confidence":float(np.mean(confs)) if confs else 0.0,
        "minimum_confidence":float(np.min(confs)) if confs else 0.0,
        "maximum_confidence":float(np.max(confs)) if confs else 0.0,
        "evaluation_note":"Controlled webcam session; not an independent-session or real-world generalization estimate.",
        "models_modified":False}
    with open(OUT_JSON,"w",encoding="utf-8") as f: json.dump(summary,f,indent=2)
    print("\n"+"="*70,"\nPHASE 5Q.10 SUMMARY\n"+"="*70)
    print(f"Completed trials: {len(records)}/{len(planned)}")
    if records:
        print(f"Correct: {m['correct_trials']}/{len(records)}")
        print(f"Live accuracy: {m['overall_accuracy']*100:.2f}%")
        print(f"Macro precision: {m['macro_precision']*100:.2f}%")
        print(f"Macro recall: {m['macro_recall']*100:.2f}%")
        print(f"Macro F1: {m['macro_f1']*100:.2f}%")
        print(f"Average confidence: {summary['average_confidence']*100:.2f}%")
        print("\nPer-class results:")
        for g in GESTURES:
            v=m["per_class"].get(g,{"support":0,"correct":0,"accuracy":0,"precision":0,"recall":0,"f1":0})
            print(f"  {g:14s} | support={v['support']:2d} | correct={v['correct']:2d} | acc={v['accuracy']*100:6.2f}% | precision={v['precision']*100:6.2f}% | recall={v['recall']*100:6.2f}% | F1={v['f1']*100:6.2f}%")
        print("\nConfusion matrix (rows=ground truth, columns=prediction):")
        print("Gesture order:",GESTURES); print(np.array(m["confusion_matrix"]))
    else: print("No completed trials.")
    print("\nCSV:",OUT_CSV); print("JSON:",OUT_JSON)
    print("Models and raw datasets were not modified.")

if __name__=="__main__": main()
