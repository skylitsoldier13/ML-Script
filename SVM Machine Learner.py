import os
import json
import glob
import numpy as np
from datetime import datetime

DataLocation = "//KTPO-DFSR1/KTPO FileSpace/725 IT FileSpace/JT Files/Scripts/MlTest/"
MachineLearningPath = "C:/Users/viewer/Desktop/Machine Learning/"
#MachineLearningPath = "C:/Users/mike.jurovcik/Desktop/Machine Learning/"
ErrorPath = "C:/Users/viewer/Desktop/Machine Learning/Errors"
#ErrorPath = "C:/Users/mike.jurovcik/Desktop/Machine Learning/Errors/"

os.makedirs(DataLocation,exist_ok=True)
os.makedirs(MachineLearningPath,exist_ok=True)
system_name = os.environ.get("COMPUTERNAME", "Unknown_System")

def CreateError(Exception):
    ErrorString = str(Exception)
    TimeStr = datetime.now().strftime("%Y.%m.%d-%H%M.%S")
    ErrorTitle = (f"{TimeStr} - Error.txt")
    FullErrorPath = os.path.join(ErrorPath,ErrorTitle)
    
    with open(FullErrorPath,"w") as ErLog:
        ErLog.write(ErrorString)

#Sigmoid is a way to map a number value to between 0 and 1.
def sigmoid(NormalizedInputs):
    return 1 / (1 + np.exp(-np.clip(NormalizedInputs, -500, 500)))

def SigmoidDerivative(Predictions):
    return Predictions * (1 - Predictions)

def DataProcessing(LogPath):
    try:
        with open(LogPath,"r") as file:
            JsonData = json.load(file)
    except Exception as Error:
        CreateError(Error)
        import sys
        sys.exit
    
    DataRows = []
    TargetRows = []
    
    # For each row in the loaded Json
    for DataPoint in JsonData:
        # Gather all the metrics for that row.
        for Timestamp,Metrics in DataPoint.items():
            
            try:
                CurrentUsage = float(Metrics["CurrentUsage"])
                MaxUsage = float(Metrics["MaxUsage"])
                Restarts = float(Metrics["Restarts"])
                
                try:
                    Time = Timestamp.split("-")[1]
                    Hour = int(Time[:2])
                    Minute = int(Time[2:4])
                    NormalizedTime = (Hour + (Minute / 60.0)) / 24.0
                except Exception:
                    NormalizedTime = 0.5
                    
                DataRows.append([NormalizedTime,CurrentUsage,MaxUsage,Restarts])
                
                LowMemory = 1.0 if (Restarts > 1 or (CurrentUsage / MaxUsage) > 0.90) else 0.0
                ExcessMemory = 1.0 if ((CurrentUsage / MaxUsage) < 0.65) else 0.0
                
                TargetRows.append([LowMemory,ExcessMemory])
            except Exception as Error:
                str(Error)
                CreateError(Error)
                
                
            
    BaseInputs = np.array(DataRows)
    Targets = np.array(TargetRows)
            
    MaxValues = np.maximum(BaseInputs.max(axis=0),[1.0,4096.0,4096.0,1.0])
    NormalizedInputs = BaseInputs/MaxValues
    
    return NormalizedInputs,Targets,BaseInputs[0]

def TrainAndEvaluate():
    LogPath = os.path.join(DataLocation,(f"{system_name}.json"))
    LogFile = glob.glob(LogPath)
    BrainPath = os.path.join(MachineLearningPath,"Neural Network Brain.json")
                
    NormalizedInputs,Targets,BaseInputs = DataProcessing(LogPath)
    
    if os.path.exists(BrainPath):
        with open(BrainPath,"r") as Memory:
            BrainData = json.load(Memory)
            Weights = np.array(BrainData["Weights"])
            Bias = np.array(BrainData["Bias"])
    else:
        np.random.seed(1)
        Weights = 2*np.random.random((4,2))-1
        Bias = np.zeros((1,2))
        
    LearningRate = 0.01
    Epochs = 2000
    
    for Epoch in range(Epochs):
        Predictions = sigmoid(np.dot(NormalizedInputs,Weights)+Bias)
        Error = Targets - Predictions
        Adjustments = Error*SigmoidDerivative(Predictions)
        Adjustments = np.clip(Adjustments,-1.0,1.0)
        
        Weights += np.dot(NormalizedInputs.T,Adjustments)*LearningRate
        Bias += np.sum(Adjustments*LearningRate,axis=0,keepdims=True)
        
    BrainPayload = {"Weights": Weights.tolist(),"Bias": Bias.tolist()}
    with open(BrainPath,"w") as NewBrain:
        json.dump(BrainPayload,NewBrain,indent=4)
        
    MostRecentNormalized = NormalizedInputs[0]
    RiskScore = sigmoid(np.dot(MostRecentNormalized,Weights)+Bias)[0]
    
    LowScore = RiskScore[0]*100
    HighScore = RiskScore[1]*100
    CleanLow = float(f"{LowScore:.4f}")
    CleanHigh = float(f"{HighScore:.4f}")
    
    Time = datetime.now().replace(microsecond=0)
    
    if os.path.exists(MachineLearningPath):
        HistoryPath = os.path.join(MachineLearningPath,"Result History.txt")
        HistoryEntry = (f"{Time}) - ({int(BaseInputs[1])}/{int(BaseInputs[2])} MB) - (Low Memory Score: {CleanLow:.2f}% - Excess Memory Score: {CleanHigh:.2f}%)")
        
        if os.path.exists(HistoryPath):
            with open(HistoryPath,"a") as file:
                file.write(f"{HistoryEntry}\n")

        else:            
            with open(HistoryPath,"w") as NewFile:
                NewFile.write(f"{HistoryEntry}\n")
        
        if CleanLow > 60 or CleanHigh > 60:
            AdjustMemory(Time,CleanLow,CleanHigh)
                     
def AdjustMemory(Time,CleanLow,CleanHigh):
    AdjustmentsPath = os.path.join(MachineLearningPath,"Memory Adjustments.txt")
    SvmDataPath = "C:/ProgramData/Shopview Monitor/Data/"
    SettingsPath = os.path.join(SvmDataPath,"Settings.json")

    if os.path.exists(SettingsPath):
        with open(SettingsPath,"r",encoding="utf-8-sig") as SFile:
            Settings = json.load(SFile)

        CurrentMemory = int(Settings["Memory"])
                
        if CleanLow > 60:
            Settings["Memory"] = CurrentMemory+100
            Message = "Low memory risk. Memory increased by 100"
        elif CleanHigh > 60:
            Settings["Memory"] = CurrentMemory-100
            Message = "Keeping uneeded memory. Memory decreased by 100"
            
        with open(SettingsPath,"w") as NewSettings:
            json.dump(Settings,NewSettings,indent=4)
        
    if os.path.exists(AdjustmentsPath):
        with open(AdjustmentsPath,"a") as file:
            file.write(f"{Time} - {Message}\n")
        
    else:
        with open(AdjustmentsPath,"w") as NewFile:
            NewFile.write(f"{Time} - {Message}\n")

TrainAndEvaluate()