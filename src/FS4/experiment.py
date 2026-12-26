"""Classification and clustering of MNIST using B1 contour-pixel features."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")


def display(value):
    if hasattr(value, "to_string"):
        print(value.to_string(index=False))
    else:
        print(value)


def main():
    # Imports
    from pathlib import Path
    import copy
    import hashlib
    import json
    import os
    import random
    import shutil
    import subprocess
    import time

    import joblib
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image as PILImage, ImageChops, ImageFilter
    from scipy.cluster.hierarchy import linkage, cut_tree, dendrogram
    from sklearn import set_config
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
        f1_score, precision_score, recall_score, roc_auc_score, silhouette_score,
        davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score,
        normalized_mutual_info_score, homogeneity_score, completeness_score, v_measure_score)
    from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_config(working_memory=256)
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})

    # Data source
    REFERENCE_COMMIT = '390c18c4ad6b6ed8415fc8bfcdb37bd535f0343a'
    REPOSITORY = 'https://github.com/Sasindu99-ai/num-classify.git'
    candidates = [Path.cwd(), *Path.cwd().parents]
    ROOT = next((p for p in candidates if (p/'data/raw').is_dir() and (p/'.git').exists()),
                Path.cwd()/'num-classify')
    git_env = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1', GIT_TERMINAL_PROMPT='0')
    if not (ROOT/'.git').exists():
        subprocess.run(['git','clone','--depth','1','--filter=blob:none','--sparse',REPOSITORY,str(ROOT)], env=git_env, check=True)
        subprocess.run(['git','-C',str(ROOT),'fetch','--depth','1','origin',REFERENCE_COMMIT], env=git_env, check=True)
        subprocess.run(['git','-C',str(ROOT),'sparse-checkout','set','data/raw'], env=git_env, check=True)
        subprocess.run(['git','-C',str(ROOT),'checkout','--detach',REFERENCE_COMMIT], env=git_env, check=True)

    RAW = ROOT/'data/raw'
    raw_paths = [RAW/'mnist_train.csv', RAW/'mnist_test.csv']
    def is_pointer(path):
        if not path.is_file(): return True
        with path.open('rb') as f: return f.read(100).startswith(b'version https://git-lfs.github.com/spec/v1')
    if any(is_pointer(p) for p in raw_paths):
        if shutil.which('git-lfs') is None and shutil.which('apt-get'):
            subprocess.run(['apt-get','update','-qq'],check=True)
            subprocess.run(['apt-get','install','-y','-qq','git-lfs'],check=True)
        subprocess.run(['git','-C',str(ROOT),'lfs','install','--local'],check=True)
        subprocess.run(['git','-C',str(ROOT),'lfs','pull','--include=data/raw/mnist_train.csv,data/raw/mnist_test.csv','--exclude='],check=True)

    RESULTS = ROOT/'results/FS4'
    TABLES, FIGURES, MODELS = [RESULTS/name for name in ['tables','figures','models']]
    FEATURES = ROOT/'data/features/FS4'
    for folder in [TABLES,FIGURES,MODELS,FEATURES]: folder.mkdir(parents=True,exist_ok=True)

    def save_figure(name):
        plt.savefig(FIGURES/name,dpi=140,bbox_inches='tight')
        plt.close()

    # Data split
    train_frame = pd.read_csv(RAW/'mnist_train.csv')
    test_frame = pd.read_csv(RAW/'mnist_test.csv')
    assert train_frame.shape == (60000,785)
    assert test_frame.shape == (10000,785)
    assert not train_frame.isna().any().any() and not test_frame.isna().any().any()

    y_all = train_frame.iloc[:,0].to_numpy(dtype=np.int64)
    y_test = test_frame.iloc[:,0].to_numpy(dtype=np.int64)
    images_all = train_frame.iloc[:,1:].to_numpy(dtype=np.float32).reshape(-1,28,28)/255.0
    images_test = test_frame.iloc[:,1:].to_numpy(dtype=np.float32).reshape(-1,28,28)/255.0
    train_indices,val_indices = train_test_split(np.arange(len(y_all)),test_size=6000,
        stratify=y_all,random_state=SEED)
    images_train,images_val = images_all[train_indices],images_all[val_indices]
    y_train,y_val = y_all[train_indices],y_all[val_indices]
    assert not np.intersect1d(train_indices,val_indices).size
    assert set(np.unique(y_train)) == set(range(10))
    assert images_all.min() >= 0 and images_all.max() <= 1

    partitions = pd.DataFrame({'Partition':['Training','Validation','Test'],
        'Images':[len(y_train),len(y_val),len(y_test)],'Image shape':['28 × 28']*3})
    display(partitions)
    del train_frame,test_frame,images_all

    # Contours
    def extract_contour(image, threshold=100):
        image_u8 = (np.clip(image,0,1)*255).astype(np.uint8)
        foreground = PILImage.fromarray(image_u8).point(lambda p: 255 if p > threshold else 0)
        eroded = foreground.filter(ImageFilter.MinFilter(3))
        return np.asarray(ImageChops.subtract(foreground,eroded),dtype=np.float32)/255.0

    def contour_features(images):
        return np.stack([extract_contour(image) for image in images]).reshape(len(images),784).astype(np.float32)

    X_train = contour_features(images_train)
    X_val = contour_features(images_val)
    X_test = contour_features(images_test)
    assert X_train.shape == (54000,784) and X_val.shape == (6000,784) and X_test.shape == (10000,784)
    assert np.isin(X_train,[0,1]).all()
    np.savez_compressed(FEATURES/'b1_features.npz',X_train=X_train.astype(np.uint8),y_train=y_train,
        X_val=X_val.astype(np.uint8),y_val=y_val,X_test=X_test.astype(np.uint8),y_test=y_test)
    display(pd.DataFrame({'Partition':['Training','Validation','Test'],
        'Feature shape':[str(X_train.shape),str(X_val.shape),str(X_test.shape)],'Values':['0 or 1']*3}))

    # Preprocessing figures
    fig,axes = plt.subplots(2,6,figsize=(11,4))
    for i in range(6):
        axes[0,i].imshow(images_train[i],cmap='gray',vmin=0,vmax=1)
        axes[0,i].set_title(f'Digit {y_train[i]}')
        axes[1,i].imshow(X_train[i].reshape(28,28),cmap='gray',vmin=0,vmax=1)
        for row in range(2): axes[row,i].axis('off')
    fig.text(.01,.70,'Raw',rotation=90,va='center')
    fig.text(.01,.27,'Contour',rotation=90,va='center')
    fig.tight_layout(rect=[.025,0,1,1])
    save_figure('01_original_and_contour.png')

    plt.figure(figsize=(7,3))
    plt.bar(range(10),np.bincount(y_train,minlength=10),color='#596b85')
    plt.xticks(range(10));plt.xlabel('Digit');plt.ylabel('Training images')
    save_figure('02_class_balance.png')

    # Classifier utilities
    def stratified_subset(labels,limit,seed):
        if limit >= len(labels): return np.arange(len(labels))
        splitter=StratifiedShuffleSplit(n_splits=1,train_size=limit,random_state=seed)
        selected,_=next(splitter.split(np.zeros(len(labels)),labels))
        return np.sort(selected)

    tuning_indices = stratified_subset(y_train,8000,44)
    diagnostic_indices = stratified_subset(y_train,2000,45)
    models,model_records = {},{}

    def classical_scores(model,X):
        scores=model.predict_proba(X) if hasattr(model,'predict_proba') else model.decision_function(X)
        predicted=model.classes_[scores.argmax(axis=1)]
        aligned=np.zeros((len(X),10),dtype=np.float64)
        aligned[:,model.classes_.astype(int)]=scores
        return predicted,aligned

    def record_classical(key,name,model,parameters,fit_seconds,search_seconds):
        predicted,_=classical_scores(model,X_val)
        train_predicted,_=classical_scores(model,X_train[diagnostic_indices])
        path=MODELS/f'{key}.joblib'
        joblib.dump(model,path,compress=3)
        models[key]=model
        model_records[key]={'Model':name,'parameters':parameters,
            'validation_accuracy':accuracy_score(y_val,predicted),
            'training_diagnostic':accuracy_score(y_train[diagnostic_indices],train_predicted),
            'fit_seconds':fit_seconds,'search_seconds':search_seconds,'model_bytes':path.stat().st_size}

    # Knn
    knn_rows=[]
    start=time.perf_counter()
    for k in [3,5,7]:
        candidate=KNeighborsClassifier(n_neighbors=k,weights='distance',algorithm='brute',n_jobs=2)
        candidate.fit(X_train[tuning_indices],y_train[tuning_indices])
        predicted=candidate.predict(X_val)
        knn_rows.append({'k':k,'validation_accuracy':accuracy_score(y_val,predicted)})
    knn_search_seconds=time.perf_counter()-start
    knn_search=pd.DataFrame(knn_rows).sort_values('validation_accuracy',ascending=False,kind='stable')
    best_k=int(knn_search.iloc[0]['k'])
    knn_search.to_csv(TABLES/'knn_tuning.csv',index=False)
    display(knn_search.assign(validation_accuracy=lambda d:100*d.validation_accuracy)
            .rename(columns={'k':'Neighbours','validation_accuracy':'Tuning validation accuracy (%)'}))
    start=time.perf_counter()
    knn_model=KNeighborsClassifier(n_neighbors=best_k,weights='distance',algorithm='brute',n_jobs=2)
    knn_model.fit(X_train,y_train)
    knn_fit_seconds=time.perf_counter()-start
    record_classical('knn','k-Nearest Neighbours (k-NN)',knn_model,{'k':best_k},knn_fit_seconds,knn_search_seconds)

    # Svm
    svm_rows=[]
    start=time.perf_counter()
    for C in [0.1,1.0,10.0]:
        candidate=LinearSVC(C=C,dual='auto',tol=1e-3,max_iter=20000,random_state=SEED)
        candidate.fit(X_train[tuning_indices],y_train[tuning_indices])
        svm_rows.append({'C':C,'validation_accuracy':accuracy_score(y_val,candidate.predict(X_val))})
    svm_search_seconds=time.perf_counter()-start
    svm_search=pd.DataFrame(svm_rows).sort_values('validation_accuracy',ascending=False,kind='stable')
    best_C=float(svm_search.iloc[0]['C'])
    svm_search.to_csv(TABLES/'svm_tuning.csv',index=False)
    display(svm_search.assign(validation_accuracy=lambda d:100*d.validation_accuracy)
            .rename(columns={'validation_accuracy':'Tuning validation accuracy (%)'}))
    start=time.perf_counter()
    svm_model=LinearSVC(C=best_C,dual='auto',tol=1e-3,max_iter=20000,random_state=SEED)
    svm_model.fit(X_train,y_train)
    svm_fit_seconds=time.perf_counter()-start
    record_classical('svm','Support Vector Machine (SVM, linear)',svm_model,{'C':best_C},svm_fit_seconds,svm_search_seconds)

    # Cnn architecture
    BATCH_SIZE=128
    MAX_EPOCHS=12
    PATIENCE=3
    CNN_CONFIGS=[
        {'filters':[16,32],'dropout':0.3,'learning_rate':0.001},
        {'filters':[32,64],'dropout':0.3,'learning_rate':0.001},
        {'filters':[32,64],'dropout':0.5,'learning_rate':0.001},
        {'filters':[32,64],'dropout':0.5,'learning_rate':0.0003},
    ]

    def make_cnn(parameters):
        first,second=parameters['filters']
        return nn.Sequential(
            nn.Conv2d(1,first,3),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(first,second,3),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Dropout(parameters['dropout']),nn.Linear(second*5*5,10))

    def image_loader(X,y=None,shuffle=False):
        images=torch.from_numpy(np.asarray(X,dtype=np.float32).reshape(-1,1,28,28))
        dataset=(TensorDataset(images) if y is None else
                 TensorDataset(images,torch.from_numpy(np.asarray(y,dtype=np.int64))))
        generator=torch.Generator().manual_seed(SEED)
        return DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=shuffle,num_workers=0,generator=generator)

    def cnn_scores(model,X):
        model.eval()
        scores=[]
        with torch.inference_mode():
            for (batch,) in image_loader(X):
                scores.append(torch.softmax(model(batch.to(DEVICE)),dim=1).cpu().numpy())
        scores=np.concatenate(scores)
        return scores.argmax(axis=1),scores

    # Cnn training function
    def train_cnn_trial(parameters,trial):
        torch.manual_seed(SEED)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
        model=make_cnn(parameters).to(DEVICE)
        optimiser=torch.optim.Adam(model.parameters(),lr=parameters['learning_rate'])
        criterion=nn.CrossEntropyLoss()
        train_loader=image_loader(X_train,y_train,shuffle=True)
        validation_loader=image_loader(X_val,y_val)
        best_key=(-1.0,-float('inf'))
        best_state=None
        stale=0
        history=[]
        start=time.perf_counter()
        for epoch in range(1,MAX_EPOCHS+1):
            model.train()
            train_loss=train_correct=train_count=0
            for images,labels in train_loader:
                images,labels=images.to(DEVICE),labels.to(DEVICE)
                optimiser.zero_grad(set_to_none=True)
                logits=model(images)
                loss=criterion(logits,labels)
                loss.backward()
                optimiser.step()
                train_loss+=float(loss.detach())*len(labels)
                train_correct+=int((logits.argmax(1)==labels).sum())
                train_count+=len(labels)
            model.eval()
            val_loss=val_correct=val_count=0
            with torch.inference_mode():
                for images,labels in validation_loader:
                    images,labels=images.to(DEVICE),labels.to(DEVICE)
                    logits=model(images)
                    val_loss+=float(criterion(logits,labels))*len(labels)
                    val_correct+=int((logits.argmax(1)==labels).sum())
                    val_count+=len(labels)
            record={'epoch':epoch,'train_loss':train_loss/train_count,
                'train_accuracy':train_correct/train_count,'val_loss':val_loss/val_count,
                'val_accuracy':val_correct/val_count}
            history.append(record)
            pd.DataFrame(history).to_csv(TABLES/f'cnn_trial_{trial}_epochs.csv',index=False)
            key=(record['val_accuracy'],-record['val_loss'])
            if key>best_key:
                best_key=key
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                best_epoch=epoch
                torch.save({'parameters':parameters,'state_dict':best_state,'epoch':best_epoch},MODELS/f'cnn_trial_{trial}.pt')
                stale=0
            else:
                stale+=1
            print(f"Trial {trial}, epoch {epoch}: training {100*record['train_accuracy']:.2f}%, validation {100*record['val_accuracy']:.2f}%")
            if stale>=PATIENCE: break
        if DEVICE.type=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        history=pd.DataFrame(history)
        history.to_csv(TABLES/f'cnn_trial_{trial}_epochs.csv',index=False)
        torch.save({'parameters':parameters,'state_dict':best_state,'epoch':best_epoch},MODELS/f'cnn_trial_{trial}.pt')
        chosen=history.iloc[best_epoch-1]
        return {'trial':trial,'parameters':json.dumps(parameters),'best_epoch':best_epoch,
            'epochs_completed':len(history),'val_accuracy':float(chosen.val_accuracy),
            'val_loss':float(chosen.val_loss),'fit_seconds':elapsed},history

    # Cnn search
    cnn_rows=[]
    cnn_histories={}
    for trial,parameters in enumerate(CNN_CONFIGS,start=1):
        row,history=train_cnn_trial(parameters,trial)
        cnn_rows.append(row)
        cnn_histories[trial]=history
    cnn_search=pd.DataFrame(cnn_rows).sort_values(['val_accuracy','val_loss'],ascending=[False,True],kind='stable')
    cnn_search.to_csv(TABLES/'cnn_tuning.csv',index=False)
    best_trial=int(cnn_search.iloc[0].trial)
    checkpoint=torch.load(MODELS/f'cnn_trial_{best_trial}.pt',map_location='cpu',weights_only=True)
    cnn_model=make_cnn(checkpoint['parameters']).to(DEVICE)
    cnn_model.load_state_dict(checkpoint['state_dict'])
    torch.save(checkpoint,MODELS/'cnn.pt')
    train_predicted,_=cnn_scores(cnn_model,X_train[diagnostic_indices])
    models['cnn']=cnn_model
    model_records['cnn']={'Model':'Convolutional Neural Network (CNN)',
        'parameters':checkpoint['parameters'],'validation_accuracy':float(cnn_search.iloc[0].val_accuracy),
        'training_diagnostic':accuracy_score(y_train[diagnostic_indices],train_predicted),
        'fit_seconds':float(cnn_search.iloc[0].fit_seconds),'search_seconds':float(cnn_search.fit_seconds.sum()),
        'model_bytes':(MODELS/'cnn.pt').stat().st_size,'best_epoch':int(checkpoint['epoch'])}
    cnn_comparison=pd.DataFrame({'Trial':cnn_search.trial,
        'Filters':[str(json.loads(p)['filters']) for p in cnn_search.parameters],
        'Dropout':[json.loads(p)['dropout'] for p in cnn_search.parameters],
        'Learning rate':[json.loads(p)['learning_rate'] for p in cnn_search.parameters],
        'Best epoch':cnn_search.best_epoch,'Epochs completed':cnn_search.epochs_completed,
        'Validation accuracy (%)':100*cnn_search.val_accuracy}).sort_values('Trial')
    display(cnn_comparison)
    print('Trainable parameters:',sum(p.numel() for p in cnn_model.parameters()))

    # Cnn curves
    history=cnn_histories[best_trial]
    fig,axes=plt.subplots(1,2,figsize=(11,3.5))
    axes[0].plot(history.epoch,history.train_loss,label='Training')
    axes[0].plot(history.epoch,history.val_loss,label='Validation')
    axes[0].set(xlabel='Epoch',ylabel='Cross-entropy loss')
    axes[1].plot(history.epoch,100*history.train_accuracy,label='Training')
    axes[1].plot(history.epoch,100*history.val_accuracy,label='Validation')
    axes[1].set(xlabel='Epoch',ylabel='Accuracy (%)')
    for ax in axes: ax.legend()
    save_figure('04_cnn_learning_curves.png')

    # Validation
    validation_summary=pd.DataFrame([{'Model':record['Model'],
        'Train Accuracy Diagnostic (%)':100*record['training_diagnostic'],
        'Val Accuracy (%)':100*record['validation_accuracy'],
        'Diagnostic Train Samples':len(diagnostic_indices)} for record in model_records.values()])
    validation_summary=validation_summary.sort_values('Val Accuracy (%)',ascending=False,kind='stable')
    validation_summary.to_csv(TABLES/'validation_summary.csv',index=False)
    selected_family=max(model_records,key=lambda key:model_records[key]['validation_accuracy'])
    (RESULTS/'frozen_selection_before_test.json').write_text(json.dumps({
        'selection_basis':'Validation accuracy','selected_family':selected_family,
        'classifiers':model_records},indent=2))
    display(validation_summary)

    # Test evaluation
    def evaluate_classifier(key,model):
        score_function=cnn_scores if key=='cnn' else classical_scores
        score_function(model,X_test[:32])
        start=time.perf_counter()
        predicted,scores=score_function(model,X_test)
        inference_seconds=time.perf_counter()-start
        indicator=(y_test[:,None]==np.arange(10)[None,:]).astype(int)
        record=model_records[key]
        metrics={'Model':record['Model'],'Representation':'B1: 784 binary contour pixels; no augmentation',
            'Val Accuracy (%)':100*record['validation_accuracy'],'Test Accuracy (%)':100*accuracy_score(y_test,predicted),
            'Macro F1':f1_score(y_test,predicted,labels=range(10),average='macro',zero_division=0),
            'Weighted F1':f1_score(y_test,predicted,labels=range(10),average='weighted',zero_division=0),
            'Micro F1':f1_score(y_test,predicted,labels=range(10),average='micro',zero_division=0),
            'Macro Precision':precision_score(y_test,predicted,labels=range(10),average='macro',zero_division=0),
            'Macro Recall':recall_score(y_test,predicted,labels=range(10),average='macro',zero_division=0),
            'ROC-AUC (Macro OVR)':roc_auc_score(indicator,scores,average='macro'),
            'Train Time (s)':record['fit_seconds'],'Inference Latency (ms/1k)':inference_seconds*1e6/len(y_test),
            'Model Size (MB)':record['model_bytes']/1024**2,'Training Samples':len(y_train),
            'Validation Samples':len(y_val),'Test Samples':len(y_test),
            'Selected Settings':json.dumps(record['parameters']),'Selected by Validation':key==selected_family,
            'Tuning Time (s)':record['search_seconds']}
        cm=confusion_matrix(y_test,predicted,labels=range(10))
        pd.DataFrame(cm,index=range(10),columns=range(10)).to_csv(TABLES/f'{key}_confusion_matrix.csv')
        report=classification_report(y_test,predicted,labels=range(10),target_names=[str(i) for i in range(10)],
            output_dict=True,zero_division=0)
        pd.DataFrame(report).T.to_csv(TABLES/f'{key}_per_digit_metrics.csv')
        np.savez_compressed(RESULTS/f'{key}_test_predictions.npz',true=y_test,predicted=predicted,scores=scores)
        return metrics,predicted,cm

    test_predictions,confusion_matrices={},{}
    classification_rows=[]
    for key,model in models.items():
        row,predicted,cm=evaluate_classifier(key,model)
        classification_rows.append(row)
        test_predictions[key]=predicted
        confusion_matrices[key]=cm
    classification_summary=pd.DataFrame(classification_rows)
    classification_summary.to_csv(TABLES/'classification_summary.csv',index=False)
    display(classification_summary[['Model','Val Accuracy (%)','Test Accuracy (%)','Macro Precision','Macro Recall','Macro F1','ROC-AUC (Macro OVR)']])

    # Classifier comparison
    fig,ax=plt.subplots(figsize=(8,3))
    values=classification_summary['Test Accuracy (%)'].to_numpy()
    ax.bar(['k-NN','Linear SVM','CNN'],values,color='#596b85')
    ax.set(ylabel='Test accuracy (%)',ylim=(0,105))
    for i,value in enumerate(values): ax.text(i,value+1,f'{value:.2f}%',ha='center')
    save_figure('11_final_classifier_comparison.png')

    # Confusion figures
    for key,cm in confusion_matrices.items():
        fig,ax=plt.subplots(figsize=(7,6))
        im=ax.imshow(cm,cmap='Purples')
        for actual in range(10):
            for predicted in range(10):
                ax.text(predicted,actual,str(cm[actual,predicted]),ha='center',va='center',fontsize=7,
                    color='white' if cm[actual,predicted]>cm.max()/2 else 'black')
        ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted digit',ylabel='Actual digit',title=model_records[key]['Model'])
        fig.colorbar(im,ax=ax)
        save_figure(f'10_{key}_test_confusion_matrix.png')

    # Per digit errors
    per_digit_comparison=pd.DataFrame({'Digit':range(10)})
    for key in models:
        report=pd.read_csv(TABLES/f'{key}_per_digit_metrics.csv',index_col=0)
        label={'knn':'k-NN','svm':'Linear SVM','cnn':'CNN'}[key]
        per_digit_comparison[f'{label} F1']=report.iloc[:10]['f1-score'].to_numpy()
    per_digit_comparison.to_csv(TABLES/'per_digit_f1_comparison.csv',index=False)
    display(per_digit_comparison)

    mistakes=np.flatnonzero(test_predictions[selected_family]!=y_test)[:12]
    fig,axes=plt.subplots(3,4,figsize=(8,6))
    for ax in axes.flat: ax.axis('off')
    for ax,index in zip(axes.flat,mistakes):
        ax.imshow(X_test[index].reshape(28,28),cmap='gray')
        ax.set_title(f'Actual {y_test[index]} / predicted {test_predictions[selected_family][index]}',fontsize=9)
    save_figure('12_selected_model_errors.png')

    # Computational cost
    cost_comparison=classification_summary[['Model','Train Time (s)','Tuning Time (s)',
        'Inference Latency (ms/1k)','Model Size (MB)']]
    display(cost_comparison)

    # Clustering pca
    rng=np.random.default_rng(SEED)
    cluster_indices=np.sort(rng.choice(len(X_train),size=min(3000,len(X_train)),replace=False))
    cluster_X=X_train[cluster_indices]
    n_components=min(50,cluster_X.shape[1],len(cluster_X)-1)
    pca=PCA(n_components=n_components,svd_solver='randomized',random_state=SEED)
    cluster_Z=pca.fit_transform(cluster_X)
    joblib.dump(pca,MODELS/'clustering_pca.joblib',compress=3)
    print('Clustering images:',len(cluster_Z))
    print('PCA components:',n_components)
    print(f'Explained variance: {100*pca.explained_variance_ratio_.sum():.2f}%')

    # Clustering fits
    K_VALUES=[8,10,12]
    start=time.perf_counter()
    ward_tree=linkage(cluster_Z,method='ward',metric='euclidean')
    ward_seconds=time.perf_counter()-start
    cluster_rows,assignments=[],{}
    for algorithm in ['K-means','Hierarchical (Ward)']:
        for k in K_VALUES:
            start=time.perf_counter()
            if algorithm=='K-means':
                labels=KMeans(n_clusters=k,n_init=10,max_iter=300,random_state=SEED).fit_predict(cluster_Z)
                fit_seconds=time.perf_counter()-start
            else:
                labels=cut_tree(ward_tree,n_clusters=[k]).ravel().astype(int)
                fit_seconds=ward_seconds+time.perf_counter()-start
            assignments[(algorithm,k)]=labels
            cluster_rows.append({'Algorithm':algorithm,'Clusters':len(np.unique(labels)),'Requested K':k,
                'Silhouette Score':silhouette_score(cluster_Z,labels,sample_size=min(2000,len(cluster_Z)),random_state=SEED),
                'Davies-Bouldin Index':davies_bouldin_score(cluster_Z,labels),
                'Calinski-Harabasz Index':calinski_harabasz_score(cluster_Z,labels),
                'Fit Time (s)':fit_seconds,'Clustering Samples':len(cluster_Z),'PCA Components':n_components})

    internal_results=pd.DataFrame(cluster_rows)
    selected_cluster_rows=internal_results.loc[internal_results.groupby('Algorithm')['Silhouette Score'].idxmax()]
    selected_k=dict(zip(selected_cluster_rows.Algorithm,selected_cluster_rows['Requested K'].astype(int)))

    # Digit labels are used only after assignments and internal selections are fixed.
    cluster_digits=y_train[cluster_indices]
    for row in cluster_rows:
        labels=assignments[(row['Algorithm'],row['Requested K'])]
        row.update({'Adjusted Rand Index (ARI)':adjusted_rand_score(cluster_digits,labels),
            'Normalized Mutual Info (NMI)':normalized_mutual_info_score(cluster_digits,labels),
            'Homogeneity':homogeneity_score(cluster_digits,labels),
            'Completeness':completeness_score(cluster_digits,labels),'V-Measure':v_measure_score(cluster_digits,labels),
            'Selected by silhouette':row['Requested K']==selected_k[row['Algorithm']]})
    clustering_sweep=pd.DataFrame(cluster_rows)
    clustering_sweep.to_csv(TABLES/'clustering_k_sweep.csv',index=False)
    cluster_columns=['Algorithm','Clusters','Silhouette Score','Davies-Bouldin Index','Calinski-Harabasz Index',
        'Adjusted Rand Index (ARI)','Normalized Mutual Info (NMI)','Homogeneity','Completeness','V-Measure','Fit Time (s)']
    clustering_summary=clustering_sweep[clustering_sweep['Selected by silhouette']].copy()
    clustering_summary=clustering_summary[cluster_columns+[c for c in clustering_summary if c not in cluster_columns]]
    clustering_summary.to_csv(TABLES/'clustering_metrics.csv',index=False)
    display(clustering_sweep[['Algorithm','Clusters','Silhouette Score','Adjusted Rand Index (ARI)',
        'Normalized Mutual Info (NMI)','Selected by silhouette']])

    # Clustering selection
    fig,ax=plt.subplots(figsize=(7,3))
    for algorithm in clustering_sweep.Algorithm.unique():
        part=clustering_sweep[clustering_sweep.Algorithm==algorithm]
        ax.plot(part['Requested K'],part['Silhouette Score'],'o-',label=algorithm)
    ax.set(xlabel='Number of clusters',ylabel='Silhouette score')
    ax.legend()
    save_figure('09_clustering_k_comparison.png')
    display(clustering_summary[['Algorithm','Clusters','Silhouette Score','Adjusted Rand Index (ARI)',
        'Normalized Mutual Info (NMI)','Fit Time (s)']])

    # Contingency figures
    for algorithm,prefix in [('K-means','kmeans'),('Hierarchical (Ward)','hierarchical')]:
        for k in sorted({10,selected_k[algorithm]}):
            labels=assignments[(algorithm,k)]
            counts=pd.crosstab(pd.Series(cluster_digits,name='Actual digit'),pd.Series(labels,name='Cluster ID'))
            counts=counts.reindex(index=range(10),columns=range(k),fill_value=0)
            counts.to_csv(TABLES/f'{prefix}_K{k}_digit_distribution.csv')
            fig,ax=plt.subplots(figsize=(9,4))
            im=ax.imshow(counts.to_numpy(),cmap='Purples',aspect='auto')
            for digit in range(10):
                for cluster in range(k):
                    ax.text(cluster,digit,str(counts.iloc[digit,cluster]),ha='center',va='center',fontsize=7)
            ax.set(xticks=range(k),yticks=range(10),xlabel='Cluster ID',ylabel='Actual digit',title=f'{algorithm}: K={k}')
            fig.colorbar(im,ax=ax,label='Images')
            save_figure(f'05_{prefix}_K{k}_contingency.png')

    # Cluster visualisation
    for algorithm,prefix in [('K-means','kmeans'),('Hierarchical (Ward)','hierarchical')]:
        labels=assignments[(algorithm,selected_k[algorithm])]
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].scatter(cluster_Z[:,0],cluster_Z[:,1],c=labels,cmap='tab20',s=5,alpha=.6)
        axes[0].set_title(f'{algorithm}: cluster IDs')
        axes[1].scatter(cluster_Z[:,0],cluster_Z[:,1],c=cluster_digits,cmap='tab10',s=5,alpha=.6)
        axes[1].set_title('True digits after fitting')
        for ax in axes: ax.set(xlabel='PCA component 1',ylabel='PCA component 2')
        save_figure(f'06_{prefix}_projection.png')

        k=selected_k[algorithm]
        fig,axes=plt.subplots(k,4,figsize=(7,1.5*k),squeeze=False)
        for cluster in range(k):
            members=np.flatnonzero(labels==cluster)[:4]
            for j in range(4):
                axes[cluster,j].axis('off')
                if j<len(members):
                    member=members[j]
                    axes[cluster,j].imshow(cluster_X[member].reshape(28,28),cmap='gray')
                    axes[cluster,j].set_title(f'Cluster {cluster}; digit {cluster_digits[member]}',fontsize=8)
        save_figure(f'07_{prefix}_representative_images.png')

    fig,ax=plt.subplots(figsize=(10,4))
    dendrogram(ward_tree,truncate_mode='lastp',p=20,show_leaf_counts=True,ax=ax)
    ax.set(xlabel='Truncated groups; parentheses give image counts',ylabel='Merge dissimilarity')
    save_figure('08_hierarchical_dendrogram.png')

    # Reproducibility
    import importlib.metadata
    import platform
    runtime={'Python':platform.python_version()}
    for package in ['numpy','pandas','scipy','scikit-learn','Pillow','torch']:
        runtime[package]=importlib.metadata.version(package)
    experiment_metadata={'seed':SEED,'reference_commit':REFERENCE_COMMIT,
        'dataset_split':[len(y_train),len(y_val),len(y_test)],
        'representation':'784 binary contour pixels','augmentation':False,
        'classical_tuning_training_images':len(tuning_indices),'batch_size':BATCH_SIZE,
        'cnn_max_epochs':MAX_EPOCHS,'cnn_patience':PATIENCE,'CNN_search':CNN_CONFIGS,
        'clustering_samples':len(cluster_Z),'PCA_components':n_components,
        'PCA_explained_variance':float(pca.explained_variance_ratio_.sum()),
        'selected_by_validation':selected_family,'selected_cluster_counts':selected_k,
        'device':str(DEVICE),'versions':runtime,
        'raw_data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_paths}}
    (RESULTS/'experiment_metadata.json').write_text(json.dumps(experiment_metadata,indent=2))
    display(pd.DataFrame({'Package':runtime.keys(),'Version':runtime.values()}))


if __name__ == "__main__":
    main()
