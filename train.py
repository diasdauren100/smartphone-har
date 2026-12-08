# -*- coding: utf-8 -*-
# Notebook нұсқасымен бірдей оқу pipeline.
import os, time, json, shutil, zipfile, urllib.request, gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from IPython.display import display
import joblib

SEED = 42
EPOCHS = 60
BATCH = 64
RUN_GROUP_KFOLD = False  # Бонус: True болса, 3 fold қосымша оқытылады
RUN_TFLITE = True
keras.utils.set_random_seed(SEED)
OUT = Path('outputs'); OUT.mkdir(exist_ok=True)
DATA = Path('data'); DATA.mkdir(exist_ok=True)
CLASSES = ['Жүру', 'Баспалдақпен көтерілу', 'Баспалдақпен түсу', 'Отыру', 'Тұру', 'Жату']
CHANNELS = [f'{kind}_{axis}' for kind in ['total_acc','body_acc','body_gyro'] for axis in 'xyz']
print('TensorFlow:', tf.__version__, '| GPU:', tf.config.list_physical_devices('GPU'))

def locate_dataset():
    for f in DATA.rglob('subject_train.txt'):
        root = f.parent.parent
        if (root/'train'/'Inertial Signals').is_dir():
            return root
    return None

root = locate_dataset()
if root is None:
    urls = [
        'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip']
    errors = []
    for url in urls:
        try:
            archive = DATA/'uci_har.zip'
            urllib.request.urlretrieve(url, archive)
            with zipfile.ZipFile(archive) as z:
                z.extractall(DATA)
            for inner in list(DATA.rglob('*.zip')):
                if inner != archive:
                    with zipfile.ZipFile(inner) as z:
                        z.extractall(inner.parent)
            root = locate_dataset()
            if root is not None: break
        except Exception as e:
            errors.append(str(e))
    if root is None: raise RuntimeError('UCI жүктелмеді: ' + str(errors))

def load_split(split):
    folder = root/split
    signals = [np.loadtxt(folder/'Inertial Signals'/f'{c}_{split}.txt', dtype=np.float32) for c in CHANNELS]
    X = np.stack(signals, axis=-1)
    y = np.loadtxt(folder/f'y_{split}.txt', dtype=int) - 1
    subjects = np.loadtxt(folder/f'subject_{split}.txt', dtype=int)
    features = np.loadtxt(folder/f'X_{split}.txt', dtype=np.float32)
    return X, y, subjects, features

X, y, groups, F = load_split('train')
X_test, y_test, groups_test, F_test = load_split('test')
assert X.shape == (7352,128,9) and X_test.shape == (2947,128,9)
assert F.shape == (7352,561) and F_test.shape == (2947,561)
assert not set(groups) & set(groups_test)
print('Train:', X.shape, 'Test:', X_test.shape)
print('Train subjects:', sorted(set(groups)), 'Test subjects:', sorted(set(groups_test)))

def save_show(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=160, bbox_inches='tight')
    plt.show()
    plt.close(fig)

fig, axes = plt.subplots(6, 3, figsize=(15, 15), sharex=True)
t = np.arange(128)/50
for label in range(6):
    sample = X[np.flatnonzero(y == label)[0]]
    for j, group in enumerate(['Total acceleration','Body acceleration','Gyroscope']):
        ax = axes[label,j]
        for k, axis in enumerate('XYZ'):
            ax.plot(t, sample[:,j*3+k], label=axis)
        ax.set_title(f'{CLASSES[label]} — {group}', fontsize=10)
        ax.set_ylabel('rad/s' if j == 2 else 'g')
        ax.legend(fontsize=7)
        ax.set_xlabel('Уақыт, с')
save_show(fig, '01_signal_examples.png')
counts = pd.DataFrame({'Train':np.bincount(y,minlength=6), 'Test':np.bincount(y_test,minlength=6)}, index=CLASSES)
display(counts)
counts.to_csv(OUT/'class_distribution.csv')
ax = counts.plot.bar(figsize=(10,5), rot=20)
ax.set_ylabel('Терезе саны'); ax.set_title('Кластар үлестірімі')
save_show(ax.figure, '02_class_distribution.png')

splitter = GroupShuffleSplit(n_splits=1, test_size=0.24, random_state=SEED)
tr, va = next(splitter.split(X,y,groups))
assert not set(groups[tr]) & set(groups[va])
assert not set(groups[tr]) & set(groups_test)
assert not set(groups[va]) & set(groups_test)
assert set(y[tr]) == set(y[va]) == set(range(6))
for name, idx in [('Train',tr),('Validation',va)]:
    print(name, len(idx), 'windows:', sorted(set(groups[idx])))
print('Test',len(y_test),'windows:', sorted(set(groups_test)))
(OUT/'subject_split.json').write_text(json.dumps({'train':sorted(map(int,set(groups[tr]))),'validation':sorted(map(int,set(groups[va]))),'test':sorted(map(int,set(groups_test)))}, indent=2))

def build_model(kind, train_data):
    norm = layers.Normalization(axis=-1)
    norm.adapt(train_data)
    inp = keras.Input(shape=train_data.shape[1:], name='signals')
    z = norm(inp)
    if kind == '1D-CNN':
        for filters, kernel in [(64,7),(128,5),(128,3)]:
            z = layers.Conv1D(filters,kernel,padding='same',use_bias=False)(z)
            z = layers.BatchNormalization()(z)
            z = layers.Activation('relu')(z)
            z = layers.MaxPooling1D(2)(z)
        z = layers.Flatten()(z)
    elif kind == 'LSTM':
        z = layers.LSTM(96,return_sequences=True)(z)
        z = layers.Dropout(0.2)(z)
        z = layers.LSTM(64)(z)
    elif kind == 'CNN-LSTM':
        for filters,kernel in [(64,7),(128,5)]:
            z = layers.Conv1D(filters,kernel,padding='same',use_bias=False)(z)
            z = layers.BatchNormalization()(z)
            z = layers.Activation('relu')(z)
            z = layers.MaxPooling1D(2)(z)
        z = layers.LSTM(96)(z)
    else:
        raise ValueError(kind)
    z = layers.Dense(128,activation='relu')(z)
    z = layers.Dropout(0.35)(z)
    out = layers.Dense(6,activation='softmax')(z)
    model = keras.Model(inp,out,name=kind.replace('-','_'))
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

results = []
histories = {}
models = {}
val_scores = {}

def fit_model(kind, Xtr, ytr, Xva, yva, name, epochs=EPOCHS):
    keras.utils.set_random_seed(SEED)
    model = build_model(kind, Xtr)
    callbacks = [keras.callbacks.EarlyStopping(monitor='val_loss',patience=12,restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=5,min_lr=1e-5)]
    start = time.perf_counter()
    hist = model.fit(Xtr,ytr,validation_data=(Xva,yva),epochs=epochs,batch_size=BATCH,callbacks=callbacks,verbose=2)
    elapsed = time.perf_counter()-start
    pred = model.predict(Xva,verbose=0).argmax(axis=1)
    score = f1_score(yva,pred,average='macro',labels=np.arange(6),zero_division=0)
    print(name,'Validation macro F1:',round(score,4),'Training seconds:',round(elapsed,2))
    return model, hist.history, elapsed, score

kinds = ['1D-CNN','LSTM','CNN-LSTM']
train_times = {}
for kind in kinds:
    model, history, elapsed, score = fit_model(kind,X[tr],y[tr],X[va],y[va],kind)
    models[kind] = model
    histories[kind] = history
    train_times[kind] = elapsed
    val_scores[kind] = score
    model.save(OUT/f'{kind}.keras')
    pd.DataFrame(history).to_csv(OUT/f'{kind}_history.csv',index=False)
# Модельді test-ке қарамай таңдау
best_name = max(val_scores,key=val_scores.get)
best_model = models[best_name]
print('Validation бойынша таңдалған модель:',best_name)

fig, axes = plt.subplots(1,2,figsize=(13,4))
for name,h in histories.items():
    e = np.arange(1,len(h['loss'])+1)
    for ax, metric in zip(axes,['accuracy','loss']):
        ax.plot(e,h[metric],label=f'{name} train')
        ax.plot(e,h['val_'+metric],'--',label=f'{name} val')
        ax.set_xlabel('Epoch'); ax.set_title(metric); ax.legend(fontsize=8)
save_show(fig,'03_training_curves.png')

def add_result(name, model, xt, elapsed, val_f1, group):
    pred = model.predict(xt,verbose=0).argmax(axis=1)
    results.append({'model':name,'group':group,'accuracy':accuracy_score(y_test,pred),
                    'macro_f1':f1_score(y_test,pred,average='macro',labels=np.arange(6),zero_division=0),
                    'parameters':model.count_params(),'train_seconds':elapsed,'val_macro_f1':val_f1})
    return pred

predictions = {kind:add_result(kind,models[kind],X_test,train_times[kind],val_scores[kind],'architecture') for kind in kinds}

rf = RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=-1,class_weight='balanced_subsample')
start=time.perf_counter(); rf.fit(F[tr],y[tr]); rf_time=time.perf_counter()-start
rf_val = f1_score(y[va],rf.predict(F[va]),average='macro',labels=np.arange(6),zero_division=0)
rf_pred = rf.predict(F_test)
results.append({'model':'Random Forest (561)','group':'baseline','accuracy':accuracy_score(y_test,rf_pred),
                'macro_f1':f1_score(y_test,rf_pred,average='macro',labels=np.arange(6),zero_division=0),
                'parameters':None,'train_seconds':rf_time,'val_macro_f1':rf_val})
print('RF tree nodes:',sum(t.tree_.node_count for t in rf.estimators_))
joblib.dump(rf,OUT/'random_forest.joblib',compress=3)
display(pd.DataFrame(results).round(4))

all_preds = {**predictions,'Random Forest (561)':rf_pred}
fig,axes=plt.subplots(2,2,figsize=(16,12))
for ax,(name,pred) in zip(axes.flat,all_preds.items()):
    cm=confusion_matrix(y_test,pred,labels=np.arange(6))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=ax,xticklabels=CLASSES,yticklabels=CLASSES)
    ax.set_title(name); ax.set_xlabel('Болжам'); ax.set_ylabel('Нақты класс')
    ax.tick_params(axis='x',rotation=35)
    ax.tick_params(axis='y',rotation=0)
save_show(fig,'04_confusion_matrices.png')
best_pred=predictions[best_name]
cm=confusion_matrix(y_test,best_pred,labels=np.arange(6))
fig,ax=plt.subplots(figsize=(9,7))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASSES,yticklabels=CLASSES,ax=ax)
ax.set_title(f'Confusion matrix: {best_name}'); ax.set_xlabel('Болжам'); ax.set_ylabel('Нақты класс')
ax.tick_params(axis='x',rotation=30); ax.tick_params(axis='y',rotation=0)
save_show(fig,'05_best_confusion_matrix.png')
report=classification_report(y_test,best_pred,labels=np.arange(6),target_names=CLASSES,zero_division=0,output_dict=True)
display(pd.DataFrame(report).T.round(4))
pd.DataFrame(report).T.to_csv(OUT/'classification_report.csv')
print('Отыру → тұру:',cm[3,4], '| Тұру → отыру:',cm[4,3])

for name, subset in [('Accelerometer (6)',slice(0,6)),('Gyroscope (3)',slice(6,9))]:
    m,h,elapsed,score=fit_model(best_name,X[tr,:,subset],y[tr],X[va,:,subset],y[va],name)
    add_result(name,m,X_test[:,:,subset],elapsed,score,'ablation')
    m.save(OUT/('accelerometer.keras' if name.startswith('Accelerometer') else 'gyroscope.keras'))
    del m
    gc.collect()
metrics=pd.DataFrame(results)
metrics.to_csv(OUT/'metrics.csv',index=False)
display(metrics.round(4))
fig,ax=plt.subplots(figsize=(12,5))
metrics.set_index('model')[['accuracy','macro_f1']].plot.bar(ax=ax,rot=20)
ax.set_ylim(0,1.05); ax.axhline(0.9,linestyle='--',color='gray',label='Target 90%'); ax.legend()
ax.set_title('Модельдердің test нәтижелері')
save_show(fig,'06_model_comparison.png')
abl=metrics[(metrics.model==best_name)|(metrics.group=='ablation')].copy()
abl.loc[abl.model==best_name,'model']='All channels (9)'
fig,ax=plt.subplots(figsize=(8,4))
abl.set_index('model')[['accuracy','macro_f1']].plot.bar(ax=ax,rot=15)
ax.set_ylim(0,1.05); ax.set_title(f'Каналдардың әсері: {best_name}')
save_show(fig,'07_channel_ablation.png')

best_model.save(OUT/'best_model.keras')
meta={'model':best_name,'input_shape':[128,9],'channel_names':CHANNELS,'labels':CLASSES,'sample_rate_hz':50}
(OUT/'model_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
reloaded=keras.models.load_model(OUT/'best_model.keras')

def predict_activity(window):
    window=np.asarray(window,dtype=np.float32)
    if window.shape != (128,9): raise ValueError('Кіріс пішіні (128,9) болуы керек')
    if not np.isfinite(window).all(): raise ValueError('Кіріс NaN немесе Inf қамтиды')
    prob=reloaded.predict(window[None,...],verbose=0)[0]
    i=int(np.argmax(prob))
    return {'class_id':i+1,'activity':CLASSES[i],'confidence':float(prob[i])}

sample_id=0
prediction=predict_activity(X_test[sample_id])
print('Нақты:',CLASSES[y_test[sample_id]])
print('Болжам:',prediction)
np.save(OUT/'sample_window.npy',X_test[sample_id])
assert np.allclose(best_model(X_test[:2],training=False).numpy(),reloaded(X_test[:2],training=False).numpy(),atol=1e-5)

if RUN_TFLITE:
    @tf.function(input_signature=[tf.TensorSpec([1,128,9],tf.float32)])
    def serving(x):
        return reloaded(x,training=False)
    try:
        converter=tf.lite.TFLiteConverter.from_concrete_functions([serving.get_concrete_function()],reloaded)
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
        try:
            blob=converter.convert(); mode='builtins'
        except Exception:
            converter=tf.lite.TFLiteConverter.from_concrete_functions([serving.get_concrete_function()],reloaded)
            converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS,tf.lite.OpsSet.SELECT_TF_OPS]
            converter._experimental_lower_tensor_list_ops=False
            blob=converter.convert(); mode='Select TF Ops'
        interpreter=tf.lite.Interpreter(model_content=blob)
        interpreter.allocate_tensors()
        inp=interpreter.get_input_details()[0]; out=interpreter.get_output_details()[0]
        interpreter.set_tensor(inp['index'],X_test[:1].astype(inp['dtype']))
        interpreter.invoke()
        probs=interpreter.get_tensor(out['index'])[0]
        reference=reloaded(X_test[:1],training=False).numpy()[0]
        delta=float(np.max(np.abs(probs-reference)))
        np.testing.assert_allclose(probs,reference,atol=1e-3,rtol=1e-3)
        (OUT/'best_model.tflite').write_bytes(blob)
        (OUT/'tflite_info.json').write_text(json.dumps({'mode':mode,'max_abs_difference':delta}))
        print('TFLite:',mode,'| Prediction:',CLASSES[int(probs.argmax())],'| max difference:',delta)
    except Exception as e:
        print('Бонус экспорт/тексеру аяқталмады:',e)

if RUN_GROUP_KFOLD:
    cv=[]
    for i,(a,b) in enumerate(GroupKFold(n_splits=3).split(X,y,groups),1):
        assert not set(groups[a]) & set(groups[b])
        m,h,elapsed,score=fit_model(best_name,X[a],y[a],X[b],y[b],f'Fold {i}',epochs=30)
        pr=m.predict(X[b],verbose=0).argmax(axis=1)
        cv.append({'fold':i,'accuracy':accuracy_score(y[b],pr),'macro_f1':score,'train_seconds':elapsed})
        del m
        gc.collect()
    cv_df=pd.DataFrame(cv); display(cv_df)
    print(cv_df[['accuracy','macro_f1']].agg(['mean','std']))
    cv_df.to_csv(OUT/'group_kfold.csv',index=False)
else:
    print('GroupKFold өшірулі (қосымша бонус).')

selected=metrics.loc[metrics.model==best_name].iloc[0]
raw_top=metrics.loc[metrics.group=='architecture'].sort_values('accuracy',ascending=False).iloc[0]
baseline=metrics.loc[metrics.group=='baseline'].iloc[0]
acc=metrics.loc[metrics.model=='Accelerometer (6)'].iloc[0]
gyro=metrics.loc[metrics.model=='Gyroscope (3)'].iloc[0]
status='орындалды' if raw_top.accuracy>=0.90 else 'орындалмады'
selected_status='орындалды' if selected.accuracy>=0.90 else 'орындалмады'
cols=['model','accuracy','macro_f1','parameters','train_seconds','val_macro_f1']
lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
for _,r in metrics.iterrows():
    lines.append(f"| {r.model} | {r.accuracy:.4f} | {r.macro_f1:.4f} | {int(r.parameters) if pd.notna(r.parameters) else '—'} | {r.train_seconds:.2f} | {r.val_macro_f1:.4f} |")
table='\n'.join(lines)
summary=f"""# Қорытынды есеп — Smartphone HAR

## Мақсат және әдіс
UCI HAR, 30 адам, 6 әрекет, 9 канал × 128 қадам. Адамдар бойынша бөліну ақпараттың ағып кетуін шектейді. Train/validation/test: {len(tr)}/{len(va)}/{len(y_test)} терезе. Нормализация train-нан есептелді; архитектура validation macro F1 бойынша таңдалды.

## Нәтижелер
{table}

- Validation бойынша таңдалған модель: **{best_name}**. Test accuracy: {selected.accuracy:.2%}, macro F1: {selected.macro_f1:.4f}; таңдалған модель үшін 90% мақсат {selected_status}.
- Үш архитектураның test-тегі ең үлкен accuracy: **{raw_top.model} — {raw_top.accuracy:.2%}**. Тапсырмадағы мақсат {status}. Бұл post-hoc салыстыру, модель таңдау ережесі емес.
- Random Forest baseline: {baseline.accuracy:.2%}; таңдалған модельден айырмасы (DL − RF): {(selected.accuracy-baseline.accuracy)*100:+.2f} пайыздық пункт.
- Отыру → тұру: {cm[3,4]}, тұру → отыру: {cm[4,3]}. Статикалық әрекеттерде қозғалыс аз, телефон бұрышы мен ауырлық бағыты ұқсас болуы мүмкін.
- 6 акселерометр: {acc.accuracy:.2%}; 3 гироскоп: {gyro.accuracy:.2%}; 9 канал: {selected.accuracy:.2%}. Канал әсерін осы нақты нәтижелер көрсетеді.

## Қорытынды
Модель белгісіз адамдарға арналған test жиынында бағаланды. Телефон орналасуы мен қолданушы ерекшеліктері қателікке ықпал етуі мүмкін. Нақты мобильді қолданба үшін бірдей сигнал өңдеу, қосымша деректер және құрылғыда тексеру қажет.

## Дереккөз
Anguita et al. (2013), Human Activity Recognition Using Smartphones, UCI, DOI: 10.24432/C54S4K.
"""
(OUT/'final_report.md').write_text(summary,encoding='utf-8')
print(summary)
archive=shutil.make_archive('har_results','zip',root_dir=OUT.parent,base_dir=OUT.name)
print('Архив:',archive)
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    pass
