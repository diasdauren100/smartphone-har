# Smartphone HAR — Адам әрекетін тану

10-тақырып | БӨЖ 13 | (а) нұсқа

## Мақсаты
UCI HAR деректеріндегі 128×9 инерциялық сигнал бойынша 6 әрекетті жіктеу: жүру, баспалдақпен көтерілу, түсу, отыру, тұру, жату. 1D-CNN, LSTM, CNN-LSTM және Random Forest (561 белгі) салыстырылады.

## Google Colab
1. [Google Colab](https://colab.research.google.com/) ашыңыз.
2. File → Upload notebook → `smartphone_har.ipynb`.
3. Runtime → Change runtime type → T4 GPU (қолжетімді болса).
4. Runtime → Run all. Деректер UCI-ден жүктеледі. Соңғы ұяшық `har_results.zip` жүктейді.
5. Жүктелген архивті ашып, `outputs/` бумасындағы нақты метрикалар мен графиктерді GitHub-қа қосыңыз. Ноутбукты нәтижелерімен File → Download → Download .ipynb арқылы сақтаңыз.

## Жоба құрылымы
- `smartphone_har.ipynb` — негізгі Colab notebook, 13 бөлім.
- `train.py` — сол оқу pipeline-ының Python нұсқасы.
- `predict.py` — сақталған модельден бір терезеге болжам.
- `requirements.txt` — тәуелділіктер.
- `docs/defense.md` — қорғауға арналған сұрақтар мен түсіндірмелер.
- `outputs/` — оқыту барысында автоматты жасалатын нәтижелер (бастапқыда бос).

## Жергілікті іске қосу
Python 3.10–3.12 (TensorFlow үйлесімді нұсқасын қолданыңыз):
```bash
pip install -r requirements.txt
python train.py
python predict.py --model outputs/best_model.keras --window outputs/sample_window.npy
```

## Бағалау
Адамдар бойынша бөлу: ресми train/test және GroupShuffleSplit validation. Үздік архитектура validation macro F1 бойынша таңдалады. Test accuracy, macro F1, параметр саны және fit уақыты сақталады. Мақсат ≥90%, нәтижеге кепілдік берілмейді; нақты метрикалар тек код орындалған соң шығады.

## Бонус
TFLite экспорт және бір тереземен тексеру; қажет болса Select TF Ops. 3-fold GroupKFold қосымша іске қосылады (`RUN_GROUP_KFOLD=True`).

## Дереккөз
Anguita, D. et al. (2013). Human Activity Recognition Using Smartphones. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K

Деректер репозиторийге салынбайды; ресми сайттан автоматты жүктеледі. Бұл пакетте оқытылған модельдер немесе жасанды метрикалар жоқ.
