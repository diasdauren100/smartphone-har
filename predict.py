import argparse, json
from pathlib import Path
import numpy as np
from tensorflow import keras

def predict_activity(model_path, window, labels):
    model = keras.models.load_model(model_path)
    window = np.asarray(window, dtype=np.float32)
    if window.shape != (128, 9) or not np.isfinite(window).all():
        raise ValueError('Expected a finite (128, 9) window')
    probs = model.predict(window[None, ...], verbose=0)[0]
    i = int(probs.argmax())
    return {'class_id': i+1, 'activity': labels[i], 'confidence': float(probs[i])}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='outputs/best_model.keras')
    parser.add_argument('--window', default='outputs/sample_window.npy')
    args = parser.parse_args()
    meta = json.loads((Path(args.model).parent/'model_metadata.json').read_text(encoding='utf-8'))
    print(json.dumps(predict_activity(args.model, np.load(args.window, allow_pickle=False), meta['labels']), ensure_ascii=False, indent=2))
