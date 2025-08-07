import librosa
import numpy as np
import os

features = []
labels = []



for label, folder in enumerate(['data/real', 'data/fake']):
    total_files = sum([len(files) for r, d, files in os.walk(folder)])
    processed_files = 0
    file_count = 0
    for filename in os.listdir(folder):
        if file_count >= 100: #limiting to 100 files per class for now
            break
        if not filename.endswith('.wav'): # limiting myself to wav files for now
            continue
        y, sr = librosa.load(f"{folder}/{filename}", sr=16000, mono=True)
        #trimming to get rid of low noise
        y_trim, _ = librosa.effects.trim(y, top_db=20)

        #crop to have similar training data
        target_length = 2 * sr
        if len(y_trim) > target_length:
            y_processed = y_trim[:target_length] #cropping to 2secs
        else:
            y_processed = np.pad(y_trim, (0, max(0,target_length - len(y_trim)))) ##adding silent padding

        mfcc = librosa.feature.mfcc(y=y_processed, sr=sr, n_mfcc=20, hop_length=160)
        features.append(mfcc)
        labels.append(label)
        processed_files += 1
        file_count += 1
        print(f"\rProcessed {processed_files}/{min(total_files, 100)} files ({processed_files/min(total_files, 100):.1%})", end='', flush=True) #progress

np.save('processed/features.npy', np.array(features))
np.save('processed/labels.npy', np.array(labels))