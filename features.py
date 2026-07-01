import os
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import find_peaks


# CONSTANTS

SAMPLE_RATE = 8000

# Minimum acceptable duration for the audio segment after trimming
TRIM_MIN_DURATION = 0.5

# Parameters for silence detection and trimming
SILENCE_THRESHOLD = -35      # Threshold in dB relative to the peak to consider silence.
MIN_SILENCE_DURATION = 0.1   # Minimum duration in seconds to register a pause.
SILENCE_BUFFER = 0.05        # Safety margin (seconds) before and after the sounding segment.

# Number of formants to estimate with the Burg (LPC) algorithm
N_FORMANTS = 5

# Minimum distance between syllables in rhythm tasks (PA, TA, KA).
# 0.08 s corresponds to a physical upper bound of ~12.5 syllables per second.
DDK_MIN_DIST_S = 0.08

# Prominence in dB required for an intensity peak to be counted as a syllable.
DDK_PROMINENCE = 3.0

# File names required by the interface and the demo.
REQUIRED_FILES = [
    'A.WAV', 'E.WAV', 'I.WAV', 'O.WAV', 'U.WAV',
    'PA.WAV', 'TA.WAV', 'KA.WAV'
]

# Patterns to flexibly map the uploaded files.
NAME_PATTERNS = {
    'A.WAV': ['PHONATIONA', '_A.WAV'],
    'E.WAV': ['PHONATIONE', '_E.WAV'],
    'I.WAV': ['PHONATIONI', '_I.WAV'],
    'O.WAV': ['PHONATIONO', '_O.WAV'],
    'U.WAV': ['PHONATIONU', '_U.WAV'],
    'PA.WAV': ['RHYTHMPA', '_PA.WAV'],
    'TA.WAV': ['RHYTHMTA', '_TA.WAV'],
    'KA.WAV': ['RHYTHMKA', '_KA.WAV'],
}


# PREPROCESSING: SILENCE TRIMMING

def trim_silences(sound, silence_threshold=SILENCE_THRESHOLD,
                         min_silence_duration=MIN_SILENCE_DURATION,
                         buffer=SILENCE_BUFFER):
    """
    Removes leading and trailing silence from the audio using the Praat engine.

    Pipeline:
      1. Converts to mono if the signal is stereo.
      2. Applies a Hann band-pass filter (80 Hz to 100 Hz transition) to remove low-frequency mechanical noise
      before detecting silences.
      3. Builds a TextGrid of "silent" and "sounding" zones.
      4. Extracts the portion from the start of the first "sounding" interval to the end of the last one.
    """
    try:
        # Convert to mono
        if call(sound, "Get number of channels") > 1:
            sound = call(sound, "Convert to mono")

        # Filtered signal used only to detect boundaries
        sound_det = call(sound, "Filter (pass Hann band)", 80, 0, 100)

        # Generate silence/sound intervals
        textgrid = call(sound_det, "To TextGrid (silences)", 75, 0, silence_threshold, min_silence_duration, 0.1, "silent", "sounding")

        num_intervals = call(textgrid, "Get number of intervals", 1)
        sounding = []
        for i in range(1, num_intervals + 1):
            label = call(textgrid, "Get label of interval", 1, i)
            if label == "sounding":
                sounding.append(i)

        if sounding:
            # Start and end of the sounding segment
            t0 = call(textgrid, "Get start time of interval", 1, sounding[0])
            t1 = call(textgrid, "Get end time of interval", 1, sounding[-1])

            # Margins
            t0 = max(0, t0 - buffer)
            t1 = min(sound.get_total_duration(), t1 + buffer)

            return call(sound, "Extract part", t0, t1, "rectangular", 1, "no")
    except Exception:
        # If preprocessing fails, return the original sound
        pass
    return sound


# SUSTAINED VOWEL EXTRACTION

def process_vowel(sound, sex):
    # Adjust search ranges by sex
    if sex == 'male':
        f0_min, f0_max = 50.0, 450.0
        f_max_form = 3500
    else:
        f0_min, f0_max = 75.0, 650.0
        f_max_form = 3800

    feats = {}

    # 1. Estimate the fundamental frequency (pitch) contour
    pitch = call(sound, "To Pitch", 0.0, f0_min, f0_max)

    # Descriptive statistics of intonation and mean pitch
    feats['F0Mean_Hz'] = call(pitch, "Get mean", 0, 0, "Hertz")
    feats['F0Std_Hz'] = call(pitch, "Get standard deviation", 0, 0, "Hertz")  # Pitch variability

    # Quartiles for robustness against possible octave errors in tracking
    q25 = call(pitch, "Get quantile", 0.0, 0.0, 0.25, 'Hertz')
    q50 = call(pitch, "Get quantile", 0.0, 0.0, 0.50, 'Hertz')  # F0 median
    q75 = call(pitch, "Get quantile", 0.0, 0.0, 0.75, 'Hertz')
    feats['F0Quantile_25_Hz'] = q25
    feats['F0Quantile_50_Hz'] = q50
    feats['F0Quantile_75_Hz'] = q75
    feats['F0IQR_Hz'] = (q75 or 0) - (q25 or 0)

    fmin = call(pitch, "Get minimum", 0.0, 0.0, "Hertz", "Parabolic")
    fmax = call(pitch, "Get maximum", 0.0, 0.0, "Hertz", "Parabolic")

    fmin_valid = (fmin is not None) and not np.isnan(fmin)
    fmax_valid = (fmax is not None) and not np.isnan(fmax)

    if fmin_valid and fmax_valid:
        feats['F0Range_Hz'] = fmax - fmin
    else:
        feats['F0Range_Hz'] = np.nan

    # Period and amplitude perturbations
    # "PointProcess" (glottal pulse marks)
    pp = call(pitch, "To PointProcess")
    feats['Jitter_local_%'] = call(pp, "Get jitter (local)", 0.0, 0.0, 1e-4, 0.02, 1.3) * 100
    feats['Shimmer_local_%'] = call([sound, pp], "Get shimmer (local)", 0.0, 0.0, 1e-4, 0.02, 1.3, 1.6) * 100

    # Harmonics-to-Noise Ratio (HNR)
    harm = call(sound, "To Harmonicity (cc)", 0.01, f0_min, 0.1, 1.0)
    feats['HNR_mean_dB'] = call(harm, "Get mean", 0, 0)

    # Formants
    formant = call(sound, "To Formant (burg)", 0.0, N_FORMANTS, f_max_form, 0.025, 50.0)
    for i in range(1, 4):
        feats[f'F{i}_Mean'] = call(formant, "Get mean", i, 0, 0, "Hertz")
        feats[f'F{i}_Std'] = call(formant, "Get standard deviation", i, 0, 0, "Hertz")

    return feats


# DIADOCHOKINESIS (rhythmic /pa-ta-ka/ tasks)
def process_rhythm(sound, total_duration):

    feats = {}

    # Intensity curve, the audio envelope
    intensity = sound.to_intensity(50.0)
    y = intensity.values[0, :]
    t = intensity.xs()

    # Degenerate audio (fewer than 2 frames): no detectable syllables
    if len(t) < 2:
        feats['DDK_SyllableCount'] = 0
        feats['DDK_Rate_Hz'] = 0.0
        for k in ['Period_Mean_s', 'Period_Std_s', 'Regularity_CV',
                  'Intensity_Mean_dB', 'Intensity_Std_dB', 'Intensity_Range_dB']:
            feats[f'DDK_{k}'] = 0.0
        return feats

    # Adaptive threshold 20 dB below the peak intensity
    thresh = float(np.max(y) - 20)
    time_step = float(t[1] - t[0])

    # Convert DDK_MIN_DIST_S (0.08 s) to samples
    min_dist = max(1, int(DDK_MIN_DIST_S / time_step))

    # Peak (syllable) search
    peaks_idx, _ = find_peaks(y, height=thresh, distance=min_dist, prominence=DDK_PROMINENCE)
    n = len(peaks_idx)

    # Main DDK biomarkers
    feats['DDK_SyllableCount'] = n

    if total_duration > 0:
        feats['DDK_Rate_Hz'] = n / total_duration
    else:
        feats['DDK_Rate_Hz'] = 0.0

    if n > 1:
        pt = t[peaks_idx]  # Times of the intensity peaks
        pl = y[peaks_idx]  # Intensity values at the peaks

        # Duration of the inter-syllable intervals
        syllable_gaps = np.diff(pt)
        feats['DDK_Period_Mean_s'] = float(np.mean(syllable_gaps))
        feats['DDK_Period_Std_s'] = float(np.std(syllable_gaps))

        # Coefficient of Variation (CV) of the period: standard deviation / mean
        feats['DDK_Regularity_CV'] = float(np.std(syllable_gaps) / np.mean(syllable_gaps)) if np.mean(syllable_gaps) > 0 else 0.0

        # Statistics of the articulation strength (intensity in dB)
        feats['DDK_Intensity_Mean_dB'] = float(np.mean(pl))
        feats['DDK_Intensity_Std_dB'] = float(np.std(pl))
        feats['DDK_Intensity_Range_dB'] = float(np.max(pl) - np.min(pl))
    else:
        # If the patient cannot articulate, initialize to zero
        for k in ['Period_Mean_s', 'Period_Std_s', 'Regularity_CV',
                 'Intensity_Mean_dB', 'Intensity_Std_dB', 'Intensity_Range_dB']:
            feats[f'DDK_{k}'] = 0.0

    return feats


# POWER SPECTRAL DENSITY

def process_spectrum(sound):

    feats = {}
    spectrum = sound.to_spectrum()
    fs = sound.sampling_frequency
    freqs = spectrum.xs()
    real = spectrum.values[0, :]
    imag = spectrum.values[1, :]

    # Power Spectral Density (PSD)
    ps = (real ** 2 + imag ** 2) / (fs * len(real))

    # Global average of the spectral density in decibels (dB)
    feats['PSD_mean_dB'] = 10 * np.log10(spectrum.get_band_density(0.0, spectrum.xmax) + 1e-12)

    # Cumulative distribution of spectral energy
    acum = np.cumsum(ps)

    if acum[-1] > 0.0:
        total = acum[-1]
    else:
        total = 1e-12

    prob = acum / total

    # Find the frequency corresponding to an energy percentile
    def freq_percentile(p):
        idx = np.searchsorted(prob, p)
        return float(freqs[min(idx, len(freqs) - 1)])

    # Spectral percentiles (frequency below which X% of the power is concentrated)
    feats['q25'] = freq_percentile(0.25)
    feats['q50'] = freq_percentile(0.50)
    feats['q75'] = freq_percentile(0.75)
    feats['iqr'] = feats['q75'] - feats['q25']

    return feats


# FULL PIPELINE

def map_audio_files(paths):
    mapping = {}
    for r in paths:
        bn = os.path.basename(r).upper()
        for key, aliases in NAME_PATTERNS.items():
            if bn == key or any(a in bn for a in aliases):
                mapping[key] = r
    return mapping


def extract_audio_features(paths, sex):

    # Map and validate the presence of the 8 required audios
    mapping = map_audio_files(paths)
    if len(mapping) < len(REQUIRED_FILES):
        missing = set(REQUIRED_FILES) - set(mapping.keys())
        return -1, f"Missing required audios: {sorted(missing)}"

    res = {}

    # Individual extraction for each audio
    for audio_id, path in mapping.items():
        try:
            # Load and resample to the sampling rate (8000 Hz)
            raw_sound = parselmouth.Sound(path).resample(SAMPLE_RATE)
            original_total_duration = raw_sound.get_total_duration()

            # Silence trimming
            sound = trim_silences(raw_sound)
            trimmed_duration = sound.get_total_duration()

            # Validate the duration of the trimmed phonation
            if trimmed_duration < TRIM_MIN_DURATION:
                return -1, f"Audio too short after trimming silence: {audio_id} ({trimmed_duration:.2f}s)"

            is_rhythm = audio_id in ('PA.WAV', 'TA.WAV', 'KA.WAV')

            if is_rhythm:
                voice = process_rhythm(sound, original_total_duration)
            else:
                voice = process_vowel(sound, sex)

            # Extract spectral features
            voice.update(process_spectrum(sound))

            # Store the feature dictionary
            res[audio_id] = voice

        except Exception as e:
            return -1, f"Error processing {audio_id}: {e}"

    # tVSA and FCR
    try:
        a, i, u = res['A.WAV'], res['I.WAV'], res['U.WAV']

        def get_formant(d, k):
            v = d.get(k)
            return np.nan if (v is None or (isinstance(v, float) and np.isnan(v))) else v

        f1a, f2a = get_formant(a, 'F1_Mean'), get_formant(a, 'F2_Mean')
        f1i, f2i = get_formant(i, 'F1_Mean'), get_formant(i, 'F2_Mean')
        f1u, f2u = get_formant(u, 'F1_Mean'), get_formant(u, 'F2_Mean')

        if not any(np.isnan(v) for v in [f1a, f2a, f1i, f2i, f1u, f2u]):
            # tVSA (triangular vowel space area)
            tvsa = 0.5 * abs(f1i * (f2a - f2u) + f1a * (f2u - f2i) + f1u * (f2i - f2a))
            # FCR (Formant Centralization Ratio)
            denom = f2i + f1a
            if denom > 0:
                fcr = (f2u + f2a + f1i + f1u) / denom
            else:
                fcr = np.nan
        else:
            tvsa, fcr = np.nan, np.nan

        res['Global'] = {'tVSA': tvsa, 'FCR': fcr}

    except Exception as e:
        return -1, f"Error computing global metrics {e}"

    return res, "OK"



# CONVERSION TO VECTOR (DataFrame)

def results_to_row(res, patient_id=None, age=np.nan, sex=np.nan, target=None):

    row = {}

    # Patient metadata
    if patient_id is not None:
        row['PatientID'] = patient_id
    row['Age'] = age
    row['Sex'] = sex
    if target is not None:
        row['Target'] = target

    # Unroll the features
    for key, content in res.items():
        if key == 'Global':
            # Global metrics are added directly
            row.update(content)
        else:
            # Prefix with the audio file name ('A.WAV' -> 'A')
            prefix = key.split('.')[0]
            for f, v in content.items():
                row[f"{prefix}_{f}"] = v

    return row


def process_training_patient(args):
    """
    Processes a single patient for the training set.
    """
    patient_id, age, sex_raw, class_val, training_dir = args

    # Sex mapping: 'M' -> 'male', 'F' -> 'female'
    sex_str = 'male' if sex_raw == 'M' else 'female'
    sex_num = 1 if sex_raw == 'M' else 0

    # Tasks and their corresponding paths
    tasks = ['phonationA', 'phonationE', 'phonationI', 'phonationO', 'phonationU',
             'rhythmPA', 'rhythmTA', 'rhythmKA']

    paths = [os.path.join(training_dir, t, f"{patient_id}_{t}.wav") for t in tasks]

    # Extract features using the existing function
    res, msg = extract_audio_features(paths, sex_str)
    if not isinstance(res, dict):
        return None, f"{patient_id}: {msg}"

    # Convert to a DataFrame row with the metadata from the Excel file (sand_task_1.xlsx)
    row = results_to_row(res, patient_id=patient_id, age=age, sex=sex_num, target=class_val)
    return row, "OK"


if __name__ == '__main__':
    import pandas as pd
    import multiprocessing
    from tqdm import tqdm
    import sys

    # Define paths relative to features.py for robustness
    base_dir = os.path.dirname(os.path.abspath(__file__))
    training_dir = os.path.join(base_dir, 'training')
    excel_path = os.path.join(training_dir, 'sand_task_1.xlsx')
    csv_output_path = os.path.join(base_dir, 'features_training.csv')

    print(f"Loading metadata from {excel_path}...")
    if not os.path.exists(excel_path):
        print(f"Error: Excel file not found at {excel_path}")
        sys.exit(1)

    df_meta = pd.read_excel(excel_path)

    tasks_args = [
        (row['ID'], row['Age'], row['Sex'], row['Class'], training_dir)
        for _, row in df_meta.iterrows()
    ]

    print("Starting parallel processing of the audios...")
    num_workers = min(multiprocessing.cpu_count(), 8)

    rows = []
    errors = []

    with multiprocessing.Pool(processes=num_workers) as pool:
        for result, status in tqdm(pool.imap(process_training_patient, tasks_args), total=len(tasks_args)):
            if result is not None:
                rows.append(result)
            else:
                errors.append(status)

    print("\nProcessing complete.")
    print(f"Successful: {len(rows)}")
    print(f"Errors: {len(errors)}")

    if rows:
        df_features = pd.DataFrame(rows)
        df_features.to_csv(csv_output_path, index=False)
        print(f"Data saved to {csv_output_path}")
