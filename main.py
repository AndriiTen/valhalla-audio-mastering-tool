"""Valhalla - Audio Analysis Core (All-in-One)"""
import os, sys, logging, pickle, tempfile, requests
import librosa, numpy as np
from pathlib import Path
from sqlalchemy import create_engine, Column, Integer, String, Float, ForeignKey, DateTime, func
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# ==================== CONFIG ====================
sys.path.insert(0, str(Path(__file__).parent))
import settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# ==================== DATABASE ====================
Base = declarative_base()
engine = create_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

class Genre(Base):
    __tablename__ = 'genres'
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    benchmarks = relationship("TrackBenchmark", back_populates="genre")

class TrackBenchmark(Base):
    __tablename__ = 'track_benchmarks'
    id = Column(Integer, primary_key=True, autoincrement=True)
    genre_id = Column(Integer, ForeignKey('genres.id'))
    deezer_id = Column(String, unique=True, nullable=True)
    preview_url = Column(String, nullable=True)
    title = Column(String)
    artist = Column(String)
    bpm = Column(Float)
    key = Column(String)
    loudness_rms = Column(Float)
    spectral_centroid = Column(Float)
    crest_factor = Column(Float)
    low_energy = Column(Float)
    mid_energy = Column(Float)
    high_energy = Column(Float)
    stereo_correlation = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    genre = relationship("Genre", back_populates="benchmarks")

def init_db():
    Base.metadata.create_all(bind=engine)

# ==================== AUDIO ANALYSIS ====================
# Krumhansl-Kessler key profiles
KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
# Temperley profiles (second opinion — better for pop/rock)
TP_MAJOR = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0]
TP_MINOR = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]
KEYS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, value)))


def _db_delta(current: float, target: float) -> float:
    if current is None or target is None or current <= 1e-12 or target <= 1e-12:
        return 0.0
    return float(20.0 * np.log10(target / current))


def _unit_score(delta_abs: float, tolerance: float) -> float:
    """Return 0..1 where 1 means within target and 0 means far from target."""
    if tolerance <= 1e-12:
        return 0.0
    return _clamp(1.0 - (delta_abs / tolerance), 0.0, 1.0)


def _detect_bpm(mono, sr: int) -> float:
    """Robust BPM via tempogram autocorrelation + multi-band onset + IBI verification."""
    hop = 512

    # 1. Percussive separation
    _, y_perc = librosa.effects.hpss(mono)

    # 2. Multi-band onset envelope
    onset_low = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop, fmin=80, fmax=250)
    onset_mid = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop, fmin=250, fmax=2000)
    onset_hi  = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop, fmin=2000, fmax=8000)
    onset_env = 0.4 * onset_low + 0.35 * onset_mid + 0.25 * onset_hi
    onset_env = onset_env / (np.max(onset_env) + 1e-12)

    # 3. Tempogram — top-3 peaks as candidates
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop, win_length=400)
    tg_mean = np.mean(tg, axis=1)
    # lag 0 is self-correlation, skip it; convert lag→BPM
    lags = np.arange(1, len(tg_mean))
    bpms = 60.0 * sr / (hop * lags)
    strengths = tg_mean[1:len(lags) + 1]
    valid = (bpms >= 50) & (bpms <= 220)
    if np.any(valid):
        order = np.argsort(strengths[valid])[::-1]
        tg_candidates = [float(bpms[valid][i]) for i in order[:5]]
    else:
        tg_candidates = [120.0]

    # 4. librosa.feature.tempo as second opinion
    try:
        lib_tempo = float(librosa.feature.tempo(
            onset_envelope=onset_env, sr=sr, hop_length=hop,
            prior=None, max_tempo=220)[0])
    except TypeError:
        lib_tempo = float(librosa.feature.tempo(
            onset_envelope=onset_env, sr=sr, hop_length=hop, max_tempo=220)[0])

    # 5. Build full candidate set with octave/triplet variants + interpolation
    seeds = set(tg_candidates + [lib_tempo])
    candidates = set()
    for s in seeds:
        for mult in [1.0, 2.0, 0.5]:
            c = s * mult
            if 68 <= c <= 220:
                candidates.add(round(c, 1))
                # Add ±3 BPM around each candidate for fine-grained search
                for offset in [-3, -2, -1, 1, 2, 3]:
                    co = c + offset
                    if 68 <= co <= 220:
                        candidates.add(round(co, 1))
    candidates = sorted(candidates)
    if not candidates:
        candidates = [120.0]

    # 6. Score each candidate via comb filter with midpoint penalty
    best_tempo = candidates[0]
    best_score = -1e18
    n_onset = len(onset_env)

    for cand in candidates:
        # Period in onset frames
        period_frames = 60.0 / cand * sr / hop
        if period_frames < 2:
            continue
        # Try multiple phase offsets, keep the best
        n_phases = max(1, min(int(period_frames), 16))
        comb_best = -1e18
        for phase in np.linspace(0, period_frames, n_phases, endpoint=False):
            positions = np.arange(phase, n_onset, period_frames).astype(int)
            positions = positions[positions < n_onset]
            if len(positions) < 4:
                continue
            vals = onset_env[positions]
            mean_on = float(np.mean(vals))
            # Check subdivisions: 1/2, 1/3, 2/3 between beats — should be quiet
            sub_vals = []
            for frac in [0.5, 1/3, 2/3]:
                subs = (positions[:-1] + np.diff(positions) * frac).astype(int)
                subs = subs[(subs >= 0) & (subs < n_onset)]
                if len(subs) > 0:
                    sub_vals.append(float(np.mean(onset_env[subs])))
            mean_sub = max(sub_vals) if sub_vals else 0.0
            # At correct tempo: high on-beat, low subdivisions → big difference
            # At half/third-tempo: subdivisions contain real beats → small diff
            score = mean_on - mean_sub * 0.8
            if score > comb_best:
                comb_best = score
        if comb_best < -1e17:
            continue
        # Prefer "normal" BPM range (80-180)
        range_bonus = comb_best * 0.08 if 80 <= cand <= 180 else 0.0
        final_score = comb_best + range_bonus
        if final_score > best_score:
            best_score = final_score
            best_tempo = cand

    return round(float(best_tempo), 1)


def _detect_key(mono, sr: int) -> str:
    """Key detection via Krumhansl-Kessler + Temperley profiles on CQT chroma.
    
    Uses chroma_cqt (constant-Q, better low-frequency resolution) and chroma_cens
    (noise-robust), averages both, then correlates against key profiles.
    Two profile sets vote together for robustness.
    """
    y_harmonic = librosa.effects.harmonic(mono)

    # CQT chroma — better frequency resolution, especially for bass notes
    chroma_cqt = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr, hop_length=512, n_octaves=6)
    # CENS chroma — smoothed, noise-robust
    chroma_cens = librosa.feature.chroma_cens(y=y_harmonic, sr=sr, hop_length=512)

    # Energy-weighted mean: weight each frame by its RMS so loud sections matter more
    rms_frames = librosa.feature.rms(y=y_harmonic, hop_length=512)[0]
    # Align lengths
    min_len = min(chroma_cqt.shape[1], chroma_cens.shape[1], len(rms_frames))
    chroma_cqt = chroma_cqt[:, :min_len]
    chroma_cens = chroma_cens[:, :min_len]
    weights = rms_frames[:min_len] + 1e-12

    chroma_cqt_avg = np.average(chroma_cqt, axis=1, weights=weights)
    chroma_cens_avg = np.average(chroma_cens, axis=1, weights=weights)

    # Blend the two chroma vectors
    chroma_avg = 0.5 * chroma_cqt_avg + 0.5 * chroma_cens_avg
    chroma_avg = chroma_avg / (np.sum(chroma_avg) + 1e-10)

    # Correlate against all 24 keys with both profile sets
    profiles = [
        (KK_MAJOR, 'Major', 1.0),
        (KK_MINOR, 'Minor', 1.0),
        (TP_MAJOR, 'Major', 0.8),  # Temperley slightly less weight
        (TP_MINOR, 'Minor', 0.8),
    ]

    scores = {}  # key_name -> accumulated score
    for profile, mode, weight in profiles:
        for i in range(12):
            corr = float(np.corrcoef(profile, np.roll(chroma_avg, -i))[0, 1])
            key_name = f"{KEYS[i]} {mode}"
            scores[key_name] = scores.get(key_name, 0.0) + corr * weight

    return max(scores, key=scores.get)

def _detect_resonances(mono, sr: int):
    """Detect specific problematic resonant frequencies dynamically using FFT and peak detection."""
    try:
        import scipy.signal
        # High resolution FFT for accurate frequency detection
        n_fft = 8192
        S = np.abs(librosa.stft(mono, n_fft=n_fft))
        mean_spectrum = np.mean(S, axis=1)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        
        # Convert to dB for natural logarithmic scaling
        spectrum_db = librosa.amplitude_to_db(mean_spectrum, ref=np.max)
        
        # Calculate a smoothed "baseline" (general EQ curve) using a moving average
        window_size = sum(freqs < 300) # Dynamic window size
        window_size = max(50, window_size)
        kernel = np.ones(window_size) / window_size
        baseline = np.convolve(spectrum_db, kernel, mode='same')
        
        # Resonances are sharp peaks sticking out above this smoothed baseline
        diff = spectrum_db - baseline
        
        # Find peaks that stick out by at least 2.5 dB
        peaks, props = scipy.signal.find_peaks(diff, height=2.5, distance=30)
        
        heights = props['peak_heights']
        # Sort by most prominent peaks
        sorted_idx = np.argsort(heights)[::-1]
        
        problems = []
        for idx in sorted_idx:
            peak_idx = peaks[idx]
            freq = freqs[peak_idx]
            cut = heights[idx]
            
            # Focus primarily on standard mixing problem areas (ignore pure sub-bass and ultra-highs)
            if 80 <= freq <= 10000:
                problems.append({
                    "freq": int(freq), 
                    "cut": round(float(cut) * 0.7, 1) # suggest an EQ cut proportional to the peak
                })
                if len(problems) >= 3: # limit to top 3 fixes to not overwhelm the user
                    break
        return problems
    except Exception as e:
        logger.error(f"Resonance detection failed: {e}")
        return []

def analyze_audio(file_path: str, duration: int = 30):
    """Extract audio metrics: BPM, key, loudness, balance"""
    try:
        # Load audio with simple resampling
        y, sr = librosa.load(file_path, sr=22050, duration=duration, mono=False)
        
        # Stereo handling
        if hasattr(y, 'ndim') and y.ndim > 1 and y.shape[0] >= 2:
            mono = np.mean(y, axis=0)
            stereo_corr = np.corrcoef(y[0], y[1])[0, 1] if y[0].size == y[1].size else 0.0
        else:
            mono = y if y.ndim == 1 else y[0]
            stereo_corr = 1.0

        # BPM detection
        tempo = _detect_bpm(mono, sr)

        # Key detection
        key_name = _detect_key(mono, sr)

        # Technical metrics
        loudness_rms = float(np.mean(librosa.feature.rms(y=mono)))
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=mono, sr=sr)))
        peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        crest_factor = float(peak / (loudness_rms + 1e-12))

        # Frequency balance
        S = np.abs(librosa.stft(mono, n_fft=2048, hop_length=512))
        power = np.mean(S ** 2, axis=1)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        total_power = np.sum(power) + 1e-12
        low_energy = np.sum(power[freqs < 150]) / total_power
        mid_energy = np.sum(power[(freqs >= 150) & (freqs <= 2500)]) / total_power
        high_energy = np.sum(power[freqs > 2500]) / total_power

        # Convert to Ozone-style metrics
        rms_db = 20 * np.log10(max(loudness_rms, 1e-12))
        peak_db = 20 * np.log10(max(peak, 1e-12))
        crest_db = peak_db - rms_db
        
        # Detect exact frequency problems
        resonances = _detect_resonances(mono, sr)

        return {
            "bpm": round(float(tempo), 1),
            "key": key_name,
            "rms_db": round(float(rms_db), 1),
            "peak_db": round(float(peak_db), 1),
            "crest_db": round(float(crest_db), 1),
            "brightness": round(float(spectral_centroid), 0),
            "low_pct": round(float(low_energy) * 100, 1),
            "mid_pct": round(float(mid_energy) * 100, 1),
            "high_pct": round(float(high_energy) * 100, 1),
            "stereo_pct": round((1.0 - float(stereo_corr)) * 100, 1),  # 0% = mono, 100% = full stereo
            # Keep originals for backend calculations
            "loudness_rms": round(loudness_rms, 4),
            "crest_factor": round(crest_factor, 3),
            "low_energy": round(float(low_energy), 4),
            "mid_energy": round(float(mid_energy), 4),
            "high_energy": round(float(high_energy), 4),
            "stereo_correlation": round(float(stereo_corr), 4),
            "spectral_centroid": round(spectral_centroid, 2),
            "resonances": resonances
        }
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        return None

# ==================== COMPARISON ====================
def get_genre_averages(db, genre_id):
    """Get average metrics for genre"""
    row = db.query(
        func.avg(TrackBenchmark.crest_factor), func.avg(TrackBenchmark.loudness_rms),
        func.avg(TrackBenchmark.low_energy), func.avg(TrackBenchmark.mid_energy),
        func.avg(TrackBenchmark.high_energy), func.avg(TrackBenchmark.stereo_correlation),
        func.avg(TrackBenchmark.bpm), func.count(TrackBenchmark.id)
    ).filter(TrackBenchmark.genre_id == genre_id).one()
    return {
        'avg_crest': float(row[0]) if row[0] else None, 'avg_loudness': float(row[1]) if row[1] else None,
        'avg_low': float(row[2]) if row[2] else None, 'avg_mid': float(row[3]) if row[3] else None,
        'avg_high': float(row[4]) if row[4] else None, 'avg_stereo': float(row[5]) if row[5] else None,
        'avg_bpm': float(row[6]) if row[6] else None, 'sample_count': int(row[7])
    }

def get_genre_stats(db, genre_id):
    """Get mean AND standard deviation per feature for a genre (for ML z-score labeling)."""
    row = db.query(
        func.avg(TrackBenchmark.loudness_rms),    func.stddev_pop(TrackBenchmark.loudness_rms),
        func.avg(TrackBenchmark.crest_factor),    func.stddev_pop(TrackBenchmark.crest_factor),
        func.avg(TrackBenchmark.low_energy),      func.stddev_pop(TrackBenchmark.low_energy),
        func.avg(TrackBenchmark.mid_energy),      func.stddev_pop(TrackBenchmark.mid_energy),
        func.avg(TrackBenchmark.high_energy),     func.stddev_pop(TrackBenchmark.high_energy),
        func.avg(TrackBenchmark.stereo_correlation), func.stddev_pop(TrackBenchmark.stereo_correlation),
        func.avg(TrackBenchmark.bpm),             func.stddev_pop(TrackBenchmark.bpm),
        func.count(TrackBenchmark.id),
    ).filter(TrackBenchmark.genre_id == genre_id).one()
    _f = lambda v: float(v) if v else None
    return {
        'avg_loudness': _f(row[0]),  'std_loudness': _f(row[1]),
        'avg_crest': _f(row[2]),     'std_crest': _f(row[3]),
        'avg_low': _f(row[4]),       'std_low': _f(row[5]),
        'avg_mid': _f(row[6]),       'std_mid': _f(row[7]),
        'avg_high': _f(row[8]),      'std_high': _f(row[9]),
        'avg_stereo': _f(row[10]),   'std_stereo': _f(row[11]),
        'avg_bpm': _f(row[12]),      'std_bpm': _f(row[13]),
        'sample_count': int(row[14]),
    }

def compare_metrics(user, avg):
    """Compare user metrics vs genre averages"""
    advice, diffs = [], {}
    diff = lambda u, a: None if (u is None or a is None) else (u - a)
    diffs['crest'] = diff(user.get('crest'), avg.get('avg_crest'))
    diffs['loudness'] = diff(user.get('loudness'), avg.get('avg_loudness'))
    diffs['low'] = diff(user.get('low'), avg.get('avg_low'))
    diffs['mid'] = diff(user.get('mid'), avg.get('avg_mid'))
    diffs['high'] = diff(user.get('high'), avg.get('avg_high'))
    diffs['stereo'] = diff(user.get('stereo'), avg.get('avg_stereo'))

    # Generate advice
    if diffs['crest'] is not None and diffs['crest'] < -1.0: advice.append("Too compressed. Increase dynamic range.")
    elif diffs['crest'] is not None and diffs['crest'] > 1.5: advice.append("Too dynamic. Apply compression.")
    else: advice.append("Great dynamics!")

    if diffs['loudness'] is not None and diffs['loudness'] < -0.02: advice.append("Mix too quiet. Increase levels.")
    elif diffs['loudness'] is not None and diffs['loudness'] > 0.02: advice.append("Mix too loud. Check clipping.")
    else: advice.append("Loudness balanced!")

    if diffs['low'] is not None and abs(diffs['low']) > 0.05:
        advice.append(f"{'Too much' if diffs['low'] > 0 else 'Too little'} bass.")
    if diffs['mid'] is not None and abs(diffs['mid']) > 0.05:
        advice.append(f"{'Too much' if diffs['mid'] > 0 else 'Too little'} midrange.")
    if diffs['high'] is not None and abs(diffs['high']) > 0.05:
        advice.append(f"{'Too much' if diffs['high'] > 0 else 'Too little'} treble.")

    if diffs['stereo'] is not None and abs(diffs['stereo']) > 0.2:
        advice.append(f"{'Too mono' if diffs['stereo'] > 0 else 'Too wide'}. Adjust stereo width.")
    else: advice.append("Stereo width excellent!")

    return {'diffs': diffs, 'target': avg, 'advice': advice}

# ==================== ML MODEL ====================
MODEL_PATH = Path(__file__).parent / "rf_model.pkl"
SCALER_PATH = Path(__file__).parent / "rf_scaler.pkl"

def _predict_quality_heuristic(metrics, targets=None, diffs=None):
    """Expert-system calculation for UI dimension breakdown (fallback when ML model unavailable)."""
    try:
        # Fallback if no genre targets available
        if not targets:
            balance = 1.0 - abs(metrics['low_energy'] - 0.3) - abs(metrics['mid_energy'] - 0.5) - abs(metrics['high_energy'] - 0.2)
            dynamic = min(metrics['crest_factor'] / 15.0, 1.0)
            overall = int(((balance + dynamic) / 2.0) * 100)
            return {
                'overall': max(0, min(100, overall)),
                'dimensions': {
                    'balance': round(balance * 100),
                    'dynamics': round(dynamic * 100),
                    'clarity': round(min((metrics.get('spectral_centroid') or 2000) / 3000, 1.0) * 100)
                }
            }

        # Build deltas against genre averages
        crest_delta = abs((metrics.get('crest_factor') or 0.0) - (targets.get('avg_crest') or 0.0))
        low_delta = abs((metrics.get('low_energy') or 0.0) - (targets.get('avg_low') or 0.0))
        mid_delta = abs((metrics.get('mid_energy') or 0.0) - (targets.get('avg_mid') or 0.0))
        high_delta = abs((metrics.get('high_energy') or 0.0) - (targets.get('avg_high') or 0.0))
        stereo_delta = abs((metrics.get('stereo_correlation') or 0.0) - (targets.get('avg_stereo') or 0.0))

        loud_db = abs(_db_delta(metrics.get('loudness_rms') or 0.0, targets.get('avg_loudness') or 0.0))

        # Component scores (0..1)
        s_loud = _unit_score(loud_db, 6.0)
        s_crest = _unit_score(crest_delta, 6.0)
        s_low = _unit_score(low_delta, 0.50)
        s_mid = _unit_score(mid_delta, 0.50)
        s_high = _unit_score(high_delta, 0.40)
        s_stereo = _unit_score(stereo_delta, 0.60)

        components = {
            'loudness_match': (s_loud, 0.22),
            'dynamics_match': (s_crest, 0.20),
            'low_match': (s_low, 0.14),
            'mid_match': (s_mid, 0.14),
            'high_match': (s_high, 0.14),
            'stereo_match': (s_stereo, 0.10),
        }

        avg_bpm = targets.get('avg_bpm')
        if avg_bpm is not None and metrics.get('bpm') is not None:
            bpm_delta = abs(float(metrics['bpm']) - float(avg_bpm))
            s_bpm = _unit_score(bpm_delta, 12.0)
            components['bpm_match'] = (s_bpm, 0.06)

        weighted_sum = sum(score * w for score, w in components.values())
        total_w = sum(w for _, w in components.values()) + 1e-12
        overall = int(round((weighted_sum / total_w) * 100))

        return {
            'overall': max(0, min(100, overall)),
            'dimensions': {k: int(round(v[0] * 100)) for k, v in components.items()}
        }
    except:
        return {'overall': 50, 'dimensions': {}}

def predict_quality(metrics, targets=None, diffs=None):
    """Quality score prediction using trained RandomForestRegressor. Falls back to heuristic if ML fails."""
    # First, always calculate dimensions using the expert system so the UI stays rich
    heuristic_result = _predict_quality_heuristic(metrics, targets, diffs)
    
    # Now try to replace the 'overall' score with the TRUE Machine Learning prediction
    try:
        if MODEL_PATH.exists() and SCALER_PATH.exists():
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
                
            tgt = targets or {}
            m_loud = metrics.get('loudness_rms') or 0.1
            m_crest = metrics.get('crest_factor') or 12.0
            m_low = metrics.get('low_energy') or 0.3
            m_mid = metrics.get('mid_energy') or 0.5
            m_high = metrics.get('high_energy') or 0.2
            m_stereo = metrics.get('stereo_correlation') or 0.6
            m_bpm = metrics.get('bpm') or 120.0
            m_cent = metrics.get('spectral_centroid') or 2000.0

            loud_db = abs(_db_delta(m_loud, tgt.get('avg_loudness') or 0.0))
            crest_delta = abs(m_crest - (tgt.get('avg_crest') or 0.0))
            low_delta = abs(m_low - (tgt.get('avg_low') or 0.0))
            mid_delta = abs(m_mid - (tgt.get('avg_mid') or 0.0))
            high_delta = abs(m_high - (tgt.get('avg_high') or 0.0))
            stereo_delta = abs(m_stereo - (tgt.get('avg_stereo') or 0.0))

            features = np.array([[
                m_loud, m_crest, m_low, m_mid, m_high, m_stereo, m_bpm, m_cent,
                loud_db, crest_delta, low_delta, mid_delta, high_delta, stereo_delta
            ]])
            
            features_scaled = scaler.transform(features)
            ml_prediction = int(round(model.predict(features_scaled)[0]))
            
            # Inject ML prediction into the output
            heuristic_result['overall'] = max(0, min(100, ml_prediction))
            heuristic_result['ml_used'] = True
    except Exception as e:
        logger.error(f"ML Inference failed, falling back to heuristic: {e}")
        heuristic_result['ml_used'] = False
        
    return heuristic_result

# ==================== LLM ADVISOR ====================
def get_ai_advice(metrics, targets, diffs, genre, quality_overall=None):
    """Generate concrete, engineering-style mix recommendations"""
    advice = []

    # Loudness in dB
    loud_db = _db_delta(metrics.get('loudness_rms'), targets.get('avg_loudness'))
    if abs(loud_db) >= 0.4:
        direction = "Increase" if loud_db > 0 else "Reduce"
        advice.append(
            f"{genre} loudness: {direction} mix bus gain by {abs(loud_db):.1f} dB "
            f"(target RMS ≈ {targets.get('avg_loudness', 0):.4f})."
        )
    else:
        advice.append(f"{genre} loudness is close to target (within ±0.4 dB).")

    # Dynamics / crest factor
    crest_diff = diffs.get('crest')
    if crest_diff is not None:
        if crest_diff < -1.0:
            amount = _clamp(abs(crest_diff) * 0.9, 0.8, 3.0)
            advice.append(
                f"Dynamics: reduce bus compression by ~{amount:.1f} dB gain reduction "
                f"or increase attack to 25–40 ms; target crest ≈ {targets.get('avg_crest', 0):.2f}."
            )
        elif crest_diff > 1.5:
            amount = _clamp(abs(crest_diff) * 0.7, 0.8, 2.5)
            advice.append(
                f"Dynamics: add gentle compression (ratio 1.5:1–2:1) for ~{amount:.1f} dB GR; "
                f"target crest ≈ {targets.get('avg_crest', 0):.2f}."
            )

    # Dynamic Peak Resonances (No hardcode, actual FFT math)
    resonances = metrics.get('resonances', [])
    for res in resonances:
        freq = res['freq']
        cut = res['cut']
        
        # Add descriptive context based on frequency
        if freq < 250:
            band_desc = "boominess/mud"
        elif freq < 1500:
            band_desc = "boxiness/honk"
        elif freq < 5000:
            band_desc = "harshness/bite"
        else:
            band_desc = "piercing resonance"
            
        advice.append(f"Precision Fix: Cut ~{cut} dB at exactly {freq} Hz (narrow Q) to clean up {band_desc}.")

    # Broad EQ bands (energy diffs converted to approximate dB moves)
    low_diff = diffs.get('low')
    mid_diff = diffs.get('mid')
    high_diff = diffs.get('high')

    if low_diff is not None and abs(low_diff) > 0.05:
        low_db = _clamp(abs(low_diff) * 15.0, 0.5, 6.0)
        action = "Cut" if low_diff > 0 else "Boost"
        advice.append(f"EQ Low: {action} bass frequencies (< 150 Hz) by ~{low_db:.1f} dB.")

    if mid_diff is not None and abs(mid_diff) > 0.05:
        mid_db = _clamp(abs(mid_diff) * 12.0, 0.5, 5.0)
        action = "Cut" if mid_diff > 0 else "Boost"
        advice.append(f"EQ Mid: {action} midrange (150 Hz - 2.5 kHz) by ~{mid_db:.1f} dB.")

    if high_diff is not None and abs(high_diff) > 0.05:
        high_db = _clamp(abs(high_diff) * 15.0, 0.5, 6.0)
        action = "Cut" if high_diff > 0 else "Boost"
        advice.append(f"EQ High: {action} treble (> 2.5 kHz) by ~{high_db:.1f} dB.")

    # Stereo width recommendation
    stereo_diff = diffs.get('stereo')
    if stereo_diff is not None and abs(stereo_diff) > 0.12:
        side_db = _clamp(abs(stereo_diff) * 8.0, 0.6, 2.5)
        if stereo_diff > 0:
            advice.append(f"Stereo: widen by raising Side channel ~{side_db:.1f} dB (M/S EQ or imager).")
        else:
            advice.append(f"Stereo: narrow by lowering Side channel ~{side_db:.1f} dB for mono stability.")

    actionable = any(
        item.startswith(("EQ", "Dynamics", "Stereo", f"{genre} loudness: Increase", f"{genre} loudness: Reduce"))
        for item in advice
    )

    if (quality_overall is not None and quality_overall < 70 and not actionable):
        advice.append("Fine tune pass: try +0.8 dB at 90 Hz and -0.8 dB at 8 kHz, then level-match and A/B.")

    if len(advice) == 0:
        advice.append(f"Excellent match for {genre}. Only micro-adjustments needed (<0.5 dB).")

    return advice[:8]

# ==================== EXPORT FOR APP ====================
__all__ = [
    'SessionLocal', 'TrackBenchmark', 'Genre', 'init_db',
    'analyze_audio', 'get_genre_averages', 'get_genre_stats', 'compare_metrics',
    'predict_quality', 'get_ai_advice'
]

# ==================== CLI ====================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Valhalla Core')
    parser.add_argument('command', choices=['init', 'status', 'analyze'], help='Command')
    parser.add_argument('--file', help='Audio file to analyze')
    args = parser.parse_args()
    
    if args.command == 'init':
        init_db()
        print("✅ Database initialized")
    
    elif args.command == 'status':
        db = SessionLocal()
        total = db.query(func.count(TrackBenchmark.id)).scalar()
        genres = db.query(Genre).count()
        db.close()
        print(f"📊 Tracks: {total} | Genres: {genres}")
    
    elif args.command == 'analyze' and args.file:
        print(f"🎵 Analyzing {args.file}...")
        metrics = analyze_audio(args.file)
        if metrics:
            print(f"✅ BPM: {metrics['bpm']} | Key: {metrics['key']}")
            print(f"   Loudness RMS: {metrics['loudness_rms']:.4f} | Crest: {metrics['crest_factor']:.2f}")
            
            # Predict quality using the Machine Learning model
            result = predict_quality(metrics)
            
            print(f"\n🧠 ML Quality Prediction: {result['overall']}/100")
            print(f"   (Model used: {'RandomForestRegressor' if result.get('ml_used') else 'Expert Heuristic Fallback'})")
            print(f"   Dimensions: {result.get('dimensions', {})}")
