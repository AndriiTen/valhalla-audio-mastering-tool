import os, sys, logging, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SessionLocal, TrackBenchmark, get_genre_stats, _db_delta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent / "rf_model.pkl"
SCALER_PATH = Path(__file__).parent / "rf_scaler.pkl"


# ==================== DATA-DRIVEN LABELING ====================

def _zscore_quality(metrics, stats):
    """
    Compute quality label from statistical distance to genre centroid.

    Each feature deviation is normalized by the genre's own standard deviation
    (z-score), then aggregated via RMS into a single distance metric and mapped
    to a 0-100 score with Gaussian decay.  Labels are derived purely from the
    data distribution — no hand-tuned weights are injected.
    """
    pairs = [
        ('loudness_rms',       'avg_loudness', 'std_loudness'),
        ('crest_factor',       'avg_crest',    'std_crest'),
        ('low_energy',         'avg_low',      'std_low'),
        ('mid_energy',         'avg_mid',      'std_mid'),
        ('high_energy',        'avg_high',     'std_high'),
        ('stereo_correlation', 'avg_stereo',   'std_stereo'),
    ]
    z_scores = []
    for m_key, avg_key, std_key in pairs:
        val = metrics.get(m_key)
        avg = stats.get(avg_key)
        std = stats.get(std_key)
        if val is not None and avg is not None and std and std > 1e-8:
            z_scores.append(abs(val - avg) / std)
        else:
            z_scores.append(0.0)

    mean_z = float(np.sqrt(np.mean(np.array(z_scores) ** 2)))
    # Gaussian-like mapping: z=0 -> 95, z~1 -> 84, z~2 -> 59, z~3 -> 32
    # Decay of 0.12 ensures professional tracks (z≈0.5-1.5) stay in the 72-92 range
    # while truly problematic mixes (z>2.5) drop below 50
    score = 95.0 * np.exp(-0.12 * mean_z ** 2)
    return float(np.clip(score, 5, 98))


def _generate_synthetic_samples(tracks_with_stats, n_per_track=3, seed=42):
    """
    Create synthetic 'amateur' samples by realistically degrading real tracks.

    The database only contains professional chart tracks (high quality).  To give
    the model contrastive examples of poor quality, common amateur mixing errors
    are simulated: over-compression, frequency imbalance, phase issues, loudness
    problems.  Each synthetic sample is scored with the same z-score function.
    """
    rng = np.random.RandomState(seed)
    synthetics = []
    for metrics, stats in tracks_with_stats:
        for _ in range(n_per_track):
            severity = rng.uniform(0.5, 3.0)
            s = dict(metrics)

            # Loudness shift
            std_l = stats.get('std_loudness') or abs(metrics['loudness_rms'] * 0.15 + 1e-6)
            s['loudness_rms'] = max(0.001,
                metrics['loudness_rms'] + rng.choice([-1, 1]) * severity * std_l)

            # Dynamics shift
            std_c = stats.get('std_crest') or 2.0
            s['crest_factor'] = max(1.2,
                metrics['crest_factor'] + rng.choice([-1, 1]) * severity * std_c)

            # Frequency balance shift + re-normalization
            for key, sk in [('low_energy', 'std_low'), ('mid_energy', 'std_mid'),
                            ('high_energy', 'std_high')]:
                std_e = stats.get(sk) or 0.05
                s[key] = max(0.01, metrics[key] + rng.uniform(-1, 1) * severity * std_e * 2)
            total_e = s['low_energy'] + s['mid_energy'] + s['high_energy']
            if total_e > 0:
                for key in ('low_energy', 'mid_energy', 'high_energy'):
                    s[key] /= total_e

            # Stereo shift
            std_st = stats.get('std_stereo') or 0.15
            s['stereo_correlation'] = float(np.clip(
                metrics['stereo_correlation'] + rng.uniform(-1, 1) * severity * std_st * 2,
                -0.5, 1.0))

            # BPM and centroid are artistic choices — keep intact
            s['bpm'] = metrics.get('bpm', 120.0)
            s['spectral_centroid'] = metrics.get('spectral_centroid', 2000.0)

            synthetics.append((s, stats, _zscore_quality(s, stats)))
    return synthetics


def _build_feature_vector(metrics, stats):
    """Build the 14-D feature vector (must match the structure used at inference in main.py)."""
    m_loud   = metrics.get('loudness_rms') or 0.1
    m_crest  = metrics.get('crest_factor') or 12.0
    m_low    = metrics.get('low_energy') or 0.3
    m_mid    = metrics.get('mid_energy') or 0.5
    m_high   = metrics.get('high_energy') or 0.2
    m_stereo = metrics.get('stereo_correlation') or 0.6
    m_bpm    = metrics.get('bpm') or 120.0
    m_cent   = metrics.get('spectral_centroid') or 2000.0

    loud_db      = abs(_db_delta(m_loud, stats.get('avg_loudness') or 0.0))
    crest_delta  = abs(m_crest  - (stats.get('avg_crest')  or 0.0))
    low_delta    = abs(m_low    - (stats.get('avg_low')    or 0.0))
    mid_delta    = abs(m_mid    - (stats.get('avg_mid')    or 0.0))
    high_delta   = abs(m_high   - (stats.get('avg_high')   or 0.0))
    stereo_delta = abs(m_stereo - (stats.get('avg_stereo') or 0.0))

    return [m_loud, m_crest, m_low, m_mid, m_high, m_stereo, m_bpm, m_cent,
            loud_db, crest_delta, low_delta, mid_delta, high_delta, stereo_delta]


# ==================== VISUALIZATION ====================

def _plot_feature_importance(sorted_pairs):
    """Generate a horizontal bar chart of Feature Importance with percentages."""
    labels = [name for name, _ in reversed(sorted_pairs)]
    values = [imp * 100 for _, imp in reversed(sorted_pairs)]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#00ff88' if v >= 8 else '#00cc6a' if v >= 4 else '#555555' for v in values]
    bars = ax.barh(labels, values, color=colors, edgecolor='#1a1a1a', height=0.6)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}%', va='center', ha='left', fontsize=11, fontweight='bold',
                color='#ffffff')

    ax.set_xlabel('Feature Importance (%)', fontsize=13, fontweight='bold', color='#cccccc')
    ax.set_title('Random Forest Feature Importance\n(Data-Driven Z-Score Labels + Synthetic Negatives)',
                 fontsize=15, fontweight='bold', color='#ffffff', pad=15)
    ax.set_xlim(0, max(values) * 1.25)

    fig.patch.set_facecolor('#0a0a0a')
    ax.set_facecolor('#0a0a0a')
    ax.tick_params(colors='#cccccc', labelsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#333333')
    ax.spines['left'].set_color('#333333')
    ax.xaxis.label.set_color('#cccccc')
    for label in ax.get_yticklabels():
        label.set_color('#cccccc')
        label.set_fontweight('bold')

    out_path = Path(__file__).resolve().parent / 'Figure_Feature_Importance.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close()
    logging.getLogger(__name__).info(f"Chart saved to {out_path}")


# ==================== TRAINING ====================

def train_rf_model():
    """
    Train RandomForest on real genre distributions + synthetic degraded samples.

    Labels are z-score distances to genre centroids (data-driven), not outputs of
    a hand-coded heuristic.  Synthetic negatives simulate amateur mixing errors so
    the model learns the full quality spectrum.
    """
    logger.info("Fetching data from PostgreSQL and computing per-genre statistics...")
    db = SessionLocal()
    tracks = db.query(TrackBenchmark).all()

    if len(tracks) < 10:
        logger.error("Not enough data in DB.")
        db.close()
        return False

    # 1. Per-genre mean + std (for z-score labeling)
    genre_stats = {}
    for t in tracks:
        if t.genre_id not in genre_stats:
            genre_stats[t.genre_id] = get_genre_stats(db, t.genre_id)
    db.close()

    # 2. Real professional tracks
    X_list, y_list = [], []
    tracks_with_stats = []
    for t in tracks:
        stats = genre_stats[t.genre_id]
        metrics = {
            'loudness_rms': t.loudness_rms, 'crest_factor': t.crest_factor,
            'low_energy': t.low_energy, 'mid_energy': t.mid_energy,
            'high_energy': t.high_energy, 'stereo_correlation': t.stereo_correlation,
            'spectral_centroid': t.spectral_centroid, 'bpm': t.bpm
        }
        try:
            label = _zscore_quality(metrics, stats)
            X_list.append(_build_feature_vector(metrics, stats))
            y_list.append(label)
            tracks_with_stats.append((metrics, stats))
        except Exception:
            continue

    n_real = len(X_list)
    logger.info(f"Real professional tracks: {n_real}")

    # 3. Synthetic amateur samples for contrastive learning
    for synth_m, synth_s, synth_y in _generate_synthetic_samples(tracks_with_stats):
        try:
            X_list.append(_build_feature_vector(synth_m, synth_s))
            y_list.append(synth_y)
        except Exception:
            continue

    logger.info(f"Synthetic degraded samples: {len(X_list) - n_real}")
    logger.info(f"Total training set: {len(X_list)}")

    # 4. Scale + split + train
    X = np.array(X_list)
    y = np.array(y_list)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=7)

    model = RandomForestRegressor(n_estimators=300, random_state=7, max_depth=None)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    logger.info(f"R^2 on held-out test set: {r2:.3f}")

    # 5. Feature importance (now genuinely data-driven)
    names = ['loudness', 'crest', 'low_e', 'mid_e', 'high_e', 'stereo',
             'bpm', 'centroid', 'delta_loud', 'delta_crest', 'delta_low', 'delta_mid',
             'delta_high', 'delta_stereo']
    sorted_pairs = sorted(zip(names, model.feature_importances_), key=lambda x: -x[1])
    for name, imp in sorted_pairs:
        logger.info(f"  {name:>14s}: {imp:.4f}")

    # 5b. Generate Feature Importance chart
    _plot_feature_importance(sorted_pairs)

    # 6. Persist
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    logger.info(f"Model saved to {MODEL_PATH}")
    return True

if __name__ == '__main__':
    os.environ['DATABASE_URL'] = "postgresql://music_user:music_password@localhost:5433/music_benchmarks"
    train_rf_model()
