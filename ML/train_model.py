import os, sys, logging, pickle
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).parent))
from main import SessionLocal, TrackBenchmark, get_genre_averages, _predict_quality_heuristic, _db_delta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent / "rf_model.pkl"
SCALER_PATH = Path(__file__).parent / "rf_scaler.pkl"

def train_rf_model():
    logger.info("Fetching REAL data from PostgreSQL DB for ML training (using context deltas)...")
    db = SessionLocal()
    tracks = db.query(TrackBenchmark).all()
    
    if len(tracks) < 10:
        logger.error("Not enough data in DB.")
        return False
        
    X_list, y_list = [], []
    genre_targets = {t.genre_id: get_genre_averages(db, t.genre_id) for t in tracks}
    
    for t in tracks:
        metrics = {
            'loudness_rms': t.loudness_rms, 'crest_factor': t.crest_factor,
            'low_energy': t.low_energy, 'mid_energy': t.mid_energy, 
            'high_energy': t.high_energy, 'stereo_correlation': t.stereo_correlation,
            'spectral_centroid': t.spectral_centroid, 'bpm': t.bpm
        }
        
        try:
            targets = genre_targets[t.genre_id]
            quality_data = _predict_quality_heuristic(metrics, targets)
            base_y = quality_data['overall']
            
            tgt = targets or {}
            
            m_loud = t.loudness_rms or 0.1
            m_crest = t.crest_factor or 12.0
            m_low = t.low_energy or 0.3
            m_mid = t.mid_energy or 0.5
            m_high = t.high_energy or 0.2
            m_stereo = t.stereo_correlation or 0.6
            m_bpm = t.bpm or 120.0
            m_cent = t.spectral_centroid or 2000.0

            # Absolute honest contextual features -> Model learns how deviations affect quality
            loud_db = abs(_db_delta(m_loud, tgt.get('avg_loudness') or 0.0))
            crest_delta = abs(m_crest - (tgt.get('avg_crest') or 0.0))
            low_delta = abs(m_low - (tgt.get('avg_low') or 0.0))
            mid_delta = abs(m_mid - (tgt.get('avg_mid') or 0.0))
            high_delta = abs(m_high - (tgt.get('avg_high') or 0.0))
            stereo_delta = abs(m_stereo - (tgt.get('avg_stereo') or 0.0))

            real_metrics = [
                m_loud, m_crest, m_low, m_mid, m_high, m_stereo, m_bpm, m_cent,
                loud_db, crest_delta, low_delta, mid_delta, high_delta, stereo_delta
            ]
            
            X_list.append(real_metrics)
            y_list.append(base_y)
        except Exception as e:
            continue
            
    db.close()
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=7)
    
    model = RandomForestRegressor(n_estimators=300, random_state=7, max_depth=None)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    score = r2_score(y_test, y_pred)
    logger.info(f"Model trained purely on REAL metrics + Context Deltas. Blind test R^2 Score: {score:.3f}")
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
        
    return True

if __name__ == '__main__':
    os.environ['DATABASE_URL'] = "postgresql://music_user:music_password@localhost:5433/music_benchmarks"
    train_rf_model()
