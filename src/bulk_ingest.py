import os
import sys
import time
import tempfile
import requests
import logging
from tqdm import tqdm
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from main import SessionLocal, Genre, TrackBenchmark, analyze_audio

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger('deezer_ingest')

def get_genres():
    url = "https://api.deezer.com/genre"
    response = requests.get(url)
    response.raise_for_status()

    return [g for g in response.json().get('data', []) if g['id'] > 0]

def ingest_deezer(limit_per_genre=30):
    db = SessionLocal()
    
    try:
        genres = get_genres()
        logger.info(f"Found {len(genres)} genres on Deezer.")
    except Exception as e:
        logger.error(f"Error fetching genres: {e}")
        return
    
    for genre_data in genres:
        genre_id = genre_data['id']
        genre_name = genre_data['name']
        
        # Check if genre exists in our DB, if not - create it
        db_genre = db.query(Genre).filter(Genre.name == genre_name).first()
        if not db_genre:
            db_genre = Genre(name=genre_name)
            db.add(db_genre)
            db.commit()
            db.refresh(db_genre)
            
        logger.info(f"\n🎧 Scraping genre: {genre_name}")
        
        # Get charts (most popular tracks) for this genre
        chart_url = f"https://api.deezer.com/chart/{genre_id}/tracks?limit={limit_per_genre}"
        try:
            curr_chart = requests.get(chart_url).json()
            tracks = curr_chart.get('data', [])
        except Exception as e:
            logger.error(f"Failed to get chart for {genre_name}: {e}")
            continue
            
        for track in tqdm(tracks, desc=genre_name):
            d_id = str(track['id'])
            preview_url = track.get('preview')
            
            if not preview_url:
                continue
                
            # Check if track is already in the database (duplicate protection)
            exists = db.query(TrackBenchmark).filter(TrackBenchmark.deezer_id == d_id).first()
            if exists:
                continue
                
            temp_path = None
            try:
                audio_data = requests.get(preview_url, timeout=10).content
                with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tf:
                    tf.write(audio_data)
                    temp_path = tf.name
                
                metrics = analyze_audio(temp_path, duration=30)
                
                os.remove(temp_path)
                
                if not metrics:
                    continue
                    
                new_benchmark = TrackBenchmark(
                    genre_id=db_genre.id,
                    deezer_id=d_id,
                    preview_url=preview_url,
                    title=track['title'],
                    artist=track['artist']['name'],
                    bpm=metrics['bpm'],
                    key=metrics['key'],
                    loudness_rms=metrics['loudness_rms'],
                    spectral_centroid=metrics['spectral_centroid'],
                    crest_factor=metrics['crest_factor'],
                    low_energy=metrics['low_energy'],
                    mid_energy=metrics['mid_energy'],
                    high_energy=metrics['high_energy'],
                    stereo_correlation=metrics['stereo_correlation']
                )
                db.add(new_benchmark)
                db.commit()
                
            except Exception as e:
                logger.error(f"Error processing {track['title']}: {e}")
                db.rollback()
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
                
        time.sleep(1)

    db.close()
    logger.info("✅ Deezer data ingestion and analysis complete.")

if __name__ == '__main__':
    ingest_deezer()