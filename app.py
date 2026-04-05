"""Valhalla - Flask API Server"""
import os, secrets, sys, logging
from pathlib import Path
from ariadne import load_schema_from_path, make_executable_schema, graphql_sync, snake_case_fallback_resolvers, ObjectType
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

logger = logging.getLogger(__name__)

# Import all core functions from main.py
sys.path.insert(0, str(Path(__file__).parent.parent))
from main import (
    SessionLocal, TrackBenchmark, Genre,
    analyze_audio, get_genre_averages, compare_metrics,
    predict_quality, get_ai_advice
)
import settings

# GraphQL resolvers
def resolve_benchmarks(obj, info, genreId=None):
    db = SessionLocal()
    try:
        query = db.query(TrackBenchmark)
        if genreId: 
            query = query.filter(TrackBenchmark.genre_id == genreId)
        return query.all()
    finally: 
        db.close()

def resolve_comparison(obj, info, genreId, loudness, brightness, crest_factor=None, stereo_correlation=None, low_energy=None, mid_energy=None, high_energy=None):
    db = SessionLocal()
    try:
        avg = get_genre_averages(db, genreId)
        if avg.get('sample_count', 0) == 0: 
            return {"status": "ERROR", "advice": ["Unknown genre"]}
        user = {'crest': crest_factor, 'loudness': loudness, 'low': low_energy, 'mid': mid_energy, 'high': high_energy, 'stereo': stereo_correlation}
        result = compare_metrics(user, avg)
        return {'status': 'OK', 'diffs': result['diffs'], 'targets': result['target'], 'advice': result['advice']}
    finally: 
        db.close()

query = ObjectType("Query")
query.set_field("benchmarks", resolve_benchmarks)
query.set_field("compareMix", resolve_comparison)

schema_path = os.path.join(os.path.dirname(__file__), "schema.graphql")
type_defs = load_schema_from_path(schema_path)
schema = make_executable_schema(type_defs, query, snake_case_fallback_resolvers)

app = Flask(__name__, static_folder='src/static', static_url_path='/static')
CORS(app)
app.config['UPLOAD_FOLDER'] = '/tmp/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return send_from_directory('src/static', 'index.html')

@app.route('/health')
def health():
    return 'OK', 200

@app.route("/graphql", methods=["POST"])
def graphql_server():
    data = request.get_json()
    success, result = graphql_sync(schema, data, context_value=request, debug=app.debug)
    return jsonify(result), 200 if success else 400

@app.route('/api/analyze', methods=['POST'])
def analyze_track():
    """Analyze uploaded audio file"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    
    file = request.files['file']
    genre_id = request.form.get('genre_id', type=int)
    
    if file.filename == '' or not genre_id:
        return jsonify({'error': 'File and genre required'}), 400

    # Save temp file
    filename = secrets.token_hex(8) + ".mp3"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        # Analyze audio
        metrics = analyze_audio(filepath)
        if not metrics:
            return jsonify({'error': 'Analysis failed'}), 500

        # Get genre averages
        db = SessionLocal()
        try:
            avgs = get_genre_averages(db, genre_id)
            genre = db.query(Genre).filter(Genre.id == genre_id).first()
            genre_name = genre.name if genre else f"Genre {genre_id}"
        finally:
            db.close()

        if avgs['sample_count'] == 0:
            return jsonify({'error': 'No benchmarks. Run: python main.py init'}), 404

        # Compare metrics
        user_input = {
            'crest': metrics['crest_factor'], 'loudness': metrics['loudness_rms'],
            'low': metrics['low_energy'], 'mid': metrics['mid_energy'],
            'high': metrics['high_energy'], 'stereo': metrics['stereo_correlation']
        }
        comparison = compare_metrics(user_input, avgs)
        
        # ML quality score (aligned with genre targets)
        quality = predict_quality(metrics, avgs, comparison['diffs'])

        # Get AI advice
        ai_advice = get_ai_advice(metrics, avgs, comparison['diffs'], genre_name, quality.get('overall'))
        comparison['advice'] = ai_advice
        
        return jsonify({
            'metrics': metrics,
            'advice': ai_advice,
            'quality': quality.get('overall', 0),
            'quality_details': quality.get('dimensions', {}),
            'ml_used': quality.get('ml_used', False),
            'genre_name': genre_name,
            'benchmark_count': avgs['sample_count'],
            'targets': avgs,
            'diffs': comparison.get('diffs', {})
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

if __name__ == '__main__':
    print(f"🚀 Server: http://{settings.SERVER_HOST}:{settings.SERVER_PORT}")
    app.run(host=settings.SERVER_HOST, port=settings.SERVER_PORT, debug=True)
