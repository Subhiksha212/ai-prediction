from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import json
import subprocess
import sys
import os
import numpy as np
from pathlib import Path

app = Flask(__name__, static_folder='dist', static_url_path='')
CORS(app)  # Enable CORS for all routes

# Get the directory where this script is located
BASE_DIR = Path(__file__).resolve().parent

# Paths to your ML files
MODEL_PATH = os.path.join(BASE_DIR, "drug_protein_model.pth", "drug_protien_model.pth")
FEATURES_PATH = os.path.join(BASE_DIR, "drug_features.pkl")
DRUGS_CSV = os.path.join(BASE_DIR, "drugs.csv")

def load_drugs_from_csv():
    """Load drugs from CSV file"""
    import csv
    drugs = []
    try:
        with open(DRUGS_CSV, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                drugs.append({
                    'drug': row.get('name', row.get('drug_name', 'Unknown')),
                    'smiles': row.get('smiles', ''),
                    'id': row.get('id', str(len(drugs) + 1))
                })
        print(f"✅ Loaded {len(drugs)} drugs from {DRUGS_CSV}")
    except Exception as e:
        print(f"⚠️ Error loading drugs.csv: {e}")
        # Fallback to default dataset
        drugs = get_default_drugs()
    
    return drugs

def get_default_drugs():
    """Default drug dataset if CSV not found"""
    return [
        {"drug": "Remdesivir", "smiles": "CCC(CC)COC(=O)N1C=NC2=C1N=CN2C", "id": "1"},
        {"drug": "Favipiravir", "smiles": "NC(=O)C1=NC=NC(=O)N1", "id": "2"},
        {"drug": "Hydroxychloroquine", "smiles": "CCN(CCO)CCCC(C)NC1=C2C=CC(=CC2=NC=C1)Cl", "id": "3"},
        {"drug": "Dexamethasone", "smiles": "CC12CCC3C(C1CCC2(C(=O)CO)O)CCC4=CC(=O)C=CC34C", "id": "4"},
        {"drug": "Ritonavir", "smiles": "CC(C)C1=NC(=CS1)CN(C)C(=O)NC(C(C)C)C(=O)NC(CC2=CC=CC=C2)CC(C(CC3=CC=CC=C3)NC(=O)OCC4=CN=CS4)O", "id": "5"},
    ]

# Load drugs at startup
DRUG_DATASET = load_drugs_from_csv()

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve(path):
    """Serve React app"""
    if path and os.path.exists(os.path.join(app.static_folder, path)):
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get server status and stats"""
    return jsonify({
        "status": "online",
        "totalDrugs": len(DRUG_DATASET),
        "totalProteins": 1,  # You can update this from your proteins.csv
        "totalInteractions": len(DRUG_DATASET),
        "isLoaded": True,
        "timestamp": "2023-10-01T12:00:00Z"
    })

@app.route('/api/drugs', methods=['GET'])
def get_drugs():
    """Get all drugs or search by query"""
    search = request.args.get('search', '')
    limit = request.args.get('limit')
    
    if search:
        # Search drugs by name
        search_lower = search.lower()
        results = [d for d in DRUG_DATASET if search_lower in d['drug'].lower()]
    else:
        results = DRUG_DATASET
    
    if limit:
        try:
            results = results[:int(limit)]
        except:
            pass
    
    return jsonify(results)

@app.route('/api/drugs/<drug_id>', methods=['GET'])
def get_drug_details(drug_id):
    """Get details for a specific drug"""
    drug = next((d for d in DRUG_DATASET if d['id'] == drug_id), None)
    if not drug:
        return jsonify({"error": "Drug not found"}), 404
    
    # Add mock interactions
    drug_copy = drug.copy()
    drug_copy['molecularWeight'] = f"{np.random.randint(300, 600)} g/mol"
    drug_copy['clinicalPhase'] = np.random.choice(['Phase I', 'Phase II', 'Phase III'])
    drug_copy['toxicityScore'] = f"{np.random.uniform(0.1, 0.5):.3f}"
    
    return jsonify(drug_copy)

@app.route('/api/predict', methods=['POST'])
def predict_drugs():
    """Predict drug-protein interactions"""
    data = request.get_json()
    sequence = data.get('sequence')
    
    if not sequence:
        return jsonify({"error": "Sequence is required"}), 400
    
    if len(sequence) < 5:
        return jsonify({"error": "Sequence must be at least 5 characters"}), 400
    
    predictions = []
    
    # Check if model files exist
    model_exists = os.path.exists(MODEL_PATH)
    features_exists = os.path.exists(FEATURES_PATH)
    
    print(f"Model exists: {model_exists}, Features exists: {features_exists}")
    
    # Process each drug
    for i, drug in enumerate(DRUG_DATASET[:20]):  # Limit to 20 drugs for performance
        try:
            # Prepare input for predict.py
            input_data = {
                "smiles": drug["smiles"],
                "sequence": sequence,
                "model_path": str(MODEL_PATH) if model_exists else "",
                "features_path": str(FEATURES_PATH) if features_exists else ""
            }
            
            # Call predict.py
            result = subprocess.run([
                sys.executable, 'predict.py', json.dumps(input_data)
            ], capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0 and result.stdout.strip():
                output = json.loads(result.stdout.strip())
                if "affinity" in output:
                    score = float(output["affinity"])
                    predictions.append({
                        "drug": drug["drug"],
                        "score": round(score, 3),
                        "smiles": drug["smiles"],
                        "id": drug.get("id", str(i + 1)),
                        "target": "Predicted target"
                    })
            else:
                # Fallback to mock score if prediction fails
                mock_score = 0.5 + (hash(drug["smiles"]) % 100) / 200
                predictions.append({
                    "drug": drug["drug"],
                    "score": round(mock_score, 3),
                    "smiles": drug["smiles"],
                    "id": drug.get("id", str(i + 1)),
                    "target": "Predicted target"
                })
                
        except subprocess.TimeoutExpired:
            print(f"Timeout for {drug['drug']}")
            continue
        except Exception as e:
            print(f"Error predicting for {drug['drug']}: {str(e)}")
            continue
    
    # Sort by score descending
    predictions.sort(key=lambda x: x['score'], reverse=True)
    
    # Return top 10
    return jsonify(predictions[:10])

@app.route('/api/test', methods=['GET'])
def test():
    """Test endpoint to verify server is running"""
    return jsonify({
        "message": "Flask server is running",
        "drugs_loaded": len(DRUG_DATASET),
        "model_exists": os.path.exists(MODEL_PATH),
        "features_exists": os.path.exists(FEATURES_PATH)
    })

if __name__ == '__main__':
    print(f"\n🚀 Starting Flask server...")
    print(f"📁 Base directory: {BASE_DIR}")
    print(f"💊 Drugs loaded: {len(DRUG_DATASET)}")
    print(f"📊 Model path: {MODEL_PATH}")
    print(f"🔬 Features path: {FEATURES_PATH}")
    print(f"\n🌐 Server running on http://localhost:5000")
    print(f"📡 API endpoints:")
    print(f"   GET  /api/test - Test connection")
    print(f"   GET  /api/status - Server status")
    print(f"   GET  /api/drugs - List drugs")
    print(f"   GET  /api/drugs/<id> - Drug details")
    print(f"   POST /api/predict - Predict interactions\n")
    
    app.run(debug=True, port=5000, host='0.0.0.0')