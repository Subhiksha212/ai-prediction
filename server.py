from flask import Flask, jsonify, request
import json
import subprocess
import sys

app = Flask(__name__)

# Sample drug dataset (replace with your actual dataset)
DRUG_DATASET = [
    {"drug": "Remdesivir", "smiles": "CCC(CC)COC(=O)[C@H](C)N[P@](=O)(OC[C@H]1O[C@@](C#N)([C@H](O)[C@@H]1O)C1=CC=C2N1N=NN2)OC1=CC=CC=C1"},
    {"drug": "Favipiravir", "smiles": "C1=C(N=C(C(=O)N1)C(=O)N)C(F)(F)F"},
    {"drug": "Hydroxychloroquine", "smiles": "CCN(CCO)CCCC(C)NC1=C2C=CC(=CC2=NC=C1)Cl"},
    {"drug": "Oseltamivir", "smiles": "CCOC(=O)C1=C[C@@H](OC(CC)CC)[C@H](NC(C)=O)[C@@H](N)C1"},
    {"drug": "Lopinavir", "smiles": "CC1=C(C(=CC=C1)C)OCC(=O)NC(CC2=CC=CC=C2)C(CC(CC3=CC=CC=C3)NC(=O)C(C(C)C)N4CCCNC4=O)O"},
    {"drug": "Ritonavir", "smiles": "CC(C)C1=NC(=CS1)CN(C)C(=O)NC(C(C)C)C(=O)NC(CC2=CC=CC=C2)CC(C(CC3=CC=CC=C3)NC(=O)OCC4=CN=CS4)O"},
    {"drug": "Azithromycin", "smiles": "CC[C@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]3O[C@H](C)C[C@@H]([C@H]3O)N(C)C)[C@](C)(O)C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O"},
    {"drug": "Dexamethasone", "smiles": "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO"},
    {"drug": "Ivermectin", "smiles": "CC(C)CC1C(C)C2C3C(C=C4C(C)C(CCC5C(C)C(OC)CC45)OC)C(OC)C(OC)C3C(OC)C(OC)C2C(OC)C(OC)C1OC"},
    {"drug": "Chloroquine", "smiles": "CCN(CC)CCCC(C)NC1=C2C=CC(=CC2=NC=C1)Cl"}
]

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify({
        "status": "online",
        "totalDrugs": len(DRUG_DATASET),
        "totalProteins": 1,  # Placeholder
        "totalInteractions": len(DRUG_DATASET),
        "isLoaded": True,
        "timestamp": "2023-10-01T12:00:00Z"
    })

@app.route('/api/predict', methods=['POST'])
def predict_drugs():
    data = request.get_json()
    sequence = data.get('sequence')
    if not sequence:
        return jsonify({"error": "Sequence is required"}), 400

    predictions = []
    for drug in DRUG_DATASET:
        try:
            # Call predict.py with the drug's SMILES and the sequence
            result = subprocess.run([
                sys.executable, 'predict.py', json.dumps({
                    "smiles": drug["smiles"],
                    "sequence": sequence,
                    "model_path": "path/to/your/model.pth",  # Replace with your model path
                    "features_path": "path/to/your/features.pkl"  # Replace with your features path
                })
            ], capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                output = json.loads(result.stdout.strip())
                if "affinity" in output:
                    predictions.append({
                        "drug": drug["drug"],
                        "score": output["affinity"],  # Assuming affinity is between 0 and 1
                        "smiles": drug["smiles"],
                        "id": str(len(predictions) + 1)
                    })
            else:
                print(f"Error predicting for {drug['drug']}: {result.stderr}")
        except Exception as e:
            print(f"Exception for {drug['drug']}: {str(e)}")

    # Sort by score descending and take top 10
    predictions.sort(key=lambda x: x['score'], reverse=True)
    top_predictions = predictions[:10]

    return jsonify(top_predictions)

if __name__ == '__main__':
    app.run(debug=True, port=5000)