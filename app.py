from flask import Flask, render_template, request, jsonify
from utils.enroll_verify import enroll, verify
import os
import uuid
from datetime import datetime

app = Flask(__name__)

# Ensure templates folder exists
if not os.path.exists("templates"):
    os.makedirs("templates")

# Ensure preprocessed folder exists
if not os.path.exists("preprocessed"):
    os.makedirs("preprocessed")

@app.route("/")
def home():
    return render_template("index.html")

# Route to enroll a user
@app.route("/enroll", methods=["POST"])
def enroll_user():
    try:
        username = request.form.get("username", "").strip()
        file = request.files.get("file")
        
        if not username:
            return jsonify({
                "success": False,
                "message": "Username is required"
            }), 400
            
        if not file or file.filename == "":
            return jsonify({
                "success": False,
                "message": "No file uploaded"
            }), 400
        
        # Generate unique filename to avoid conflicts
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"{username}_{uuid.uuid4().hex[:8]}{file_extension}"
        filepath = os.path.join("preprocessed", unique_filename)
        
        # Save file
        file.save(filepath)
        
        # Enroll user
        enroll(username, filepath)
        
        return jsonify({
            "success": True,
            "message": f"User '{username}' enrolled successfully!",
            "username": username,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Error enrolling user: {str(e)}"
        }), 500

# Route to verify a signature
@app.route("/verify", methods=["POST"])
def verify_user():
    try:
        username = request.form.get("username", "").strip()
        file = request.files.get("file")
        
        if not username:
            return jsonify({
                "success": False,
                "message": "Username is required"
            }), 400
            
        if not file or file.filename == "":
            return jsonify({
                "success": False,
                "message": "No file uploaded"
            }), 400
        
        # Generate unique filename to avoid conflicts
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"verify_{username}_{uuid.uuid4().hex[:8]}{file_extension}"
        filepath = os.path.join("preprocessed", unique_filename)
        
        # Save file
        file.save(filepath)
        
        # Verify signature
        is_genuine, confidence, details = verify(username, filepath)
        
        return jsonify({
            "success": True,
            "is_genuine": bool(is_genuine),  # Ensure it's a proper boolean
            "confidence": float(confidence),  # Ensure it's a proper float
            "details": str(details),  # Additional verification details
            "message": f"Result: {'Genuine' if is_genuine else 'Forged'} | Confidence: {confidence*100:.1f}%",
            "username": username,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Error verifying signature: {str(e)}"
        }), 500

# Health check endpoint
@app.route("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "Signature Verification System"
    })

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
