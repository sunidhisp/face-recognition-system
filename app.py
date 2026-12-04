import os
import cv2
import numpy as np

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from recognition.detector import FaceDetector
from recognition.quality import ImageQualityAnalyzer

from database.db import initialize_database
from recognition.recognizer import FaceRecognizer
from recognition.face_features import FaceFeatureDetector


from database.db import (
    initialize_database,
    get_connection
)

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg"
}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

detector = FaceDetector()
quality_analyzer = ImageQualityAnalyzer()
recognizer = FaceRecognizer()
feature_detector = FaceFeatureDetector()


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


@app.route("/")
def index():
    return render_template("index.html")

@app.route('/live')
def live():
    return render_template('live.html')

@app.route("/features")
def features_page():
    return render_template("features.html")


@app.route("/detect", methods=["POST"])
def detect():

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "error": "No image selected"
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Only JPG, JPEG and PNG files are allowed"
        }), 400

    filename = secure_filename(file.filename)

    input_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(input_path)

    image = cv2.imread(input_path)

    if image is None:
        return jsonify({
            "success": False,
            "error": "Unable to read image"
        }), 400


    faces = detector.detect_faces(image)

    result = detector.draw_faces(
            image,
            faces
        )

    quality = quality_analyzer.analyze_image(
    image,
    faces
)

    output_filename = "detected_" + filename

    output_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        output_filename
    )

    cv2.imwrite(
        output_path,
        result
    )

    height, width = image.shape[:2]

    face_data = []

    for index, (x, y, w, h) in enumerate(
        faces,
        start=1
    ):

        face_data.append({
            "face_number": index,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h)
        })

    return jsonify({
    "success": True,

    "faces_detected": len(faces),

    "image_width": width,

    "image_height": height,

    "result_image": f"/uploads/{output_filename}",

    "faces": face_data,

    "quality": quality
})

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "GET":
        return render_template("register.html")


    # -----------------------------
    # Validate name
    # -----------------------------

    name = request.form.get("name", "").strip()

    if not name:

        return jsonify({
            "success": False,
            "error": "Please enter a name."
        }), 400


    # -----------------------------
    # Validate image
    # -----------------------------

    if "image" not in request.files:

        return jsonify({
            "success": False,
            "error": "Please select an image."
        }), 400


    file = request.files["image"]


    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "Please select an image."
        }), 400


    if not allowed_file(file.filename):

        return jsonify({
            "success": False,
            "error":
                "Only JPG, JPEG and PNG files are allowed."
        }), 400


    # -----------------------------
    # Save uploaded image
    # -----------------------------

    filename = secure_filename(
        "register_" + file.filename
    )

    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(image_path)


    # -----------------------------
    # Read image
    # -----------------------------

    image = cv2.imread(image_path)


    if image is None:

        return jsonify({
            "success": False,
            "error": "Unable to read the uploaded image."
        }), 400


    # -----------------------------
    # Detect faces
    # -----------------------------

    faces = detector.detect_faces(image)


    if len(faces) == 0:

        return jsonify({
            "success": False,
            "error": "No face detected in the image."
        }), 400


    if len(faces) > 1:

        return jsonify({
            "success": False,
            "error":
                "Please upload an image containing only one face."
        }), 400


    # -----------------------------
    # Crop face
    # -----------------------------

    x, y, w, h = faces[0]

    face = image[
        y:y + h,
        x:x + w
    ]


    if face.size == 0:

        return jsonify({
            "success": False,
            "error": "Unable to extract the face."
        }), 400


    # -----------------------------
    # Resize face
    # -----------------------------

    face = cv2.resize(
        face,
        (200, 200)
    )


    # -----------------------------
    # Create database connection
    # -----------------------------

    connection = get_connection()

    cursor = connection.cursor()


    # -----------------------------
    # Check whether user exists
    # -----------------------------

    existing_user = cursor.execute(
        """
        SELECT id
        FROM users
        WHERE LOWER(name) = LOWER(?)
        LIMIT 1
        """,
        (name,)
    ).fetchone()


    if existing_user:

        # Existing person
        user_id = existing_user["id"]

        message = (
            f"New face sample added "
            f"for {name}."
        )

    else:

        # New person
        cursor.execute(
            """
            INSERT INTO users (name)
            VALUES (?)
            """,
            (name,)
        )

        user_id = cursor.lastrowid

        message = (
            f"{name} registered successfully."
        )


    # -----------------------------
    # Save face sample
    # -----------------------------

    sample_filename = secure_filename(
        f"face_{user_id}_{os.urandom(4).hex()}.jpg"
    )

    sample_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        sample_filename
    )


    cv2.imwrite(
        sample_path,
        face
    )


    # -----------------------------
    # Store sample in database
    # -----------------------------

    cursor.execute(
        """
        INSERT INTO face_samples
        (user_id, image_path)
        VALUES (?, ?)
        """,
        (
            user_id,
            sample_path
        )
    )


    connection.commit()


    # Count samples
    sample_count = cursor.execute(
        """
        SELECT COUNT(*)
        FROM face_samples
        WHERE user_id = ?
        """,
        (user_id,)
    ).fetchone()[0]


    connection.close()


    return jsonify({

        "success": True,

        "message": message,

        "name": name,

        "sample_count":
            sample_count

    })

@app.route("/analyze-features", methods=["POST"])
def analyze_features():

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "No image received."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    # Read uploaded image
    file_bytes = file.read()

    image_array = np.frombuffer(
        file_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return jsonify({
            "success": False,
            "error": "Unable to read image."
        }), 400

    # Detect facial landmarks
    landmarks = feature_detector.detect_landmarks(
        image
    )

    if landmarks is None:
        return jsonify({
            "success": False,
            "error": "No face detected."
        }), 400

    # Extract facial measurements
    features = feature_detector.extract_features(
        landmarks
    )

    if features is None:
        return jsonify({
            "success": False,
            "error": "Unable to extract facial features."
        }), 400

    # Return landmark coordinates + features
    return jsonify({
        "success": True,
        "landmark_count": len(landmarks),
        "landmarks": [
            {
                "x": x,
                "y": y
            }
            for x, y in landmarks
        ],
        "features": features
    })

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    from flask import send_from_directory

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


@app.route("/train", methods=["POST"])
def train_recognizer():

    success = recognizer.train()

    if not success:

        return jsonify({
            "success": False,
            "error": "No valid face samples found."
        }), 400


    return jsonify({

        "success": True,

        "message":
            "Face recognizer trained successfully."

    })

@app.route("/recognize", methods=["POST"])
def recognize():

    if not recognizer.is_trained:

        success = recognizer.train()

        if not success:

            return jsonify({
                "success": False,
                "error":
                    "No registered faces available."
            }), 400


    if "image" not in request.files:

        return jsonify({
            "success": False,
            "error": "No image uploaded."
        }), 400


    file = request.files["image"]


    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400


    if not allowed_file(file.filename):

        return jsonify({
            "success": False,
            "error":
                "Only JPG, JPEG and PNG files are allowed."
        }), 400


    filename = secure_filename(
        "recognize_" + file.filename
    )


    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )


    file.save(image_path)


    image = cv2.imread(image_path)


    if image is None:

        return jsonify({
            "success": False,
            "error":
                "Unable to read image."
        }), 400


    faces = detector.detect_faces(
        image
    )


    if len(faces) == 0:

        return jsonify({
            "success": False,
            "error":
                "No face detected."
        }), 400


    results = []

    result_image = image.copy()


    for index, (x, y, w, h) in enumerate(
        faces,
        start=1
    ):

        face = image[
            y:y + h,
            x:x + w
        ]

        landmarks = feature_detector.detect_landmarks(face)

        features = None

        if landmarks is not None:
            features = feature_detector.extract_features(landmarks)


        prediction = recognizer.predict(face)

        if prediction["success"]:
                    name = prediction["name"]
        
                    distance = prediction["distance"]
        
                    match_score = prediction["match_score"]
        
        else:
        
                    name = "Unknown"
        
                    distance = 999
        
                    


        # Recognition threshold
        # LBPH distance threshold
        # Lower distance = better match

        LBPH_THRESHOLD = 70


        if distance <= LBPH_THRESHOLD:

            status = "MATCH"

        else:

            status = "UNKNOWN"

            name = "Unknown"

            
        


        # Draw rectangle

        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )


        # Display name

        label = (
            f"{name} "
            f"Distance: {distance:.1f}"
            )


        cv2.putText(
            result_image,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


        results.append({

            "face_number":
                index,

            "name":
                name,

            "distance": distance,

            "match_score": match_score,

            "status":
                status,

            "x":
                int(x),

            "y":
                int(y),

            "width":
                int(w),

            "height":
                int(h),

            "landmarks_detected":
            landmarks is not None,

            "feature_count":
            len(features) if features else 0

        })


    output_filename = (
        "recognized_" +
        secure_filename(file.filename)
    )


    output_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        output_filename
    )


    cv2.imwrite(
        output_path,
        result_image
    )


    return jsonify({

        "success": True,

        "faces_detected":
            len(faces),

        "result_image":
            f"/uploads/{output_filename}",

        "results":
            results

    })

@app.route("/recognize-live", methods=["POST"])
def recognize_live():

    # -----------------------------
    # Check image
    # -----------------------------

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "No camera frame received."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "message": "Empty camera frame."
        }), 400


    # -----------------------------
    # Read image directly
    # -----------------------------

    file_bytes = file.read()

    image_array = np.frombuffer(
        file_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return jsonify({
            "success": False,
            "message": "Unable to read camera frame."
        }), 400


    # -----------------------------
    # Make sure recognizer is trained
    # -----------------------------

    if not recognizer.is_trained:

        success = recognizer.train()

        if not success:
            return jsonify({
                "success": False,
                "message": "No registered faces available."
            }), 400


    # -----------------------------
    # Detect faces
    # -----------------------------

    faces = detector.detect_faces(image)


    if len(faces) == 0:

        return jsonify({
            "success": True,
            "faces_detected": 0,
            "results": []
        })


    results = []


    # -----------------------------
    # Recognize each face
    # -----------------------------

    for index, (x, y, w, h) in enumerate(
        faces,
        start=1
    ):

        face = image[
            y:y + h,
            x:x + w
        ]


        prediction = recognizer.predict(face)


        if prediction["success"]:

            name = prediction["name"]
            distance = prediction["distance"]
            match_score = prediction["match_score"]

        else:

            name = "Unknown"
            distance = 999
            match_score = 0


        # -----------------------------
        # LBPH threshold
        # -----------------------------

        LBPH_THRESHOLD = 70


        if distance <= LBPH_THRESHOLD:

            status = "MATCH"

        else:

            status = "UNKNOWN"
            name = "Unknown"
            match_score = 0


        results.append({

            "face_number": index,

            "name": name,

            "distance": distance,

            "match_score": match_score,

            "status": status,

            "x": int(x),

            "y": int(y),

            "width": int(w),

            "height": int(h)

        })


    # -----------------------------
    # Return result
    # -----------------------------

    return jsonify({

        "success": True,

        "faces_detected": len(faces),

        "results": results

    })

@app.route("/delete-sample/<int:sample_id>", methods=["DELETE"])
def delete_sample(sample_id):

    connection = get_connection()
    cursor = connection.cursor()

    # Find the sample
    sample = cursor.execute(
        """
        SELECT image_path
        FROM face_samples
        WHERE id = ?
        """,
        (sample_id,)
    ).fetchone()

    if not sample:

        connection.close()

        return jsonify({
            "success": False,
            "error": "Face sample not found."
        }), 404


    # Delete the image file
    image_path = sample["image_path"]

    if os.path.exists(image_path):

        os.remove(image_path)


    # Delete database record
    cursor.execute(
        """
        DELETE FROM face_samples
        WHERE id = ?
        """,
        (sample_id,)
    )


    connection.commit()

    connection.close()


    return jsonify({

        "success": True,

        "message":
            "Face sample deleted successfully."

    })

@app.route("/samples/<int:user_id>")
def get_samples(user_id):

    connection = get_connection()
    cursor = connection.cursor()

    user = cursor.execute(
        """
        SELECT id, name
        FROM users
        WHERE id = ?
        """,
        (user_id,)
    ).fetchone()

    if not user:

        connection.close()

        return jsonify({
            "success": False,
            "error": "User not found."
        }), 404


    samples = cursor.execute(
        """
        SELECT id, image_path, created_at
        FROM face_samples
        WHERE user_id = ?
        ORDER BY id
        """,
        (user_id,)
    ).fetchall()


    connection.close()


    return jsonify({

        "success": True,

        "user_id": user["id"],

        "name": user["name"],

        "samples": [

            {
                "id": sample["id"],

                "image":
                    "/" + sample["image_path"].replace("\\", "/"),

                "created_at":
                    sample["created_at"]
            }

            for sample in samples

        ]

    })

@app.route("/users")
def get_users():

    connection = get_connection()
    cursor = connection.cursor()

    users = cursor.execute(
        """
        SELECT
            users.id,
            users.name,
            COUNT(face_samples.id) AS sample_count
        FROM users
        LEFT JOIN face_samples
            ON users.id = face_samples.user_id
        GROUP BY users.id
        ORDER BY users.name
        """
    ).fetchall()

    connection.close()


    return jsonify({

        "success": True,

        "users": [

            {
                "id": user["id"],

                "name": user["name"],

                "sample_count":
                    user["sample_count"]
            }

            for user in users

        ]

    })

@app.route("/recognize")
def recognize_page():

    return render_template(
        "recognize.html"
    )

initialize_database()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )