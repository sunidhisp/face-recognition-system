import os
import cv2
import numpy as np

from database.db import get_connection


FACE_SIZE = (200, 200)


class FaceRecognizer:

    def __init__(self):

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

        self.label_to_user = {}

        self.is_trained = False


    # ---------------------------------
    # Prepare and normalize a face
    # ---------------------------------

    def prepare_face(self, image):

        # Convert to grayscale
        if len(image.shape) == 3:

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        else:

            gray = image


        # Improve lighting
        gray = cv2.equalizeHist(gray)


        # Resize every face to the same size
        gray = cv2.resize(
            gray,
            FACE_SIZE
        )


        return gray


    # ---------------------------------
    # Train LBPH recognizer
    # ---------------------------------

    def train(self):

        connection = get_connection()

        cursor = connection.cursor()


        rows = cursor.execute("""
            SELECT
                face_samples.id,
                face_samples.user_id,
                face_samples.image_path,
                users.name
            FROM face_samples
            JOIN users
                ON users.id = face_samples.user_id
        """).fetchall()


        connection.close()


        # No samples available
        if not rows:

            self.is_trained = False

            return False


        training_faces = []

        training_labels = []

        self.label_to_user = {}


        # ---------------------------------
        # Load every registered face sample
        # ---------------------------------

        for row in rows:

            image_path = row["image_path"]


            if not os.path.exists(image_path):

                continue


            image = cv2.imread(
                image_path
            )


            if image is None:

                continue


            # Normalize the face
            face = self.prepare_face(
                image
            )


            # User ID becomes LBPH label
            user_id = row["user_id"]

            label = int(user_id)


            training_faces.append(
                face
            )

            training_labels.append(
                label
            )


            # Store mapping between LBPH label
            # and actual user
            self.label_to_user[label] = {

                "user_id":
                    user_id,

                "name":
                    row["name"]

            }


        # No valid images
        if not training_faces:

            self.is_trained = False

            return False


        # Train LBPH
        self.recognizer.train(
            training_faces,
            np.array(training_labels)
        )


        self.is_trained = True


        print(
            f"Recognizer trained with "
            f"{len(training_faces)} samples."
        )


        return True


    # ---------------------------------
    # Predict / recognize a face
    # ---------------------------------

    def predict(self, face):

        # Check whether recognizer is trained
        if not self.is_trained:

            return {

                "success": False,

                "error":
                    "Recognizer has not been trained."

            }


        # Prepare the test face
        gray = self.prepare_face(
            face
        )


        # LBPH prediction
        label, distance = \
            self.recognizer.predict(
                gray
            )


        # Print result in terminal
        print(
            f"LBPH prediction -> "
            f"label: {label}, "
            f"distance: {distance:.2f}"
        )


        # ---------------------------------
        # Check whether predicted label
        # belongs to a registered person
        # ---------------------------------

        if label not in self.label_to_user:

            return {

                "success": False,

                "error":
                    "Unknown recognition label."

            }


        # Get user information
        person = self.label_to_user[
            label
        ]


        # ---------------------------------
        # Convert LBPH distance into a
        # normalized project match score
        #
        # Lower distance = better match
        # ---------------------------------

        match_score = max(
            0,
            min(
                100,
                100 - distance
            )
        )


        # ---------------------------------
        # Return recognition result
        # ---------------------------------

        return {

            "success": True,

            "user_id":
                person["user_id"],

            "name":
                person["name"],

            "distance":
                round(
                    float(distance),
                    2
                ),

            "match_score":
                round(
                    float(match_score),
                    2
                )

        }