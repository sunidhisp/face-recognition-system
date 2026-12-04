import cv2
import mediapipe as mp
import numpy as np


class FaceFeatureDetector:

    def __init__(self):

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path="face_landmarker.task"
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.face_landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(options)
        )

    # --------------------------------------------------
    # LANDMARK DETECTION
    # --------------------------------------------------

    def detect_landmarks(self, image):

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        result = self.face_landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        face_landmarks = result.face_landmarks[0]

        height, width = image.shape[:2]

        landmarks = []

        for landmark in face_landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            landmarks.append((x, y))

        return landmarks

    # --------------------------------------------------
    # DISTANCE BETWEEN TWO LANDMARKS
    # --------------------------------------------------

    def distance(self, point1, point2):

        return np.linalg.norm(
            np.array(point1) - np.array(point2)
        )

    # --------------------------------------------------
    # EXTRACT FACIAL FEATURES
    # --------------------------------------------------

    def extract_features(self, landmarks):

        if landmarks is None:
            return None

        # -----------------------------
        # IMPORTANT MEDIAPIPE POINTS
        # -----------------------------

        # Left eye
        left_eye_outer = landmarks[33]
        left_eye_inner = landmarks[133]
        left_eye_top = landmarks[159]
        left_eye_bottom = landmarks[145]

        # Right eye
        right_eye_outer = landmarks[263]
        right_eye_inner = landmarks[362]
        right_eye_top = landmarks[386]
        right_eye_bottom = landmarks[374]

        # Nose
        nose_top = landmarks[168]
        nose_tip = landmarks[1]
        nose_left = landmarks[98]
        nose_right = landmarks[327]

        # Mouth
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]
        mouth_top = landmarks[13]
        mouth_bottom = landmarks[14]

        # -----------------------------
        # FACE SIZE REFERENCE
        # -----------------------------

        face_left = landmarks[234]
        face_right = landmarks[454]

        face_width = self.distance(
            face_left,
            face_right
        )

        if face_width == 0:
            return None

        # -----------------------------
        # EYE FEATURES
        # -----------------------------

        left_eye_width = self.distance(
            left_eye_outer,
            left_eye_inner
        )

        right_eye_width = self.distance(
            right_eye_outer,
            right_eye_inner
        )

        left_eye_height = self.distance(
            left_eye_top,
            left_eye_bottom
        )

        right_eye_height = self.distance(
            right_eye_top,
            right_eye_bottom
        )

        eye_to_eye = self.distance(
            left_eye_inner,
            right_eye_inner
        )

        # -----------------------------
        # NOSE FEATURES
        # -----------------------------

        nose_width = self.distance(
            nose_left,
            nose_right
        )

        nose_length = self.distance(
            nose_top,
            nose_tip
        )

        # -----------------------------
        # MOUTH FEATURES
        # -----------------------------

        mouth_width = self.distance(
            mouth_left,
            mouth_right
        )

        mouth_height = self.distance(
            mouth_top,
            mouth_bottom
        )

        # -----------------------------
        # NORMALIZE
        # -----------------------------

        features = {

            "left_eye_width":
                left_eye_width / face_width,

            "right_eye_width":
                right_eye_width / face_width,

            "left_eye_height":
                left_eye_height / face_width,

            "right_eye_height":
                right_eye_height / face_width,

            "eye_to_eye":
                eye_to_eye / face_width,

            "nose_width":
                nose_width / face_width,

            "nose_length":
                nose_length / face_width,

            "mouth_width":
                mouth_width / face_width,

            "mouth_height":
                mouth_height / face_width
        }

        return features



        # --------------------------------------------------
    # NORMALIZED LANDMARK FEATURE VECTOR
    # --------------------------------------------------

    def extract_landmark_vector(self, landmarks):

        if landmarks is None:
            return None

        points = np.array(landmarks, dtype=np.float32)

        # ------------------------------------------
        # Find face bounding box
        # ------------------------------------------

        min_x = np.min(points[:, 0])
        max_x = np.max(points[:, 0])

        min_y = np.min(points[:, 1])
        max_y = np.max(points[:, 1])

        face_width = max_x - min_x
        face_height = max_y - min_y

        if face_width == 0 or face_height == 0:
            return None

        # ------------------------------------------
        # Normalize coordinates
        # ------------------------------------------

        points[:, 0] = (
            points[:, 0] - min_x
        ) / face_width

        points[:, 1] = (
            points[:, 1] - min_y
        ) / face_height

        # ------------------------------------------
        # Flatten
        # ------------------------------------------

        vector = points.flatten()

        return vector

    # --------------------------------------------------
    # DRAW LANDMARKS
    # --------------------------------------------------

    def draw_landmarks(self, image, landmarks):

        if landmarks is None:
            return image

        output = image.copy()

        for x, y in landmarks:

            cv2.circle(
                output,
                (x, y),
                1,
                (0, 255, 0),
                -1
            )

        return output