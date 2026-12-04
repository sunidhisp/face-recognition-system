import cv2


class FaceDetector:

    def __init__(self):

        # Face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        # Eye detector
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_eye.xml"
        )

        # Smile/mouth detector
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_smile.xml"
        )

    def detect_faces(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(120, 120)
        )

        return faces

    def detect_features(self, face_image):

        gray = cv2.cvtColor(
            face_image,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.equalizeHist(gray)

        eyes = self.eye_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(20, 20)
        )

        smiles = self.smile_cascade.detectMultiScale(
            gray,
            scaleFactor=1.7,
            minNeighbors=15,
            minSize=(30, 20)
        )

        return {
            "eyes": eyes,
            "smiles": smiles
        }

    def draw_faces(self, image, faces):

        result = image.copy()

        for index, (x, y, w, h) in enumerate(
            faces,
            start=1
        ):

            # Face rectangle
            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                result,
                f"Face {index}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Crop face
            face_region = result[
                y:y + h,
                x:x + w
            ]

            features = self.detect_features(
                face_region
            )

            # Draw eyes
            for (ex, ey, ew, eh) in features["eyes"]:

                cv2.rectangle(
                    result,
                    (x + ex, y + ey),
                    (x + ex + ew, y + ey + eh),
                    (255, 0, 0),
                    2
                )

            # Draw mouth/smile
            for (sx, sy, sw, sh) in features["smiles"]:

                cv2.rectangle(
                    result,
                    (x + sx, y + sy),
                    (x + sx + sw, y + sy + sh),
                    (0, 0, 255),
                    2
                )

        return result