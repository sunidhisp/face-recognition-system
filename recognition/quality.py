import cv2
import numpy as np


class ImageQualityAnalyzer:

    def calculate_sharpness(self, face):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        # Variance of Laplacian
        # Higher value generally means a sharper image
        variance = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        return variance


    def calculate_brightness(self, face):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        return float(np.mean(gray))


    def calculate_contrast(self, face):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        return float(np.std(gray))


    def normalize_sharpness(self, value):

        # Project-defined scoring range
        # 0     -> very blurry
        # 300+  -> very sharp

        score = (value / 300) * 100

        return max(
            0,
            min(score, 100)
        )


    def normalize_brightness(self, value):

        # Ideal brightness range
        ideal = 128

        difference = abs(
            value - ideal
        )

        score = 100 - (
            difference / 128 * 100
        )

        return max(
            0,
            min(score, 100)
        )


    def normalize_contrast(self, value):

        # Around 50 is considered a good
        # contrast level for this project

        score = (value / 50) * 100

        return max(
            0,
            min(score, 100)
        )


    def analyze_face(self, face):

        sharpness_raw = self.calculate_sharpness(
            face
        )

        brightness_raw = self.calculate_brightness(
            face
        )

        contrast_raw = self.calculate_contrast(
            face
        )


        sharpness_score = self.normalize_sharpness(
            sharpness_raw
        )

        brightness_score = self.normalize_brightness(
            brightness_raw
        )

        contrast_score = self.normalize_contrast(
            contrast_raw
        )


        overall_score = (
            sharpness_score * 0.40
            +
            brightness_score * 0.30
            +
            contrast_score * 0.30
        )


        return {

            "sharpness": round(
                sharpness_score,
                2
            ),

            "brightness": round(
                brightness_score,
                2
            ),

            "contrast": round(
                contrast_score,
                2
            ),

            "overall": round(
                overall_score,
                2
            )
        }


    def analyze_image(self, image, faces):

        if len(faces) == 0:

            return {
                "sharpness": 0,
                "brightness": 0,
                "contrast": 0,
                "overall": 0
            }


        quality_results = []


        for (x, y, w, h) in faces:

            face = image[
                y:y + h,
                x:x + w
            ]


            if face.size == 0:
                continue


            result = self.analyze_face(
                face
            )

            quality_results.append(
                result
            )


        if not quality_results:

            return {
                "sharpness": 0,
                "brightness": 0,
                "contrast": 0,
                "overall": 0
            }


        # Average the results when
        # multiple faces are detected

        return {

            "sharpness": round(
                np.mean([
                    r["sharpness"]
                    for r in quality_results
                ]),
                2
            ),

            "brightness": round(
                np.mean([
                    r["brightness"]
                    for r in quality_results
                ]),
                2
            ),

            "contrast": round(
                np.mean([
                    r["contrast"]
                    for r in quality_results
                ]),
                2
            ),

            "overall": round(
                np.mean([
                    r["overall"]
                    for r in quality_results
                ]),
                2
            )
        }