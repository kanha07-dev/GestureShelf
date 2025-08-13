import cv2
from deepface import DeepFace
import time

class RealtimeFaceAnalyzer:
    def __init__(self, webcam_index=0, detection_interval_seconds=2,
                 min_face_width_pixels=150, max_face_width_pixels=350):
        self.webcam_index = webcam_index
        self.detection_interval = detection_interval_seconds
        self.min_face_width_threshold = min_face_width_pixels
        self.max_face_width_threshold = max_face_width_pixels
        self.cap = None
        self.last_detection_time = 0
        self.latest_analysis_results = None

        # Emotion → Book mapping
        self.book_suggestions = {
            "happy": "The Happiness Project – Gretchen Rubin",
            "sad": "The Fault in Our Stars – John Green",
            "angry": "The Art of War – Sun Tzu",
            "fear": "Daring Greatly – Brené Brown",
            "surprise": "Big Magic – Elizabeth Gilbert",
            "neutral": "Sapiens – Yuval Noah Harari",
            "disgust": "Clean Code – Robert C. Martin",
            "contempt": "Thinking, Fast and Slow – Daniel Kahneman"
        }

    def _initialize_camera(self):
        self.cap = cv2.VideoCapture(self.webcam_index)
        if not self.cap.isOpened():
            print(f"Error: Could not open webcam at index {self.webcam_index}.")
            return False
        print("Webcam opened successfully. Press 'q' to quit.")
        return True

    def _analyze_frame_with_deepface(self, frame):
        try:
            analysis_results = DeepFace.analyze(
                img_path=frame,
                actions=['age', 'emotion'],
                enforce_detection=True
            )
            return analysis_results
        except ValueError:
            return None
        except Exception as e:
            print(f"DeepFace error: {e}")
            return None

    def _draw_annotations(self, frame, analysis_data):
        if analysis_data:
            for face_data in analysis_data:
                dominant_emotion = face_data.get('dominant_emotion', 'N/A').lower()
                age = face_data.get('age', 'N/A')
                
                region = face_data.get('region', {})
                x, y, w, h = region.get('x', 0), region.get('y', 0), region.get('w', 0), region.get('h', 0)

                bbox_color = (0, 255, 0)
                distance_message = "Optimal Distance"

                if w < self.min_face_width_threshold:
                    bbox_color = (0, 0, 255)
                    distance_message = "Too Far! Move Closer."
                elif w > self.max_face_width_threshold:
                    bbox_color = (0, 0, 255)
                    distance_message = "Too Close! Move Back."

                cv2.rectangle(frame, (x, y), (x + w, y + h), bbox_color, 2)

                # Prepare info text
                text_age_emotion = f"Age: {age}, Emotion: {dominant_emotion.capitalize()}"
                book_suggestion = self.book_suggestions.get(dominant_emotion, "No suggestion available")
                text_book = f"Book: {book_suggestion}"

                text_y_age_emotion = y - 30 if y - 30 > 10 else y + h + 20
                text_y_distance = text_y_age_emotion + 25
                text_y_book = text_y_distance + 25

                cv2.putText(frame, text_age_emotion, (x, text_y_age_emotion), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(frame, distance_message, (x, text_y_distance), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, text_book, (x, text_y_book), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        return frame

    def run(self):
        if not self._initialize_camera():
            return

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            current_time = time.time()
            if current_time - self.last_detection_time >= self.detection_interval:
                temp_results = self._analyze_frame_with_deepface(frame.copy())
                if temp_results is not None:
                    self.latest_analysis_results = temp_results
                else:
                    self.latest_analysis_results = None
                self.last_detection_time = current_time

            annotated_frame = self._draw_annotations(frame.copy(), self.latest_analysis_results)
            cv2.imshow('Emotion + Book Suggestion', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    analyzer = RealtimeFaceAnalyzer(
        webcam_index=0,
        detection_interval_seconds=2,
        min_face_width_pixels=150,
        max_face_width_pixels=350
    )
    analyzer.run()
