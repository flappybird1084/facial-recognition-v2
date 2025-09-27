import cv2
import numpy as np
import requests
import io
from PIL import Image
import time

class CameraFaceRecognizer:
    def __init__(self, api_url='http://localhost:5000', threshold=20.0, frame_skip=10):
        """
        Initialize the camera face recognizer
        :param api_url: URL of the Flask API server
        :param threshold: Recognition threshold for face matching
        :param frame_skip: Process every N frames to reduce API calls
        """
        self.api_url = api_url
        self.threshold = threshold
        self.frame_skip = frame_skip
        self.frame_count = 0
        self.last_recognized_names = []

    def capture_and_recognize(self):
        """
        Capture frames from webcam and recognize faces
        Returns a list of recognized names
        """
        # OpenCV capture
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return []

        print("Starting webcam feed. Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1
            
            # Convert BGR to RGB for proper display
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process every N frames to avoid overwhelming the API
            if self.frame_count % self.frame_skip == 0:
                # Convert frame to PIL Image
                pil_image = Image.fromarray(rgb_frame)
                
                # Recognize faces in the frame
                try:
                    recognized_names = self.recognize_faces_in_image(pil_image)
                    
                    # Update the last recognized names
                    self.last_recognized_names = recognized_names
                    
                    # Print recognized names to console
                    print(f"Recognized names: {recognized_names}")
                    
                    # Draw rectangles around faces and label them
                    self.draw_face_boxes(frame, recognized_names)
                    
                except Exception as e:
                    print(f"Error recognizing faces: {e}")
            
            # Display the frame with face boxes and labels
            cv2.imshow('Face Recognition', frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        
        return self.last_recognized_names

    def recognize_faces_in_image(self, pil_image):
        """
        Send image to the API to recognize faces and return names
        """
        # Convert PIL image to bytes
        img_byte_arr = io.BytesIO()
        pil_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        # Prepare files for POST request
        files = {'file': ('image.jpg', img_byte_arr, 'image/jpeg')}
        data = {'threshold': self.threshold}
        
        # Send POST request to API
        response = requests.post(f"{self.api_url}/count_faces_in_room", files=files, data=data)
        
        if response.status_code == 200:
            result = response.json()
            if result.get('success'):
                # Extract recognized names
                recognized_faces = result.get('recognized_faces', [])
                names = [face.get('name', 'Unknown') for face in recognized_faces if face.get('name') != 'Unknown']
                # Remove duplicates while preserving order
                unique_names = list(dict.fromkeys(names))
                return unique_names
            else:
                print(f"API returned failure: {result.get('error', 'Unknown error')}")
        else:
            print(f"API request failed with status {response.status_code}")
        
        return []

    def draw_face_boxes(self, frame, names):
        """
        Draw face boxes and labels on the frame (this is a simplified version)
        Since we don't have bounding box info from the current API, we'll just show names on screen
        """
        # Show recognized names at top of screen
        y_offset = 30
        for i, name in enumerate(names):
            cv2.putText(frame, f"Recognized: {name}", (10, y_offset + i*30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    def get_current_names(self):
        """
        Return the last recognized names
        """
        return self.last_recognized_names


def main():
    # Create instance of the face recognizer
    recognizer = CameraFaceRecognizer(
        api_url='http://localhost:5000',  # Update if your API runs on a different URL/port
        threshold=20.0,                   # Adjust recognition threshold as needed
        frame_skip=15                     # Process every 15th frame (adjust for performance)
    )
    
    print("Make sure the Flask server is running before starting camera recognition.")
    print("Starting camera recognition...")
    
    # Start capturing and recognizing faces
    recognized_names = recognizer.capture_and_recognize()
    
    print(f"Final recognized names: {recognized_names}")


if __name__ == "__main__":
    main()