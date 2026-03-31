import cv2
from deepface import DeepFace

# Open webcam (try 0, if not working change to 1)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not detected. Try changing 0 to 1 in VideoCapture.")
    exit()

print("✅ Camera Started Successfully")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("❌ Failed to grab frame")
        break

    try:
        # Analyze emotion
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )

        # Get dominant emotion
        emotion = result[0]['dominant_emotion']

        # Display emotion on screen
        cv2.putText(
            frame,
            f'Emotion: {emotion}',
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    except Exception as e:
        print("Error:", e)

    # Show frame
    cv2.imshow("Real-Time Emotion Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
