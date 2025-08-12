from ultralytics import YOLO
import cv2

model = YOLO('yolo11n.pt')

video_path = ('./walking.avi')
cap = cv2.VideoCapture(video_path)

class_names = model.names

person_class_id =None
for class_id, name in class_names.items():
    if name.lower() in ['person', 'human', 'people']:
        person_class_id = class_id
        break

if person_class_id is None:
    print(" 모델이 '사람' 클래스를 포함하고 있지 않습니다")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if cls == person_class_id:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"{class_names[cls]}: {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
    cv2.imshow('YOLO Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()