import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# 1. ดาวน์โหลดโมเดลตรวจจับช่องคำพูดมังงะจาก Hugging Face
model_path = hf_hub_download(
    repo_id="ogkalu/comic-speech-bubble-detector-yolov8m",
    filename="comic-speech-bubble-detector.pt",
)
model = YOLO(model_path)

# 2. อ่านไฟล์รูปภาพหน้ามังงะ/คอมิก (ตั้งชื่อไฟล์ว่า manga.jpg)
image_path = "manga.jpg"
frame = cv2.imread(image_path)

if frame is None:
    print(f"ไม่พบไฟล์รูปภาพ: {image_path} กรุณาวางรูปหน้ามังงะไว้ในโฟลเดอร์เดียวกัน")
    exit()

# 3. ให้ AI ตรวจจับช่องคำพูด (conf=0.5 คือมั่นใจ 50% ขึ้นไป)
results = model(frame, conf=0.5)

# 4. วาดกรอบสี่เหลี่ยมและเปอร์เซ็นต์ความมั่นใจ
annotated_frame = results[0].plot()

# 5. บันทึกไฟล์ผลลัพธ์และแสดงหน้าต่าง
cv2.imwrite("manga_result.jpg", annotated_frame)
print(f"ตรวจจับเจอทั้งหมด {len(results[0].boxes)} ช่องคำพูด -> บันทึกไว้ที่ manga_result.jpg แล้ว")

cv2.imshow("Manga Speech Bubble Detection", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
