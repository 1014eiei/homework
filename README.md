# Chapter 6 Homework: Manga Speech Bubble Detection

โปรเจกต์ตรวจจับช่องคำพูด (Speech Bubble) ในหน้ามังงะ/คอมิก โดยใช้โมเดล YOLOv8 จาก Hugging Face

- **Model:** `ogkalu/comic-speech-bubble-detector-yolov8m`
- **Input:** ภาพหน้ามังงะ (`manga.jpg`)
- **Output:** ภาพพร้อมกรอบตรวจจับช่องคำพูด (`manga_result.jpg`)

## วิธีติดตั้งและรัน
1. ติดตั้งไลบรารี: `pip install -r requirements.txt`
2. รันโปรแกรม: `python app.py`