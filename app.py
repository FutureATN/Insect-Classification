import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import os

# ตั้งค่าหน้าเว็บ
st.set_page_config(page_title="Mango Pest Detection", page_icon="🥭", layout="wide")

st.title("🥭 ระบบตรวจจับแมลงศัตรูมะม่วง (Mango Pest Detection)")
st.write("อัปโหลดรูปภาพเพื่อตรวจจับแมลงด้วยโมเดล YOLOv12 ที่เราเพิ่งเทรนเสร็จ!")

# โหลดโมเดล
@st.cache_resource
def load_model():
    model_path = "best.pt"
    if not os.path.exists(model_path):
        st.error(f"ไม่พบไฟล์โมเดลที่: {model_path} กรุณาตรวจสอบว่าเทรนเสร็จสมบูรณ์แล้ว")
        return None
    return YOLO(model_path)

model = load_model()

# อัปโหลดไฟล์รูปภาพ
uploaded_file = st.file_uploader("อัปโหลดรูปภาพ (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # อ่านรูปภาพจากไฟล์ที่อัปโหลด
    image = Image.open(uploaded_file)
    st.image(image, caption="รูปภาพต้นฉบับ", use_container_width=True)
    
    if st.button("🔍 ตรวจจับแมลง", type="primary"):
        with st.spinner('กำลังประมวลผล...'):
            # แปลงภาพเป็น numpy array สำหรับให้ YOLO ทำงาน
            img_array = np.array(image)
            
            # รันโมเดล
            results = model(img_array)
            
            # วาดกรอบและนำผลลัพธ์มาแสดง
            result_img = results[0].plot()
            
            # แปลง BGR เป็น RGB เพราะ OpenCV ใช้ BGR แต่ Streamlit ใช้ RGB
            result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
            
            st.success("ประมวลผลเสร็จสิ้น!")
            st.image(result_img_rgb, caption="ผลลัพธ์การตรวจจับ", use_container_width=True)
            
            # แสดงข้อมูลที่ตรวจจับได้
            boxes = results[0].boxes
            if len(boxes) > 0:
                st.write("### 📋 รายการแมลงที่ตรวจพบ:")
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = box.conf[0].item()
                    class_name = model.names[cls_id]
                    st.write(f"- **{class_name}** (ความมั่นใจ: {conf:.2%})")
            else:
                st.info("ไม่พบแมลงในภาพนี้")
