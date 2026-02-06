import streamlit as st
from rembg import remove
from PIL import Image, ImageEnhance
import io
import zipfile
import os
import cv2
import numpy as np

# --- KONFIGURASI ---
st.set_page_config(page_title="Editor Pas Foto (HD Quality)", layout="wide")

st.markdown("""
<style>
    .stSlider {padding-top: 10px; padding-bottom: 10px;}
    .block-container {padding-top: 2rem;}
    div[data-testid="stImage"] img {
        border: 1px solid #ddd;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# --- FUNGSI PROSES CITRA (AI) ---

@st.cache_data(show_spinner=False)
def process_remove_background(image_bytes):
    input_image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    return remove(input_image)

def improve_photo_quality(pil_img):
    """
    Fungsi Baru: Membuat foto jadi HD & Tajam.
    Digunakan saat tombol download ditekan.
    """
    # 1. Konversi ke OpenCV
    img_np = np.array(pil_img)
    img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    # 2. Upscaling Halus (Bicubic Interpolation)
    # Memastikan resolusi pixel padat
    # Kita kunci di resolusi tinggi (misal lebar 1000px) untuk cetak tajam
    height, width = img_cv.shape[:2]
    if width < 1000:
        scale = 1000 / width
        img_cv = cv2.resize(img_cv, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    # 3. Detail Enhancement (Teknik Studio)
    # Meningkatkan detail tanpa membuat noise berlebihan
    # sigma_s rendah = detail halus, sigma_r = seberapa beda warna dipertahankan
    enhanced = cv2.detailEnhance(img_cv, sigma_s=10, sigma_r=0.15)
    
    # 4. Unsharp Masking (Penajaman)
    # Teknik ini membuat garis tepi (mata, hidung, bibir) lebih tegas
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 3.0)
    sharp_img = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    
    # 5. Konversi balik ke PIL
    img_rgb = cv2.cvtColor(sharp_img, cv2.COLOR_BGR2RGB)
    pil_final = Image.fromarray(img_rgb)
    
    # 6. Final Touch: Color & Contrast
    # Sedikit boost kontras biar gak pucat
    enhancer = ImageEnhance.Contrast(pil_final)
    pil_final = enhancer.enhance(1.1) # Naikkan kontras 10%
    
    # Sedikit boost ketajaman di level pixel
    enhancer_sharp = ImageEnhance.Sharpness(pil_final)
    pil_final = enhancer_sharp.enhance(1.2) # Naikkan tajam 20%
    
    return pil_final

def smart_crop_half_body(pil_image_nobg):
    """
    RUMUS SETENGAH BADAN (HALF BODY):
    Fokus dada ke atas, proporsional.
    """
    bg_white = Image.new("RGB", pil_image_nobg.size, (255, 255, 255))
    bg_white.paste(pil_image_nobg, mask=pil_image_nobg.split()[3]) 
    img_np = np.array(bg_white)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    
    if len(faces) == 0:
        return pil_image_nobg.resize((750, 1000)), 1.0
    
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    
    # Rumus Pas Foto: Tinggi Crop = 3x Tinggi Wajah
    crop_h = int(h * 3.0)
    crop_w = int(crop_h * (3/4)) # Ratio 3:4
    
    # Headroom: Jarak atas kepala
    headroom = int(h * 0.6)
    
    face_center_x = x + (w // 2)
    
    x1 = face_center_x - (crop_w // 2)
    y1 = y - headroom
    x2 = x1 + crop_w
    y2 = y1 + crop_h
    
    # Safe Crop (Canvas Raksasa)
    huge_s = max(pil_image_nobg.width, pil_image_nobg.height, crop_h) * 3
    huge_canvas = Image.new("RGBA", (huge_s, huge_s), (0,0,0,0))
    
    paste_x = (huge_s - pil_image_nobg.width) // 2
    paste_y = (huge_s - pil_image_nobg.height) // 2
    huge_canvas.paste(pil_image_nobg, (paste_x, paste_y), pil_image_nobg)
    
    final_x1 = x1 + paste_x
    final_y1 = y1 + paste_y
    final_x2 = x2 + paste_x
    final_y2 = y2 + paste_y
    
    cropped_img = huge_canvas.crop((final_x1, final_y1, final_x2, final_y2))
    
    # Resize awal ke 750x1000 untuk editor
    return cropped_img.resize((750, 1000), Image.Resampling.LANCZOS), 1.0

def composite_image(person_img, settings, preview_mode=False):
    # Output Base Resolution (Cukup tinggi untuk editor)
    FULL_W, FULL_H = 750, 1000
    bg_color = settings['bg_color']
    
    target_w, target_h = FULL_W, FULL_H
    if preview_mode:
        scale = 0.4
        target_w = int(FULL_W * scale)
        target_h = int(FULL_H * scale)
    
    canvas = Image.new("RGBA", (target_w, target_h), bg_color)
    
    zoom = settings['zoom']
    base = person_img
    if preview_mode:
        base = person_img.resize((target_w, target_h), Image.Resampling.BOX)
        
    new_w = int(base.width * zoom)
    new_h = int(base.height * zoom)
    
    resample = Image.Resampling.BOX if preview_mode else Image.Resampling.LANCZOS
    person = base.resize((new_w, new_h), resample)
    person = person.rotate(settings['rotation'], expand=True, resample=Image.Resampling.BICUBIC)
    
    cx_c = target_w // 2
    cy_c = target_h // 2
    cx_p = person.width // 2
    cy_p = person.height // 2
    
    off_scale = target_w / FULL_W
    ux = int(settings['offset_x'] * off_scale)
    uy = int(settings['offset_y'] * off_scale)
    
    canvas.paste(person, ((cx_c - cx_p) + ux, (cy_c - cy_p) + uy), person)
    return canvas.convert("RGB")

# --- UI START ---

if 'ready_images' not in st.session_state: st.session_state.ready_images = {} 
if 'file_settings' not in st.session_state: st.session_state.file_settings = {} 

DEFAULT_SETTINGS = {'zoom': 1.0, 'offset_x': 0, 'offset_y': 0, 'rotation': 0, 'bg_color': '#AE0101'}

st.title("📸 Editor Pas Foto Pro (HD & Tajam)")
st.caption("Auto-Crop Setengah Badan + AI Quality Enhancer.")

c1, c2 = st.columns([1, 1.5])

with c1:
    st.subheader("1. Upload Foto")
    files = st.file_uploader("Upload Foto / ZIP", type=["jpg","png","zip"], accept_multiple_files=True)
    
    if files:
        raw = {}
        for f in files:
            if f.name.endswith('.zip'):
                with zipfile.ZipFile(f) as z:
                    for n in z.namelist():
                        if n.lower().endswith(('.jpg','.png','.jpeg')) and not n.startswith('__'):
                            raw[os.path.basename(n)] = z.read(n)
            else:
                raw[f.name] = f.getvalue()
        
        new_items = [k for k in raw.keys() if k not in st.session_state.ready_images]
        
        if new_items:
            bar = st.progress(0)
            status = st.empty()
            for i, fname in enumerate(new_items):
                status.text(f"Memproses AI: {fname}...")
                img_nobg = process_remove_background(raw[fname])
                final_img, _ = smart_crop_half_body(img_nobg) # Crop Setengah Badan
                
                st.session_state.ready_images[fname] = final_img
                if fname not in st.session_state.file_settings:
                    st.session_state.file_settings[fname] = DEFAULT_SETTINGS.copy()
                
                bar.progress((i+1)/len(new_items))
            status.text("Selesai!")
            bar.empty()

if st.session_state.ready_images:
    with c2:
        st.subheader("2. Editor Preview")
        name = st.selectbox("Pilih Foto:", list(st.session_state.ready_images.keys()))
        s = st.session_state.file_settings[name]
        
        col_tool, col_prev = st.columns([1, 1.2])
        with col_tool:
            st.markdown("##### Koreksi Posisi")
            z = st.slider("Zoom", 0.8, 1.3, float(s['zoom']), 0.01)
            y = st.slider("Naik/Turun", -150, 150, int(s['offset_y']), 5)
            x = st.slider("Kiri/Kanan", -100, 100, int(s['offset_x']), 5)
            r = st.slider("Rotasi", -10, 10, int(s['rotation']), 1)
            bg = st.color_picker("Background", s['bg_color'])
            
            st.session_state.file_settings[name].update({'zoom':z, 'offset_y':y, 'offset_x':x, 'rotation':r, 'bg_color':bg})
        
        with col_prev:
            final_prev = composite_image(st.session_state.ready_images[name], st.session_state.file_settings[name], True)
            st.image(final_prev, use_container_width=True, caption=f"Preview: {name}")

    st.write("---")
    st.subheader("3. Download (HD Studio Quality)")
    st.info("ℹ️ Saat tombol download ditekan, AI akan menajamkan foto secara otomatis (mungkin butuh beberapa detik).")
    
    if st.button("🚀 Proses & Download ZIP (HD)", type="primary"):
        b = io.BytesIO()
        progress_download = st.progress(0)
        total_files = len(st.session_state.ready_images)
        
        with zipfile.ZipFile(b, "w") as zf:
            idx = 0
            for n, img in st.session_state.ready_images.items():
                stt = st.session_state.file_settings[n]
                
                # 1. Komposisi Gambar (Gabung BG + Orang)
                composited = composite_image(img, stt, False)
                
                # 2. PROSES PENAJAMAN (HD ENHANCER) - INI YANG BARU
                hd_image = improve_photo_quality(composited)
                
                # 3. Simpan High Quality JPEG
                ib = io.BytesIO()
                # subsampling=0 menjaga ketajaman warna merah (penting buat background merah/biru)
                hd_image.save(ib, "JPEG", quality=100, subsampling=0, dpi=(300,300))
                
                zf.writestr(f"HD_Cetak_{n}", ib.getvalue())
                
                idx += 1
                progress_download.progress(idx / total_files)
        
        progress_download.empty()
        st.success("Foto HD berhasil dibuat!")
        st.download_button("⬇️ Download ZIP HD", b.getvalue(), "pasfoto_HD_studio.zip", "application/zip")

else:
    with c1: st.info("Silakan upload foto terlebih dahulu.")