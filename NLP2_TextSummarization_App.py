import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import os

# ----------------------------------------------------------------
# 1. SAYFA AYARLARI
# ----------------------------------------------------------------
st.set_page_config(
    page_title="Metin Özetleme Asistanı",
    page_icon="📝",
    layout="centered"
)

st.title("📝 AI Metin Özetleyici")
st.markdown("""
Bu uygulama **T5-Small** modelini kullanarak İngilizce metinleri özetler.
Hem **Lokal (Offline)** hem de **Cloud (Online)** modda çalışabilir.
""")

# ----------------------------------------------------------------
# 2. ÖZEL LOCAL PIPELINE SINIFI (HATA ÇÖZÜCÜ)
# ----------------------------------------------------------------
# Hugging Face pipeline'ı hata verirse devreye giren kendi sınıfımız.
# Görev ismine bakmaksızın direkt üretim yapar.
class LocalPipeline:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

    def __call__(self, text, max_length=150, min_length=40, do_sample=False):
        # 1. Metni sayılara çevir (Tokenize)
        # "summarize: " prefixi T5 için önemlidir
        if not text.startswith("summarize: "):
            text = "summarize: " + text
            
        inputs = self.tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
        
        # 2. Modelden üretim yap (Generate)
        outputs = self.model.generate(
            inputs["input_ids"],
            max_length=max_length,
            min_length=min_length,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
        
        # 3. Sayıları tekrar metne çevir (Decode)
        summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 4. Pipeline formatında çıktı ver (List içinde dict)
        return [{"summary_text": summary}]

# ----------------------------------------------------------------
# 3. HİBRİD MODEL YÜKLEME FONKSİYONU
# ----------------------------------------------------------------
@st.cache_resource
def load_summarizer():
    # Kodun çalıştığı klasörü bul (src/)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    local_config_path = os.path.join(current_dir, 'config.json')
    
    # --- DURUM KONTROLÜ ---
    if os.path.exists(local_config_path):
        # DURUM A: LOKAL MOD (Senin Bilgisayarın)
        try:
            # Standart pipeline yerine kendi yazdığımız LocalPipeline'ı kullanıyoruz.
            # Bu sayede "Unknown task" hatası almamız imkansız.
            summarizer = LocalPipeline(current_dir)
            return summarizer, "Lokal (Offline - Custom Pipeline)"
            
        except Exception as e:
            return None, f"Lokal Hata: {str(e)}"
    else:
        # DURUM B: CLOUD MOD (Hugging Face Spaces)
        try:
            # Cloud'da standart yöntem çalışır
            summarizer = pipeline("summarization", model="t5-small", device=-1)
            return summarizer, "Cloud (Hugging Face Hub)"
        except Exception as e:
            return None, f"Cloud Hata: {str(e)}"

# Model Yükleme
summarizer, source = load_summarizer()

# Sidebar Durumu
st.sidebar.header("Sistem Durumu")
if source and "Hata" in source:
    st.sidebar.error("Model Yüklenemedi!")
    st.error(f"🚨 Sistem Hatası: {source}")
else:
    st.sidebar.success(f"Çalışma Modu: {source}")

# ----------------------------------------------------------------
# 4. ARAYÜZ VE TAHMİN
# ----------------------------------------------------------------

text_input = st.text_area(
    "Özetlenecek İngilizce metni buraya yapıştırın:", 
    height=250,
    placeholder="Paste your text here..."
)

# Sidebar Ayarları
st.sidebar.header("Ayarlar")
min_len = st.sidebar.slider("Min Uzunluk", 10, 50, 30)
max_len = st.sidebar.slider("Max Uzunluk", 50, 300, 130)

if st.button("Özetle (Summarize)"):
    if not text_input:
        st.warning("Lütfen bir metin girin!")
    elif summarizer is None:
        st.error("Model yüklenemediği için işlem yapılamıyor.")
    else:
        with st.spinner('Yapay zeka metni okuyor...'):
            try:
                # LocalPipeline zaten 'summarize:' ekliyor ama garanti olsun diye değişkene alalım
                # Not: LocalPipeline sınıfı prefix'i kendi içinde hallediyor, 
                # ama HF pipeline için yine de metni temiz gönderiyoruz.
                
                result = summarizer(
                    text_input, 
                    max_length=max_len, 
                    min_length=min_len, 
                    do_sample=False
                )
                
                # Çıktıyı al
                summary_text = result[0]['summary_text']
                
                st.subheader("Özet:")
                st.success(summary_text)
                
            except Exception as e:
                st.error(f"Tahmin sırasında hata oluştu.: {e}")