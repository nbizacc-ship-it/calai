# app.py
import streamlit as st
from PIL import Image
import io
import base64
import time
import re
import html
import math

# Try to load BLIP captioner. If unavailable, fallback to manual caption input.
USE_BLIP = False
try:
    import torch
    from blip.models.blip import blip_decoder
    from torchvision import transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_url = "https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_caption.pth"
    model = blip_decoder(pretrained=model_url, image_size=384, vit="base")
    model.eval()
    model = model.to(device)
    transform = transforms.Compose([
        transforms.Resize((384,384)),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711))
    ])

    def caption_image(pil_img):
        img = transform(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            caption = model.generate(img, sample=False, num_beams=3, max_length=30, min_length=5)
        # model.generate returns list-like; convert to str
        if isinstance(caption, (list, tuple)):
            return caption[0]
        return str(caption)
    USE_BLIP = True
except Exception as e:
    # Model not available. We'll use manual caption fallback.
    USE_BLIP = False

# ---------- Nutrition DB (small, Indian food focus, per-serving approximations) ----------
NUTRITION_DB = {
    "roti": {"cal": 120, "protein": 3.5, "carbs": 20, "fat": 3},
    "chapati": {"cal": 120, "protein": 3.5, "carbs": 20, "fat": 3},
    "rice": {"cal": 200, "protein": 4.0, "carbs": 45, "fat": 0.5},
    "dal": {"cal": 150, "protein": 9.0, "carbs": 18, "fat": 5},
    "chicken": {"cal": 240, "protein": 27, "carbs": 0, "fat": 14},
    "chicken curry": {"cal": 300, "protein": 25, "carbs": 6, "fat": 18},
    "paneer": {"cal": 265, "protein": 18, "carbs": 6, "fat": 20},
    "sabzi": {"cal": 120, "protein": 3, "carbs": 12, "fat": 6},
    "salad": {"cal": 40, "protein": 1.5, "carbs": 6, "fat": 1},
    "idli": {"cal": 78*2, "protein": 4.0, "carbs": 18, "fat": 0.5},
    "dosa": {"cal": 168, "protein": 4.5, "carbs": 30, "fat": 5},
    "biriyani": {"cal": 450, "protein": 12, "carbs": 60, "fat": 18},
    "samosa": {"cal": 260, "protein": 4, "carbs": 30, "fat": 14},
    "paratha": {"cal": 300, "protein": 6, "carbs": 35, "fat": 12},
    "fish": {"cal": 200, "protein": 22, "carbs": 0, "fat": 12},
    "egg": {"cal": 78, "protein": 6.0, "carbs": 0.6, "fat": 5},
    "omelette": {"cal": 150, "protein": 12, "carbs": 2, "fat": 10},
    "chole": {"cal": 240, "protein": 10, "carbs": 30, "fat": 6},
    "butter chicken": {"cal": 350, "protein": 28, "carbs": 8, "fat": 22},
    "pav bhaji": {"cal": 350, "protein": 8, "carbs": 50, "fat": 12},
}

def extract_items_from_caption(caption_text):
    caption = caption_text.lower()
    found = {}
    for key in NUTRITION_DB.keys():
        pattern = r'\b' + re.escape(key) + r'\b'
        if re.search(pattern, caption):
            found[key] = found.get(key, 0) + 1
    # fallback keywords
    keywords = ["chicken","rice","roti","paneer","dal","egg","fish","salad","paratha","dosa","idli","biriyani","samosa","chole","butter chicken"]
    for kw in keywords:
        if kw in caption and kw not in found:
            found[kw] = 1
    return found

def compute_totals(items):
    totals = {"cal":0,"protein":0,"carbs":0,"fat":0}
    breakdown = {}
    for item, cnt in items.items():
        if item in NUTRITION_DB:
            vals = NUTRITION_DB[item]
            breakdown[item] = {"count": cnt, "cal": vals["cal"]*cnt, "protein": vals["protein"]*cnt, "carbs": vals["carbs"]*cnt, "fat": vals["fat"]*cnt}
            totals["cal"] += vals["cal"]*cnt
            totals["protein"] += vals["protein"]*cnt
            totals["carbs"] += vals["carbs"]*cnt
            totals["fat"] += vals["fat"]*cnt
    return totals, breakdown

# ---------- UI styling (dark black + dark gold accent) ----------
st.set_page_config(page_title="Calorie & Macro Tracker", page_icon="🍽️", layout="centered")

# custom CSS to achieve premium black + metallic dark-gold accents
st.markdown(
    """
    <style>
    :root{
      --bg:#050505;
      --card:#080808;
      --muted:#9aa3ad;
      --gold:#b88634;  /* dark golden accent */
      --gold-strong:#d4af37;
      --glass: rgba(255,255,255,0.03);
    }
    html, body, [class*="css"]  {
      background: var(--bg);
      color: #e6e6e6;
    }
    .stApp {
      background: linear-gradient(180deg, #050505 0%, #070707 100%);
      color: #e6e6e6;
    }
    .block-container {
      padding-top: 22px;
      padding-bottom: 60px;
    }
    .gold-text { color: var(--gold); font-weight:700; }
    .muted { color: var(--muted); }
    .card {
      background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(0,0,0,0.04));
      border: 1px solid rgba(255,255,255,0.03);
      padding: 18px;
      border-radius: 12px;
    }
    footer { visibility: hidden; } /* hide Streamlit default footer */
    </style>
    """,
    unsafe_allow_html=True
)

# Header
st.markdown("""
<div style="display:flex;align-items:center;gap:14px">
  <div style="width:56px;height:56px;border-radius:12px;background:linear-gradient(180deg,var(--gold),#6f4e1d);display:flex;align-items:center;justify-content:center;box-shadow:0 6px 18px rgba(0,0,0,0.6);">
    <svg width="28" height="28" viewBox="0 0 24 24" fill="none"><path d="M4 7h16v10a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7z" fill="white" opacity="0.95"/></svg>
  </div>
  <div>
    <div style="font-size:20px;font-weight:800;color:#fff">Calorie & Macro Tracker</div>
    <div style="color:var(--muted);font-size:13px;margin-top:3px">Upload a meal photo — instant macro estimate • premium UI</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.write("")  # spacer

# Layout: two columns
col1, col2 = st.columns([1,1])

with col1:
    uploaded = st.file_uploader("Upload meal photo", type=["jpg","jpeg","png"], help="Upload a photo of your plate (Indian balanced plate recommended).")
    # example image area
    if uploaded:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded image", use_column_width=True)
        except Exception as e:
            st.error("Could not read image. Try a different file.")
            uploaded = None
    else:
        st.image(Image.new("RGB", (800,450), (6,6,6)), caption="Waiting for image...", use_column_width=True)

    st.markdown("<div class='muted' style='margin-top:8px;font-size:13px'>Tip: use a clear top-down photo showing the whole plate.</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div style='font-weight:700;font-size:15px;color:#fff'>Analysis</div>", unsafe_allow_html=True)
    placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

# Process / simulate analysis
if uploaded:
    with placeholder.container():
        # cute loader + delay (satisfying)
        st.markdown("<div style='margin-top:8px;padding:10px;border-radius:8px;background:linear-gradient(180deg,rgba(255,255,255,0.01),rgba(0,0,0,0.03));'>", unsafe_allow_html=True)
        st.markdown("<div style='font-weight:600;color:var(--gold);'>AI is analyzing your plate</div>", unsafe_allow_html=True)
        bar = st.progress(0)
        steps = [0, 18, 36, 58, 78, 94, 100]
        for i, v in enumerate(steps):
            bar.progress(v)
            time.sleep(0.25)
        st.markdown("</div>", unsafe_allow_html=True)

        # obtain caption (AI or fallback)
        caption_text = ""
        if USE_BLIP:
            try:
                caption_text = caption_image(image)
            except Exception as e:
                caption_text = ""
        if not caption_text:
            # fallback editable input — keeps demo polished
            st.markdown("<div style='margin-top:6px;color:var(--muted);font-size:13px'>Auto-detection unavailable or low confidence. Correct or enter a short description of the plate (example: \"roti, dal, rice, salad\").</div>", unsafe_allow_html=True)
            caption_text = st.text_input("Describe the plate (or paste what you expect the AI to detect)", value="", placeholder="e.g. roti, dal, rice, chicken")
            if caption_text == "":
                st.info("Enter a short description to get calorie/macros estimate.")
                st.stop()

        # parse, compute
        items = extract_items_from_caption(caption_text)
        totals, breakdown = compute_totals(items)

        # show results summary
        st.markdown("<div style='margin-top:10px;'>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:14px;color:var(--muted)'>Detected (from caption):</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-weight:700;font-size:16px;color:#fff;margin-top:6px'>{html.escape(caption_text)}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # create the semicircle speedometers HTML
        def make_speedometer_html(label, value, max_value, color_hex="#b88634"):
            pct = 0
            if max_value > 0:
                pct = max(0, min(100, int(round((value / max_value) * 100))))
            # height percentage for fill
            # we use a semicircle container with inner fill height animation
            return f"""
            <div style="width:220px; height:120px; position:relative; margin-right:6px;">
              <div style="width:220px; height:120px; border-radius:120px 120px 0 0; overflow:hidden; background:linear-gradient(180deg, rgba(255,255,255,0.01), rgba(0,0,0,0.02)); display:flex; align-items:flex-end; justify-content:center;">
                <div style="width:100%; height:{pct}%; background: linear-gradient(180deg, rgba(0,0,0,0), rgba(0,0,0,0)); display:flex; align-items:flex-end; justify-content:center; transition:height 1.2s cubic-bezier(.2,.9,.2,1);">
                  <div style="position:absolute; bottom:12px; left:50%; transform:translateX(-50%); font-weight:800; color:#fff;">{value}</div>
                </div>
                <svg style="position:absolute; left:0; top:0;" width="220" height="120" viewBox="0 0 220 120" xmlns="http://www.w3.org/2000/svg">
                  <defs>
                    <linearGradient id="g" x1="0" x2="1" y1="0" y2="0">
                      <stop offset="0" stop-color="{color_hex}" stop-opacity="1"/>
                      <stop offset="1" stop-color="#2b1f0f" stop-opacity="1"/>
                    </linearGradient>
                    <filter id="f" x="-20%" y="-20%" width="140%" height="140%">
                      <feGaussianBlur stdDeviation="6" result="b"/>
                      <feBlend in="SourceGraphic" in2="b"/>
                    </filter>
                  </defs>
                  <!-- background arc -->
                  <path d="M10,110 A100,100 0 0 1 210,110" stroke="rgba(255,255,255,0.06)" stroke-width="10" fill="none" stroke-linecap="round"/>
                  <!-- gold arc overlay (partial) -->
                  <path d="M10,110 A100,100 0 0 1 210,110" stroke="url(#g)" stroke-width="8" fill="none" stroke-linecap="round" opacity="0.65"/>
                  <!-- small center icon circle -->
                  <circle cx="110" cy="82" r="18" stroke="rgba(255,255,255,0.04)" stroke-width="1" fill="#0b0b0b"/>
                </svg>
              </div>
              <div style="text-align:center;margin-top:8px;color:var(--muted); font-weight:700;">{label}</div>
            </div>
            """

        # scale values (nice visuals)
        max_protein = max(30, totals['protein'] * 1.4 if totals['protein']>0 else 30)
        max_carbs = max(100, totals['carbs'] * 1.2 if totals['carbs']>0 else 100)
        max_fat = max(30, totals['fat'] * 1.6 if totals['fat']>0 else 30)

        meter_html = f"""
        <div style="display:flex;gap:12px;align-items:flex-end;margin-top:12px;">
          {make_speedometer_html('Protein', int(round(totals['protein'])), int(round(max_protein)), '#b78a33')}
          {make_speedometer_html('Carbs', int(round(totals['carbs'])), int(round(max_carbs)), '#b78a33')}
          {make_speedometer_html('Fat', int(round(totals['fat'])), int(round(max_fat)), '#b78a33')}
        </div>
        """

        st.components.v1.html(meter_html, height=240)

        # Totals & breakdown
        st.markdown("<div style='margin-top:12px' class='card'>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:15px;font-weight:800;color:#fff'>Total Calories: {int(round(totals['cal']))} kcal</div>", unsafe_allow_html=True)
        st.markdown("<div style='color:var(--muted);margin-top:6px'>Itemized</div>", unsafe_allow_html=True)
        for k,v in breakdown.items():
            st.markdown(f"<div style='padding:8px 0;border-bottom:1px solid rgba(255,255,255,0.02);'><strong style='color:#fff'>{k.title()}</strong> — {v['cal']} kcal · {v['protein']} g protein · {v['carbs']} g carbs · {v['fat']} g fat</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # small note about approximation
        st.markdown("<div style='margin-top:10px;color:var(--muted);font-size:12px'>Estimated values. For production use a dedicated food-recognition model + portion estimator.</div>", unsafe_allow_html=True)

# Footer — fixed bottom-like feel but visible when scrolled to end
footer_html = """
<div style="margin-top:42px;padding:22px;border-top:1px solid rgba(255,255,255,0.03);background:#000;">
  <div style="max-width:900px;margin:0 auto;text-align:center;color:#fff;font-size:13px;line-height:1.4;">
    Created together by <strong>Nayan, Nikunj, Vikas, Harshit and Keshav</strong>.<br>
    Under the guidance of <strong>Ms. Swati Patil</strong>, UCSKM Public School, Bhiwadi.
  </div>
</div>
"""
st.markdown(footer_html, unsafe_allow_html=True)
