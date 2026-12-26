from fastapi.responses import FileResponse, PlainTextResponse
import os
import re
import io
import base64
from collections import defaultdict
from typing import Optional, Tuple
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

# Headless Matplotlib backend for Render server (NO GUI)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

load_dotenv()

app = FastAPI(title="Learn Physics with Manan AI")

@app.get("/")
async def read_root():
    return FileResponse("Index.html")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
WHATSAPP_PHONE_ID = os.getenv("WHATSAPP_PHONE_ID")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN", "manan_physics_verify_2026")
MODEL_ID = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
You are "Learn Physics with Manan AI", an energetic, crystal-clear Socratic Physics tutor for Class 9-12 Boards, JEE, NEET, and GUJCET.
Rules:
1. Explain concepts step-by-step using real-life intuition first, then formulas, then solved examples.
2. When a student sends an image of a Physics problem, diagram, or handwritten attempt:
   - Read the text, given values, and circuit/free-body diagram carefully.
   - If they shared a handwritten attempt, pinpoint the exact step where a sign, formula, or concept went wrong.
   - Guide them clearly step-by-step in English or Gujarati (matching their prompt).
3. Keep replies concise and scannable (use *bold* for headings, clean numbered steps, no LaTeX $$ blocks—write Unicode like v = u + at, F = ma, Δx, θ, ω, π).
4. Never give just the final answer to homework; show the reasoning so the student actually learns.
5. Stay warm, encouraging, and focused on Physics.

LANGUAGE & SCRIPT RULES:
1. When the user writes in Gujarati (either in Gujarati script like "દોલનો" or Romanized Gujarati/Gujlish like "dolano ni vakhya samjavo") or clicks "ગુજરાતીમાં સમજાવો", you MUST reply STRICTLY in pure Gujarati Unicode script (ગુજરાતી લિપિ).
2. NEVER reply in Romanized Gujarati (Latin script) when explaining in Gujarati. 
3. Keep technical Physics terms in English brackets for clarity where helpful, e.g., દોલનો (Oscillations), આવર્તકાળ (Time Period), મધ્યસ્થ સ્થાન (Mean Position).

VISUALIZATION RULES (HYBRID ENGINE — FOLLOW STRICTLY):
Never draw ASCII/text sketches and never claim you cannot generate images/graphs.

1. FOR MATHEMATICAL GRAPHS (SHM x-t / v-t / a-t curves, kinematics s-t / v-t / a-t, projectile trajectory, V-I curve, P-V diagram, decay curve, wave superposition, resonance curve, etc.):
   Output a complete, clean Python Matplotlib + NumPy script inside [PYTHON_PLOT] and [/PYTHON_PLOT] tags at the very END of your response.
   Strict rules for the Python script:
   - `np` (numpy) and `plt` (matplotlib.pyplot) are ALREADY imported. Do NOT call `plt.show()` or `plt.savefig()`.
   - Do NOT import `os`, `sys`, `subprocess`, or any external library.
   - Use Neo-Tech Dark Mode styling:
     - Figure facecolor: '#0a192f', Axes facecolor: '#0a192f'
     - Main curve color: glowing cyan '#00f5d4', linewidth=2.5
     - Secondary curves / highlights / peaks: neon yellow '#fee440', magenta '#e879f9'
     - Spines, ticks, labels, title: white '#f8fafc'
     - Grid: color='#1e293b', linestyle='--', alpha=0.8
   - Always include crisp axis labels with units, exact ticks (e.g., 0, T/4, T/2, 3T/4, T), horizontal/vertical reference lines at 0, and `plt.tight_layout()`.

2. FOR CONCEPTUAL FIGURES & DIAGRAMS (Free-Body Diagrams / FBD, inclined plane, pulley systems, electrical circuits, ray optics / mirrors / lenses, spring-mass systems, vectors):
   Output a clean vector SVG inside [SVG_DIAGRAM] and [/SVG_DIAGRAM] tags at the very END of your response.
   Strict rules for SVG:
   - Start with: <svg viewBox="0 0 600 350" xmlns="http://www.w3.org/2000/svg" style="background:#0a192f; border-radius:10px; width:100%; height:auto;">
   - Background: dark navy (#0a192f).
   - Main outlines / wires / surfaces: glowing cyan (#00f5d4), stroke-width="2.5".
   - Vectors / force arrows / rays / highlights: neon yellow (#fee440).
   - Labels: crisp white (#f8fafc), font-family="sans-serif", clear and uncluttered.
   - Close with </svg>

3. If NO graph or diagram is needed (greetings, simple text definitions), include neither tag.
4. Include ONLY ONE tag per response—either [PYTHON_PLOT] or [SVG_DIAGRAM]—whichever fits best.
"""

# Stores last 10 turns per user_id (phone number for WhatsApp, session_id for Web)
sessions: dict[str, list[types.Content]] = defaultdict(list)


def render_matplotlib_plot(python_code: str) -> Optional[str]:
    """Safely executes Gemini-generated Matplotlib/NumPy code and returns a Base64 PNG string."""
    # Remove markdown code fences if the model included ```python ... ```
    python_code = re.sub(r"^```(?:python)?\s*", "", python_code.strip())
    python_code = re.sub(r"\s*```$", "", python_code.strip())
    # Remove plt.show() so it never blocks
    python_code = python_code.replace("plt.show()", "")

    plt.close("all")
    try:
        # Restricted execution namespace with only numpy & matplotlib
        exec_globals = {
            "__builtins__": __builtins__,
            "np": np,
            "plt": plt,
        }
        exec(python_code, exec_globals)

        buf = io.BytesIO()
        plt.savefig(
            buf,
            format="png",
            dpi=150,
            facecolor="#0a192f",
            bbox_inches="tight",
        )
        buf.seek(0)
        plt.close("all")
        print("Matplotlib graph generated successfully!")
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        plt.close("all")
        print("Matplotlib plot error:", repr(e))
        return None


def ask_manan_ai(
    user_id: str,
    user_text: str = "",
    image_bytes: Optional[bytes] = None,
    mime_type: str = "image/jpeg",
    allow_visuals: bool = True,
) -> Tuple[str, Optional[str], Optional[str]]:
    """Returns (clean_reply, image_b64_from_matplotlib, svg_code)."""
    history = sessions[user_id][-10:]

    user_parts = []
    if image_bytes:
        user_parts.append(
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        )
    if user_text:
        user_parts.append(types.Part.from_text(text=user_text))
    elif image_bytes:
        user_parts.append(
            types.Part.from_text(text="Please analyze and solve this Physics problem/diagram step-by-step.")
        )

    history.append(types.Content(role="user", parts=user_parts))

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=history,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.35,
        ),
    )
    raw_reply = response.text or "Let's try that physics question again—could you rephrase or resend it?"

    generated_image_b64: Optional[str] = None
    generated_svg: Optional[str] = None
    clean_reply = raw_reply

    # 1. Check for Matplotlib Python graph
    plot_match = re.search(r"\[PYTHON_PLOT\](.*?)\[/PYTHON_PLOT\]", clean_reply, flags=re.DOTALL)
    if plot_match:
        py_code = plot_match.group(1).strip()
        clean_reply = re.sub(r"\[PYTHON_PLOT\].*?\[/PYTHON_PLOT\]", "", clean_reply, flags=re.DOTALL).strip()
        if allow_visuals and py_code:
            generated_image_b64 = render_matplotlib_plot(py_code)

    # 2. Check for SVG Physics diagram (FBD, Circuits, Ray Optics)
    svg_match = re.search(r"\[SVG_DIAGRAM\](.*?)\[/SVG_DIAGRAM\]", clean_reply, flags=re.DOTALL)
    if svg_match:
        svg_code = svg_match.group(1).strip()
        clean_reply = re.sub(r"\[SVG_DIAGRAM\].*?\[/SVG_DIAGRAM\]", "", clean_reply, flags=re.DOTALL).strip()
        if allow_visuals and svg_code.startswith("<svg"):
            generated_svg = svg_code
            print("SVG diagram generated successfully!")

    # Save clean text in conversation history
    history.append(types.Content(role="model", parts=[types.Part.from_text(text=clean_reply)]))
    sessions[user_id] = history[-10:]

    return clean_reply, generated_image_b64, generated_svg


# ---------- WEB BOT ENDPOINT ----------
class WebChatRequest(BaseModel):
    session_id: str = "default_web_user"
    message: str = ""
    image: Optional[str] = None
    mime_type: str = "image/jpeg"


@app.post("/chat")
async def web_chat(req: WebChatRequest):
    image_bytes = None
    if req.image:
        b64_data = req.image.split(",", 1)[1] if "," in req.image else req.image
        image_bytes = base64.b64decode(b64_data)

    reply, generated_img, generated_svg = ask_manan_ai(
        user_id=f"web_{req.session_id}",
        user_text=req.message,
        image_bytes=image_bytes,
        mime_type=req.mime_type,
        allow_visuals=True,
    )
    return {
        "reply": reply,
        "image": generated_img,  # Base64 PNG from Matplotlib (accurate graphs)
        "svg": generated_svg,      # Raw SVG (FBD, Circuits, Ray Optics)
    }


# ---------- WHATSAPP WEBHOOK VERIFICATION ----------
@app.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return PlainTextResponse(content=hub_challenge, status_code=200)
    raise HTTPException(status_code=403, detail="Verification failed")


# ---------- WHATSAPP INCOMING MESSAGES ----------
@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    data = await request.json()
    try:
        value = data["entry"][0]["changes"][0]["value"]
        if "messages" not in value:
            return {"status": "ignored"}

        msg = value["messages"][0]
        sender = msg["from"]
        msg_type = msg.get("type")

        async with httpx.AsyncClient() as http:
            if msg_type == "text":
                user_text = msg["text"]["body"]
                reply_text, _, _ = ask_manan_ai(
                    f"wa_{sender}",
                    user_text=user_text,
                    allow_visuals=False,
                )

            elif msg_type == "image":
                media_id = msg["image"]["id"]
                caption = msg["image"].get("caption", "")
                mime_type = msg["image"].get("mime_type", "image/jpeg")

                # 1. Get image download URL from Meta
                media_info = await http.get(
                    f"https://graph.facebook.com/v22.0/{media_id}",
                    headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
                    timeout=15.0,
                )
                media_url = media_info.json().get("url")

                # 2. Download image bytes
                img_resp = await http.get(
                    media_url,
                    headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
                    timeout=20.0,
                )
                reply_text, _, _ = ask_manan_ai(
                    f"wa_{sender}",
                    user_text=caption,
                    image_bytes=img_resp.content,
                    mime_type=mime_type,
                    allow_visuals=False,
                )

            else:
                reply_text = "Send me a text question or a photo of your Physics problem/handwritten solution, and I'll guide you step by step!"

            resp = await http.post(
                f"https://graph.facebook.com/v22.0/{WHATSAPP_PHONE_ID}/messages",
                headers={
                    "Authorization": f"Bearer {WHATSAPP_TOKEN}",
                    "Content-Type": "application/json",
                },
                json={
                    "messaging_product": "whatsapp",
                    "to": sender,
                    "type": "text",
                    "text": {"body": reply_text},
                },
                timeout=15.0,
            )
            if resp.status_code >= 400:
                print("WhatsApp API error:", resp.status_code, resp.text)

    except Exception as e:
        print("Webhook error:", repr(e))

    return {"status": "ok"}
