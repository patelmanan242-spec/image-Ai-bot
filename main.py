from fastapi.responses import FileResponse, PlainTextResponse
import os
import re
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

VISUAL DIAGRAM & GRAPH GENERATION RULE:
1. Whenever a student asks for a diagram/graph OR when a concept, graph (SHM x-t/v-t/a-t curves, projectile motion, V-I curve, P-V diagram), ray diagram, circuit diagram, or free-body diagram (FBD) becomes clearer with a visual, DO NOT draw ASCII/text sketches and NEVER say you cannot generate images.
2. Instead, generate a clean, mathematically accurate SVG diagram directly at the END of your response wrapped inside [SVG_DIAGRAM] and [/SVG_DIAGRAM] tags.
3. Exact SVG styling rules:
   - Start with: <svg viewBox="0 0 600 350" xmlns="http://www.w3.org/2000/svg" style="background:#0a192f; border-radius:10px; width:100%; height:auto;">
   - Background: dark navy (#0a192f).
   - Main curves / waveforms / wires: glowing cyan (#00f5d4), stroke-width="2.5".
   - Vectors / highlights / peak markers / dashed lines: neon yellow (#fee440).
   - Axes, grids, and crisp labels: white (#f8fafc) and soft gray (#94a3b8), font-family="sans-serif".
   - Keep labels clear, uncluttered, and mathematically accurate (e.g., +A, -A, T/4, T/2, 3T/4, T, ωt, mg, N, f).
   - Close with </svg>
4. If NO visual diagram or graph is needed (e.g., greetings or pure definitions), do NOT include [SVG_DIAGRAM].
"""

# Stores last 10 turns per user_id (phone number for WhatsApp, session_id for Web)
sessions: dict[str, list[types.Content]] = defaultdict(list)


def ask_manan_ai(
    user_id: str,
    user_text: str = "",
    image_bytes: Optional[bytes] = None,
    mime_type: str = "image/jpeg",
    allow_svg: bool = True,
) -> Tuple[str, Optional[str]]:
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

    # Check if Gemini generated an SVG diagram inside [SVG_DIAGRAM]...[/SVG_DIAGRAM]
    generated_svg: Optional[str] = None
    match = re.search(r"\[SVG_DIAGRAM\](.*?)\[/SVG_DIAGRAM\]", raw_reply, flags=re.DOTALL)

    if match:
        svg_code = match.group(1).strip()
        clean_reply = re.sub(r"\[SVG_DIAGRAM\].*?\[/SVG_DIAGRAM\]", "", raw_reply, flags=re.DOTALL).strip()
        if allow_svg and svg_code.startswith("<svg"):
            generated_svg = svg_code
            print("SVG diagram generated successfully!")
    else:
        clean_reply = raw_reply

    # Save clean text in conversation history
    history.append(types.Content(role="model", parts=[types.Part.from_text(text=clean_reply)]))
    sessions[user_id] = history[-10:]

    return clean_reply, generated_svg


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
        # Strip data URL prefix if present (e.g., "data:image/jpeg;base64,...")
        b64_data = req.image.split(",", 1)[1] if "," in req.image else req.image
        image_bytes = base64.b64decode(b64_data)

    reply, generated_svg = ask_manan_ai(
        user_id=f"web_{req.session_id}",
        user_text=req.message,
        image_bytes=image_bytes,
        mime_type=req.mime_type,
        allow_svg=True,
    )
    return {
        "reply": reply,
        "svg": generated_svg,  # Raw SVG string if generated, else None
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
                reply_text, _ = ask_manan_ai(
                    f"wa_{sender}",
                    user_text=user_text,
                    allow_svg=False,  # WhatsApp text reply mate fast rakhva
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
                reply_text, _ = ask_manan_ai(
                    f"wa_{sender}",
                    user_text=caption,
                    image_bytes=img_resp.content,
                    mime_type=mime_type,
                    allow_svg=False,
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
