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
MODEL_ID = "gemini-3.5-flash-lite"  # Changed from gemini-3.5-flash-lite for stability
IMAGE_MODEL_ID = "gemini-2.5-flash-image"  # Native Gemini image generation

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
1. Whenever a student asks for a diagram/graph OR when a concept, graph (like SHM displacement-time, velocity-time, projectile trajectory, V-I curve), ray diagram, circuit diagram, or free-body diagram (FBD) becomes much clearer with a visual illustration, DO NOT draw ASCII/Unicode text sketches and NEVER claim you cannot generate images.
2. Instead, at the very END of your response, add a single special tag in this exact format:
[IMAGE_PROMPT: <detailed visual description of the physics diagram or graph>]
3. Guidelines for <detailed visual description>:
   - Always write the prompt inside [IMAGE_PROMPT: ...] in clear English (even if the explanation is in Gujarati).
   - Style instruction to include: "Clean educational physics textbook diagram on a dark navy background (#0a192f), glowing cyan (#00f5d4) main curves/lines, neon yellow (#fee440) vectors/highlights, crisp white labels and axes, high contrast, uncluttered."
   - Specify exact labels (e.g., "Sine wave starting at origin (0,0), y-axis labeled Displacement (x) with +A and -A, x-axis labeled Time (t) with T/4, T/2, 3T/4, T").
4. If NO visual diagram or graph is needed (e.g., greetings, simple definitions, or pure algebraic calculation), do NOT include the [IMAGE_PROMPT: ...] tag.
"""

# Stores last 10 turns per user_id (phone number for WhatsApp, session_id for Web)
sessions: dict[str, list[types.Content]] = defaultdict(list)


def generate_physics_diagram(image_prompt: str) -> Optional[str]:
    """Generates a Physics diagram/graph from prompt and returns Base64 PNG string."""
    try:
        print("Generating image with prompt:", image_prompt)
        response = client.models.generate_content(
            model=IMAGE_MODEL_ID,
            contents=image_prompt,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
            ),
        )
        for part in response.candidates[0].content.parts:
            if part.inline_data is not None and part.inline_data.data:
                print("Image generated successfully!")
                return base64.b64encode(part.inline_data.data).decode("utf-8")
        print("No inline_data image returned in response.")
    except Exception as e:
        print("Image generation error:", repr(e))
    return None


def ask_manan_ai(
    user_id: str,
    user_text: str = "",
    image_bytes: Optional[bytes] = None,
    mime_type: str = "image/jpeg",
    allow_image_gen: bool = True,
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

    # Check if Gemini requested a diagram/graph via [IMAGE_PROMPT: ...]
    generated_image_b64: Optional[str] = None
    match = re.search(r"\[IMAGE_PROMPT:\s*(.*?)\]", raw_reply, flags=re.DOTALL)

    if match:
        image_prompt = match.group(1).strip()
        print("Matched [IMAGE_PROMPT]:", image_prompt)
        # Strip the secret tag so the user never sees raw [IMAGE_PROMPT: ...] text
        clean_reply = re.sub(r"\[IMAGE_PROMPT:\s*.*?\]", "", raw_reply, flags=re.DOTALL).strip()

        if allow_image_gen and image_prompt:
            generated_image_b64 = generate_physics_diagram(image_prompt)
    else:
        print("No [IMAGE_PROMPT] tag found in model reply.")
        clean_reply = raw_reply

    # Save clean text in conversation history
    history.append(types.Content(role="model", parts=[types.Part.from_text(text=clean_reply)]))
    sessions[user_id] = history[-10:]

    return clean_reply, generated_image_b64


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

    reply, generated_img = ask_manan_ai(
        user_id=f"web_{req.session_id}",
        user_text=req.message,
        image_bytes=image_bytes,
        mime_type=req.mime_type,
        allow_image_gen=True,
    )
    return {
        "reply": reply,
        "image": generated_img,  # Base64 PNG string if generated, else None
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
                    allow_image_gen=False,  # WhatsApp text reply mate fast rakhva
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
                    allow_image_gen=False,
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
