
import os
import json
import traceback
from typing import Dict, Any, Optional

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

REQUIRED_KEYS = ["title","executive_summary","participants","customer","themes","timeline","action_items","risks","customer_sentiment","customer_quotes"]

class LLMClient:
    def __init__(self, api_key: Optional[str] = None):
        if OpenAI is None:
            raise RuntimeError("openai package non installato.")
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        print(f"[DEBUG] LLMClient init - API key: {'present' if api_key else 'MISSING'}")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY non impostata.")
        
        try:
            self.client = OpenAI(api_key=api_key)
            print(f"[DEBUG] OpenAI client created successfully")
        except Exception as e:
            print(f"[ERROR] Failed to create OpenAI client: {e}")
            raise

    def analyze_call(self, transcript: str, model: Optional[str] = None) -> Dict[str, Any]:
        model = model or os.getenv("TEXT_MODEL", "gpt-4o-mini")
        sys = (
            "Sei un analista di conversazioni CLIENTE-FORNITORE. "
            "Ricevi un transcript (con possibili speaker e timecode). "
            "DEVI rispondere in JSON **valido** con le seguenti chiavi obbligatorie: "
            "title, executive_summary, participants, customer, themes, timeline, action_items, risks, customer_sentiment, customer_quotes. "
            "La sentiment analysis è **solo sul CLIENTE**."
        )
        schema_hint = {
            "title":"string",
            "executive_summary":"string",
            "participants":{"Cliente?":"descrizione","Fornitore?":"descrizione"},
            "customer":{"label":"Cliente","confidence":0.0,"rationale":["..."]},
            "themes":[{"theme":"...","details":"..."}],
            "timeline":["HH:MM:SS – evento ..."],
            "action_items":["..."],
            "risks":["..."],
            "customer_sentiment":{"label":"Very Negative|Negative|Neutral|Positive|Very Positive","score":0.0,"emotions":["..."],"rationale":["..."]},
            "customer_quotes":["..."]
        }
        user = f"Transcript:\n{transcript}\n\nRispondi SOLO con JSON secondo questo schema minimo:\n{json.dumps(schema_hint, ensure_ascii=False)}"
        print(f"[DEBUG] Starting LLM analysis with model: {model}")
        print(f"[DEBUG] Transcript length: {len(transcript)} chars")
        
        try:
            print(f"[DEBUG] Calling OpenAI API...")
            chat = self.client.chat.completions.create(
                model=model,
                messages=[{"role":"system","content":sys},{"role":"user","content":user}],
                response_format={"type":"json_object"}
            )
            print(f"[DEBUG] API call successful")
            content = chat.choices[0].message.content
            print(f"[DEBUG] Raw API response: {content[:200]}..." if content and len(content) > 200 else f"[DEBUG] Raw API response: {content}")
            
            if not content or content.strip() == "":
                print(f"[ERROR] Empty response from OpenAI API")
                raise ValueError("Empty response from API")
            
            print(f"[DEBUG] Parsing JSON response...")
            data = json.loads(content)
            print(f"[DEBUG] JSON parsing successful. Keys: {list(data.keys())}")
            
        except json.JSONDecodeError as e:
            print(f"[ERROR] JSON decode error: {e}")
            print(f"[ERROR] Content that failed to parse: {content}")
            print(f"[ERROR] Full traceback: {traceback.format_exc()}")
            # Fallback to default structure if JSON parsing fails
            data = {
                "title": "Errore parsing JSON",
                "executive_summary": f"Errore nel parsing della risposta LLM: {str(e)}",
                "participants": {},
                "customer": {"label": "Cliente", "confidence": 0.0, "rationale": ["Parsing fallito."]},
                "themes": [],
                "timeline": [],
                "action_items": [],
                "risks": [],
                "customer_sentiment": {"label": "Neutral", "score": 0.0, "emotions": [], "rationale": ["Parsing JSON fallito."]},
                "customer_quotes": []
            }
        except Exception as e:
            print(f"[ERROR] General API error: {e}")
            print(f"[ERROR] Full traceback: {traceback.format_exc()}")
            # Fallback to default structure if API fails
            data = {
                "title": "Errore API",
                "executive_summary": f"Errore nell'API LLM: {str(e)}",
                "participants": {},
                "customer": {"label": "Cliente", "confidence": 0.0, "rationale": ["API fallita."]},
                "themes": [],
                "timeline": [],
                "action_items": [],
                "risks": [],
                "customer_sentiment": {"label": "Neutral", "score": 0.0, "emotions": [], "rationale": ["API non riuscita."]},
                "customer_quotes": []
            }

        # Ensure required keys; repair if needed
        missing = [k for k in REQUIRED_KEYS if k not in data]
        if missing or not data.get("customer_sentiment"):
            data = self._repair_json(data, transcript, model, missing)

        # Final fallback to safe defaults
        data.setdefault("customer_sentiment", {"label":"Neutral","score":0.0,"emotions":[],"rationale":["Non chiaramente deducibile."]})
        return data

    def _repair_json(self, partial: Dict[str, Any], transcript: str, model: str, missing_keys=None) -> Dict[str, Any]:
        try:
            prompt = (
                "Hai prodotto questo JSON parziale, ma mancano alcune chiavi obbligatorie "
                f"{missing_keys}. Integra **solo** i campi mancanti, mantenendo gli altri invariati. "
                "La sentiment analysis deve essere SOLO sul CLIENTE e includere label, score [-1,1], emotions (max 3), rationale."
            )
            chat = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role":"system","content":"Completa il JSON mancante senza cambiare i campi esistenti."},
                    {"role":"user","content":f"Transcript:\n{transcript}\n\nJSON parziale:\n{json.dumps(partial, ensure_ascii=False)}\n\n{prompt}"},
                ],
                response_format={"type":"json_object"},
            )
            content = chat.choices[0].message.content
            if not content or content.strip() == "":
                raise ValueError("Empty repair response from API")
            data = json.loads(content)
            # merge onto partial
            merged = dict(partial)
            merged.update(data)
            return merged
        except Exception as e:
            print(f"JSON repair failed: {e}")
            # last resort: fill with safe defaults
            merged = dict(partial)
            merged.setdefault("title","—")
            merged.setdefault("executive_summary","—")
            merged.setdefault("participants",{})
            merged.setdefault("customer",{"label":"Cliente","confidence":0.0,"rationale":["Non certo."]})
            merged.setdefault("themes",[])
            merged.setdefault("timeline",[])
            merged.setdefault("action_items",[])
            merged.setdefault("risks",[])
            merged.setdefault("customer_quotes",[])
            merged.setdefault("customer_sentiment",{"label":"Neutral","score":0.0,"emotions":[],"rationale":["Non chiaramente deducibile."]})
            return merged
