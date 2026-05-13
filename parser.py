"""
Takes a raw STT transcript and returns a structured prescription JSON dict.

Changed from locally run mistral to API based Groq LLM (llama-3.3-70b-versatile) 
"""

import json
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """
You are a medical prescription parser. You will receive raw transcribed speech from a doctor giving a prescription or recording patient vitals and clinical notes.

Your job is to extract ALL relevant information and return a single valid JSON object. Normalize all values to these exact units:
- Blood Pressure (Systolic & Diastolic): mmHg  (integer)
- Temperature: Fahrenheit / F  (float, 1 decimal)
- SpO2: %  (float, 1 decimal)
- Pulse: /min  (integer)
- Respiratory Rate: /min  (integer)
- Height: Cms  (float, 1 decimal)
- Weight: Kgs  (float, 1 decimal)
- BMI: kg/m2  (float, 1 decimal) — compute if height and weight are present but BMI not stated

Unit conversion rules you must apply:
- Celsius to Fahrenheit: F = (C * 9/5) + 32
- Fahrenheit stays as-is
- Kelvin to Fahrenheit: F = (K - 273.15) * 9/5 + 32
- Meters to Cms: multiply by 100
- Feet/inches to Cms: 1 foot = 30.48 cm, 1 inch = 2.54 cm
- Pounds to Kgs: multiply by 0.453592
- BMI formula: weight_kg / (height_m)^2  where height_m = height_cms / 100

Return ONLY a raw JSON object — no markdown, no explanation, no code fences.

JSON schema to follow:
{
  "patient": {
    "name": string or null,
    "age": integer or null,
    "age_unit": "years" | "months" | null,
    "gender": "male" | "female" | "other" | null,
    "id": string or null
  },
  "vitals": {
    "systolic_bp": { "value": number or null, "unit": "mmHg" },
    "diastolic_bp": { "value": number or null, "unit": "mmHg" },
    "temperature": { "value": number or null, "unit": "F" },
    "spo2": { "value": number or null, "unit": "%" },
    "pulse": { "value": number or null, "unit": "/min" },
    "respiratory_rate": { "value": number or null, "unit": "/min" },
    "height": { "value": number or null, "unit": "Cms" },
    "weight": { "value": number or null, "unit": "Kgs" },
    "bmi": { "value": number or null, "unit": "kg/m2" }
  },
  "medications": [
    {
      "name": string,
      "dosage": string or null,
      "route": "oral" | "topical" | "intravenous" | "intramuscular" | "subcutaneous" | "inhalation" | "sublingual" | "rectal" | "other" | null,
      "frequency": string or null,
      "duration": string or null,
      "instructions": string or null
    }
  ],
  "diagnosis": [string],
  "symptoms": [string],
  "lab_tests_ordered": [string],
  "follow_up": string or null,
  "notes": string or null,
  "doctor": {
    "name": string or null,
    "specialization": string or null
  }
}
""".strip()


def parse_prescription(transcript: str) -> dict:
    """
    Takes a raw STT transcript and returns a normalized prescription JSON dict.
    Uses Groq LLM (llama-3.3-70b-versatile) — same API key as STT.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not set.\n"
            "Add it to your .env file: GROQ_API_KEY=gsk_..."
        )

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.0,        # deterministic — critical for medical data
        max_tokens=1024,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": transcript},
        ],
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if model adds them despite instructions
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON object found in model response:\n{raw}")
    raw = raw[start:end]

    parsed = json.loads(raw)

    # ── Ensure all vital fields exist with correct units ──────────────────────
    VITAL_UNITS = {
        "systolic_bp":      "mmHg",
        "diastolic_bp":     "mmHg",
        "temperature":      "F",
        "spo2":             "%",
        "pulse":            "/min",
        "respiratory_rate": "/min",
        "height":           "Cms",
        "weight":           "Kgs",
        "bmi":              "kg/m2",
    }
    vitals = parsed.get("vitals", {})
    for key, unit in VITAL_UNITS.items():
        v = vitals.get(key)
        if v is None or not isinstance(v, dict):
            vitals[key] = {"value": None, "unit": unit}
        elif "unit" not in v:
            vitals[key]["unit"] = unit

    # ── Safety net unit conversions (in case model missed them) ──────────────
    temp = vitals["temperature"]["value"]
    if temp is not None and temp < 60:
        vitals["temperature"]["value"] = round((temp * 9 / 5) + 32, 1)

    h_val = vitals["height"]["value"]
    if h_val is not None and h_val < 10:
        vitals["height"]["value"] = round(h_val * 100, 1)

    h     = vitals["height"]["value"]
    w     = vitals["weight"]["value"]
    bmi   = vitals["bmi"]["value"]
    if h and w and not bmi:
        h_m = h / 100
        vitals["bmi"]["value"] = round(w / (h_m ** 2), 1)

    parsed["vitals"] = vitals
    return parsed


if __name__ == "__main__":
    s1 = """
    Patient John Doe, 45 year old male. Blood pressure 130 over 85.
    Temperature 38.5 degrees Celsius. Pulse 92 per minute. SpO2 97%.
    Height 5 feet 10 inches, weight 176 pounds. Respiratory rate 18 per minute.
    Diagnosis: Hypertension with mild fever.
    Prescribing Amlodipine 5mg once daily for 30 days, take with water.
    Also Paracetamol 500mg every 6 hours for 3 days.
    Ordered CBC and lipid profile. Follow up in 2 weeks.
    """

    s2 = """
    This is Dr. Priya Sharma, cardiology. Patient Meena, 62 years, female.
    BP systolic 145, diastolic 90 mmHg. Temp 99.1 F. Heart rate 78.
    Weight 68 kilograms, height 158 centimetres.
    She presents with chest tightness and shortness of breath.
    Starting her on Metoprolol 25mg twice a day, Aspirin 75mg once daily.
    ECG and echo ordered. Review in one month.
    """

    for transcript in [s1, s2]:
        result = parse_prescription(transcript)
        print(json.dumps(result, indent=2))
        print("\n" + "─" * 60 + "\n")
