import os
import json
import traceback
import httpx
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
from google import genai
from google.genai import types

app = FastAPI(title="Motor Neuro-Simbólico de Clasificación Arancelaria DIAN")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

def sb_headers():
    headers = {
        "apikey": SUPABASE_KEY,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }
    if SUPABASE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_KEY}"
    return headers

def limpiar_json(texto: str) -> dict:
    limpio = texto.strip()
    if limpio.startswith("```"):
        limpio = limpio.split("\n", 1)[-1]
        if limpio.endswith("```"):
            limpio = limpio[:-3]
    return json.loads(limpio.strip())

@app.get("/")
def estado_servidor():
    return {
        "estado": "activo",
        "sistema": "Clasificador Arancelario DIAN 10 Dígitos",
        "variables_ok": bool(SUPABASE_URL and SUPABASE_KEY and GEMINI_API_KEY)
    }

@app.post("/clasificar")
async def clasificar_mercancia(
    descripcion: str = Form(...),
    cliente_nit: str = Form(""),
    pais_origen: str = Form("No especificado"),
    archivo: Optional[UploadFile] = File(None)
):
    try:
        if not GEMINI_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
            return JSONResponse(
                status_code=400,
                content={"detail": "Falta configurar SUPABASE_URL, SUPABASE_KEY o GEMINI_API_KEY en Render -> Environment."}
            )

        client = genai.Client(api_key=GEMINI_API_KEY)
        partes_entrada = []

        if archivo and archivo.filename:
            contenido_bytes = await archivo.read()
            if contenido_bytes:
                mime = archivo.content_type or "application/pdf"
                partes_entrada.append(types.Part.from_bytes(data=contenido_bytes, mime_type=mime))

        prompt_fase_1 = f"""
        Eres un Ingeniero Merceólogo Senior experto en el Sistema Armonizado y el Arancel de Aduanas de Colombia (DIAN - Decreto 1881 de 2021).
        Analiza la descripción suministrada y el documento adjunto (si existe).
        - Descripción: {descripcion}
        - País de origen declarado: {pais_origen}

        Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
        {{
          "nombre_tecnico": "nombre técnico estandarizado",
          "que_es": "naturaleza o materia constitutiva exacta",
          "como_esta_hecho": "composición porcentual, grado de elaboración, presentación o acondicionamiento",
          "para_que_sirve": "función principal o uso técnico determinante",
          "informacion_faltante_critica": [],
          "capitulos_candidatos": ["84"],
          "palabras_clave_busqueda": ["palabra1", "palabra2"]
        }}
        """

        resp_1 = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=partes_entrada + [prompt_fase_1],
            config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json")
        )
        perfil = limpiar_json(resp_1.text)
        capitulos = perfil.get("capitulos_candidatos", [])

        subpartidas_db = []
        notas_db = []
        resoluciones_db = []
        historial_db = []

        async with httpx.AsyncClient(timeout=20.0) as http:
            if capitulos:
                caps_str = ",".join([f'"{str(c).zfill(2)}"' for c in capitulos])
                r_aran = await http.get(f"{SUPABASE_URL}/rest/v1/arancel_dian?capitulo=in.({caps_str})&select=*&limit=250", headers=sb_headers())
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

                r_notas = await http.get(f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_str})&select=*", headers=sb_headers())
                if r_notas.status_code == 200:
                    notas_db = r_notas.json()

            r_res = await http.get(f"{SUPABASE_URL}/rest/v1/resoluciones_dian?select=*&limit=20", headers=sb_headers())
            if r_res.status_code == 200:
                resoluciones_db = r_res.json()

            r_hist = await http.get(f"{SUPABASE_URL}/rest/v1/historial_agencia?select=cliente_nit,nombre_mercancia,subpartida_10_digitos&order=fecha_registro.desc&limit=25", headers=sb_headers())
            if r_hist.status_code == 200:
                historial_db = r_hist.json()

        prompt_fase_2 = f"""
        Actúa como Jefe de Clasificación Arancelaria de una Agencia de Aduanas en Colombia (DIAN).
        Emite un Dictamen Técnico riguroso aplicando las Reglas Generales Interpretativas (RGI 1 a 6), Notas de Sección/Capítulo, Notas NANDINA y el Decreto 1881 de 2021, cumpliendo el estándar de debida diligencia documental de la Ley 2586 de 2026.

        PERFIL MERCEOLÓGICO EXTRAÍDO: {json.dumps(perfil, ensure_ascii=False)}
        PAÍS DE ORIGEN: {pais_origen} | CLIENTE/NIT: {cliente_nit}
        SUBPARTIDAS EN BASE LOCAL SUPABASE: {json.dumps(subpartidas_db, ensure_ascii=False)}
        NOTAS LEGALES EN BASE LOCAL: {json.dumps(notas_db, ensure_ascii=False)}
        RESOLUCIONES DIAN: {json.dumps(resoluciones_db, ensure_ascii=False)}
        HISTORIAL AGENCIA: {json.dumps(historial_db, ensure_ascii=False)}

        REGLAS:
        1. Si coincide con una subpartida de 'SUBPARTIDAS EN BASE LOCAL SUPABASE', elige exactamente ese código y sus tarifas oficiales, marcando "verificado_en_bd_local": true.
        2. Si ese capítulo aún no está cargado en la tabla local, determina la subpartida colombiana de 10 dígitos según NANDINA / Decreto 1881 de 2021 y marca "verificado_en_bd_local": false.
        3. Jamás elijas "Los demás" sin descartar explícitamente las subpartidas específicas previas del mismo nivel de guiones (RGI 6).

        Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
        {{
          "subpartida_10_digitos": "XXXX.XX.XX.XX",
          "descripcion_arancelaria": "Texto de la subpartida",
          "verificado_en_bd_local": true,
          "semaforo_certeza": "VERDE",
          "porcentaje_confianza": 95,
          "perfil_merceologico": {{
            "nombre_tecnico": "...",
            "que_es": "...",
            "como_esta_hecho": "...",
            "para_que_sirve": "..."
          }},
          "paso_a_paso_rgi": [
            "1. Sección y Capítulo (Notas Legales): ...",
            "2. Partida de 4 dígitos (RGI 1 / 2 / 3): ...",
            "3. Subpartida SA (6 dígitos) y NANDINA (8 dígitos) por RGI 6: ...",
            "4. Desdoblamiento Nacional DIAN (10 dígitos - Decreto 1881/2021): ..."
          ],
          "codigos_descartados": ["..."],
          "precedentes_aplicados": "...",
          "liquidacion_tributaria": {{
            "gravamen_arancelario": "...",
            "iva": "...",
            "preferencia_tlc": "..."
          }},
          "restricciones_y_vuce": {{
            "regimen": "...",
            "vistos_buenos": "...",
            "plantilla_descripcion_minima": "..."
          }},
          "alertas_y_preguntas_importador": ["..."]
        }}
        """

        resp_2 = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=partes_entrada + [prompt_fase_2],
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
        )
        return limpiar_json(resp_2.text)

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"detail": f"Detalle técnico del servidor: {str(e)}"}
        )

class RegistroHistorial(BaseModel):
    cliente_nit: str
    nombre_mercancia: str
    subpartida_10_digitos: str
    certeza: str
    perfil_merceologico: dict
    sustento_rgi: str
    liquidacion_y_vuce: dict

@app.post("/historial")
async def guardar_historial(datos: RegistroHistorial):
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.post(
            f"{SUPABASE_URL}/rest/v1/historial_agencia",
            headers=sb_headers(),
            json=datos.model_dump()
        )
        if r.status_code not in (200, 201):
            return JSONResponse(status_code=400, content={"detail": f"Error Supabase: {r.text}"})
        return {"mensaje": "Guardado exitosamente", "dato": r.json()}

@app.get("/historial")
async def listar_historial():
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.get(
            f"{SUPABASE_URL}/rest/v1/historial_agencia?select=*&order=fecha_registro.desc&limit=50",
            headers=sb_headers()
        )
        return r.json() if r.status_code == 200 else []
