import os
import json
import re
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from google import genai
from google.genai import types

app = FastAPI(title="Motor Neuro-Simbólico de Clasificación Arancelaria DIAN")

# Permitir conexión directa desde Netlify sin claves ni bloqueos CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

def sb_headers():
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

@app.get("/")
def estado_servidor():
    return {"estado": "activo", "sistema": "Clasificador Arancelario DIAN 10 Dígitos"}

@app.post("/clasificar")
async def clasificar_mercancia(
    descripcion: str = Form(...),
    cliente_nit: str = Form(""),
    pais_origen: str = Form("No especificado"),
    archivo: Optional[UploadFile] = File(None)
):
    if not GEMINI_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
        raise HTTPException(status_code=500, detail="Faltan variables de entorno en Render (SUPABASE_URL, SUPABASE_KEY o GEMINI_API_KEY).")

    client = genai.Client(api_key=GEMINI_API_KEY)
    partes_entrada = []

    # 1. Procesar documento adjunto (PDF, Ficha Técnica, MSDS, Factura o Imagen)
    if archivo and archivo.filename:
        contenido_bytes = await archivo.read()
        mime = archivo.content_type or "application/pdf"
        partes_entrada.append(types.Part.from_bytes(data=contenido_bytes, mime_type=mime))

    # 2. FASE 1: Perfilamiento Merceológico y Detección de Capítulos Candidatos
    prompt_fase_1 = f"""
    Eres un Ingeniero Merceólogo Senior experto en el Sistema Armonizado y el Arancel de Aduanas de Colombia (DIAN - Decreto 1881 de 2021).
    Analiza la descripción suministrada y el documento adjunto (si existe).
    Datos del usuario:
    - Descripción: {descripcion}
    - País de origen declarado: {pais_origen}

    Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
    {{
      "nombre_tecnico": "nombre técnico estandarizado",
      "que_es": "naturaleza o materia constitutiva exacta",
      "como_esta_hecho": "composición porcentual, grado de elaboración, presentación o acondicionamiento",
      "para_que_sirve": "función principal o uso técnico determinante",
      "informacion_faltante_critica": ["lista de datos técnicos indispensables que faltan para decidir entre dos subpartidas, o lista vacía [] si es suficiente"],
      "capitulos_candidatos": ["lista de hasta 2 capítulos de 2 dígitos en texto, ej: '84', '85'"],
      "palabras_clave_busqueda": ["3 palabras clave simples para buscar en resoluciones"]
    }}
    """
    partes_fase_1 = partes_entrada + [prompt_fase_1]
    resp_1 = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=partes_fase_1,
        config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json")
    )
    perfil = json.loads(resp_1.text)
    capitulos = perfil.get("capitulos_candidatos", [])

    # 3. FASE 2: Consulta Determinista en Supabase (Arancel DIAN, Notas, Resoluciones e Historial)
    subpartidas_db = []
    notas_db = []
    resoluciones_db = []
    historial_db = []

    async with httpx.AsyncClient(timeout=20.0) as http:
        if capitulos:
            caps_str = ",".join([f'"{c.zfill(2)}"' for c in capitulos])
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

    # 4. FASE 3: Decisión Jurídico-Arancelaria Paso a Paso (RGI 1 a 6 + Ley 2586 de 2026)
    prompt_fase_2 = f"""
    Actúa como Jefe de Clasificación Arancelaria de una Agencia de Aduanas en Colombia (DIAN).
    Debes emitir un Dictamen Técnico riguroso aplicando las Reglas Generales Interpretativas (RGI 1 a 6), Notas de Sección/Capítulo, Notas NANDINA y el Decreto 1881 de 2021 (y sus modificatorios), cumpliendo el estándar de debida diligencia documental de la Ley 2586 de 2026.

    PERFIL MERCEOLÓGICO EXTRAÍDO:
    {json.dumps(perfil, ensure_ascii=False)}
    PAÍS DE ORIGEN: {pais_origen} | CLIENTE/NIT: {cliente_nit}

    SUBPARTIDAS ENCONTRADAS EN TU BASE DE DATOS LOCAL SUPABASE:
    {json.dumps(subpartidas_db, ensure_ascii=False)}

    NOTAS LEGALES EN BASE LOCAL:
    {json.dumps(notas_db, ensure_ascii=False)}

    RESOLUCIONES DIAN Y PRECEDENTES HISTÓRICOS DE LA AGENCIA:
    Resoluciones: {json.dumps(resoluciones_db, ensure_ascii=False)}
    Historial clientes: {json.dumps(historial_db, ensure_ascii=False)}

    REGLAS ESTRICTAS DE DECISIÓN:
    1. Si la mercancía coincide con una subpartida de 'SUBPARTIDAS ENCONTRADAS EN TU BASE DE DATOS LOCAL SUPABASE', DEBES elegir exactamente ese código y copiar sus tributos, VUCE y descripción mínima oficiales, marcando "verificado_en_bd_local": true.
    2. Si el capítulo de esta mercancía aún no ha sido cargado en la tabla local (lista vacía o sin el desdoblamiento exacto), determina la subpartida colombiana de 10 dígitos exacta según la estructura NANDINA / Decreto 1881 de 2021, marca "verificado_en_bd_local": false e indica que debe validarse el código en el perfil MUISCA DIAN antes de declarar.
    3. Jamás uses una subpartida residual ("Los demás") sin explicar por qué se descartaron las subpartidas específicas anteriores del mismo nivel de guiones (RGI 6).
    4. Si 'informacion_faltante_critica' tiene elementos que impiden asegurar los 10 dígitos al 100%, pon certeza "AMARILLO" o "ROJO" y redacta las preguntas exactas para el importador.

    Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
    {{
      "subpartida_10_digitos": "XXXX.XX.XX.XX",
      "descripcion_arancelaria": "Texto de la subpartida",
      "verificado_en_bd_local": true,
      "semaforo_certeza": "VERDE | AMARILLO | ROJO",
      "porcentaje_confianza": 95,
      "perfil_merceologico": {{
        "nombre_tecnico": "...",
        "que_es": "...",
        "como_esta_hecho": "...",
        "para_que_sirve": "..."
      }},
      "paso_a_paso_rgi": [
        "1. Análisis a nivel de Sección y Capítulo (Notas Legales incluyentes y excluyentes): ...",
        "2. Determinación de Partida de 4 dígitos (Aplicación de RGI 1, y RGI 2 o 3 si aplica): ...",
        "3. Apertura a Subpartida SA (6 dígitos) y NANDINA (8 dígitos) por RGI 6: ...",
        "4. Desdoblamiento Nacional Colombiano (10 dígitos - Decreto 1881/2021): ..."
      ],
      "codigos_descartados": [
        "Partida/Subpartida X: descartada porque..."
      ],
      "precedentes_aplicados": "Detalle si coincidió con Resolución DIAN o historial del cliente, o indicar 'Sin precedente idéntico registrado'",
      "liquidacion_tributaria": {{
        "gravamen_arancelario": "ej. 5%",
        "iva": "ej. 19% (o Excluido/Exento citando Art. Estatuto Tributario)",
        "preferencia_tlc": "Análisis de desgravación para el país de origen indicado ({pais_origen}) y requisito de Certificado de Origen"
      }},
      "restricciones_y_vuce": {{
        "regimen": "Libre Importación | Licencia Previa",
        "vistos_buenos": "Entidades aplicables (INVIMA, ICA, ANLA, RETIE, RETIQ, MinDefensa, SIC, etc.)",
        "plantilla_descripcion_minima": "Borrador listo para casilla de descripción de la Declaración de Importación según Res. 057 de 2015"
      }},
      "alertas_y_preguntas_importador": ["Preguntas al cliente o documentos soporte requeridos para blindar fiscalización DIAN"]
    }}
    """

    resp_2 = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=partes_entrada + [prompt_fase_2],
        config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
    )
    resultado = json.loads(resp_2.text)
    return resultado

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
            raise HTTPException(status_code=400, detail=f"Error guardando en Supabase: {r.text}")
        return {"mensaje": "Guardado exitosamente en la base histórica", "dato": r.json()}

@app.get("/historial")
async def listar_historial():
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.get(
            f"{SUPABASE_URL}/rest/v1/historial_agencia?select=*&order=fecha_registro.desc&limit=50",
            headers=sb_headers()
        )
        if r.status_code != 200:
            return []
        return r.json()
