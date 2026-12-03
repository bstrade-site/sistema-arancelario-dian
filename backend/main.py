import os
import json
import tempfile
import traceback
import httpx
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
from google import genai
from google.genai import types

app = FastAPI(title="Motor Neuro-Simbólico de Clasificación Arancelaria DIAN v2.0")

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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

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
        "version": "2.0-multi-documento",
        "modelo": GEMINI_MODEL,
        "variables_ok": bool(SUPABASE_URL and SUPABASE_KEY and GEMINI_API_KEY)
    }

@app.post("/clasificar")
async def clasificar_mercancia(
    descripcion: str = Form(...),
    cliente_nit: str = Form(""),
    pais_origen: str = Form("No especificado"),
    subpartida_cliente: str = Form(""),
    contexto_clasificador: str = Form(""),
    archivos: List[UploadFile] = File(default=[])
):
    archivos_remotos_gemini = []
    rutas_temporales = []

    try:
        if not GEMINI_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
            return JSONResponse(
                status_code=400,
                content={"detail": "Falta configurar SUPABASE_URL, SUPABASE_KEY o GEMINI_API_KEY en Render."}
            )

        client = genai.Client(api_key=GEMINI_API_KEY)
        partes_entrada = []
        nombres_archivos = []

        # 1. Procesar MÚLTIPLES documentos (Catálogo, Manual, Fotos, Certificados, Factura)
        for arc in archivos:
            if not arc or not arc.filename:
                continue
            contenido = await arc.read()
            if not contenido:
                continue

            mime = arc.content_type or "application/pdf"
            nombres_archivos.append(f"{arc.filename} ({round(len(contenido)/1024, 1)} KB)")
            partes_entrada.append(f"[Documento adjunto: {arc.filename}]")

            # Si el archivo supera 3.5 MB (ej. manuales largos), usar Files API para no saturar memoria
            if len(contenido) > 3_500_000:
                sufijo = os.path.splitext(arc.filename)[1] or ".pdf"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=sufijo)
                tmp.write(contenido)
                tmp.close()
                rutas_temporales.append(tmp.name)

                subido = client.files.upload(
                    file=tmp.name,
                    config=types.UploadFileConfig(mime_type=mime, display_name=arc.filename)
                )
                archivos_remotos_gemini.append(subido)
                partes_entrada.append(subido)
            else:
                partes_entrada.append(types.Part.from_bytes(data=contenido, mime_type=mime))

        # 2. FASE 1: Auditoría Documental Cruzada y Perfilamiento Merceológico Completo
        prompt_fase_1 = f"""
        Eres un Ingeniero Merceólogo y Auditor Técnico Aduanero Senior en Colombia (DIAN - Decreto 1881 de 2021).
        Has recibido {len(nombres_archivos)} documentos soporte: {", ".join(nombres_archivos) if nombres_archivos else "Ninguno (solo texto)"}.

        DATOS SUMINISTRADOS POR EL CLASIFICADOR DE LA AGENCIA:
        - Descripción comercial/técnica: {descripcion}
        - País de origen declarado: {pais_origen}
        - Subpartida sugerida por el cliente / hipótesis a auditar: {subpartida_cliente or "Ninguna sugerida"}
        - Indicaciones u observaciones del clasificador: {contexto_clasificador or "Ninguna"}

        INSTRUCCIONES CRÍTICAS DE EXTRACCIÓN:
        1. Cruza TODOS los documentos adjuntos entre sí (no te quedes solo con la portada o tabla de un catálogo si el manual técnico explica el principio real de funcionamiento).
        2. Detecta si es una máquina o producto MULTIFUNCIÓN (Nota 3 Sección XVI) e identifica cuál es su FUNCIÓN PRINCIPAL estructural frente a funciones accesorias u opcionales.
        3. Audita consistencia documental: verifica si hay contradicciones entre documentos (ej. modelos de motor, potencias kW, series o años distintos entre fichas técnicas, placas fotográficas y certificados).
        4. Incluye en 'capitulos_candidatos' tanto los capítulos que tú deduzcas como el capítulo de 2 dígitos de la subpartida sugerida por el cliente (si indicó alguna).

        Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
        {{
          "nombre_tecnico": "nombre técnico exacto",
          "que_es": "naturaleza, estructura física y sistema motriz/operativo",
          "como_esta_hecho": "componentes principales, configuración estándar vs accesorios opcionales",
          "para_que_sirve": "función principal que caracteriza al conjunto y funciones secundarias/alternativas",
          "es_multifuncion": false,
          "inconsistencias_entre_documentos": ["lista de discrepancias encontradas entre placas, fichas, certificados o catálogos, o [] si todo coincide"],
          "informacion_faltante_critica": ["datos ausentes en factura/empaque que podrían cambiar la subpartida"],
          "capitulos_candidatos": ["84"]
        }}
        """

        resp_1 = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=partes_entrada + [prompt_fase_1],
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
        )
        perfil = limpiar_json(resp_1.text)
        capitulos = list(set(perfil.get("capitulos_candidatos", [])))
        if subpartida_cliente and len(subpartida_cliente.strip()) >= 2 and subpartida_cliente.strip()[:2].isdigit():
            cap_cli = subpartida_cliente.strip()[:2]
            if cap_cli not in capitulos:
                capitulos.append(cap_cli)

        # 3. FASE 2: Consulta Determinista en Supabase
        subpartidas_db, notas_db, resoluciones_db, historial_db = [], [], [], []
        async with httpx.AsyncClient(timeout=20.0) as http:
            if capitulos:
                caps_str = ",".join([f'"{str(c).zfill(2)}"' for c in capitulos])
                r_aran = await http.get(f"{SUPABASE_URL}/rest/v1/arancel_dian?capitulo=in.({caps_str})&select=*&limit=300", headers=sb_headers())
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

                r_notas = await http.get(f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_str})&select=*", headers=sb_headers())
                if r_notas.status_code == 200:
                    notas_db = r_notas.json()

            r_res = await http.get(f"{SUPABASE_URL}/rest/v1/resoluciones_dian?select=*&limit=25", headers=sb_headers())
            if r_res.status_code == 200:
                resoluciones_db = r_res.json()

            r_hist = await http.get(f"{SUPABASE_URL}/rest/v1/historial_agencia?select=cliente_nit,nombre_mercancia,subpartida_10_digitos&order=fecha_registro.desc&limit=30", headers=sb_headers())
            if r_hist.status_code == 200:
                historial_db = r_hist.json()

        # 4. FASE 3: Juicio Contradictorio Arancelario (RGI 1-6 + Evaluación de Hipótesis del Cliente)
        prompt_fase_2 = f"""
        Actúa como Comité Técnico de Clasificación Arancelaria de una Agencia de Aduanas Nivel 1 en Colombia (DIAN).
        Debes emitir un Dictamen Técnico infalible bajo el Decreto 1881 de 2021 (y modificatorios), RGI 1 a 6, Notas de Sección/Capítulo/Subpartida, Notas Explicativas OMA y debida diligencia de la Ley 2586 de 2026.

        PERFIL AUDITADO DE LOS DOCUMENTOS: {json.dumps(perfil, ensure_ascii=False)}
        SUBPARTIDA SUGERIDA POR EL CLIENTE: "{subpartida_cliente or 'No indicada'}"
        OBSERVACIONES DEL CLASIFICADOR DE LA AGENCIA: "{contexto_clasificador or 'Ninguna'}"
        PAÍS DE ORIGEN: {pais_origen} | IMPORTADOR: {cliente_nit}

        DATOS EN BASE LOCAL SUPABASE:
        - Subpartidas locales: {json.dumps(subpartidas_db, ensure_ascii=False)}
        - Notas legales locales: {json.dumps(notas_db, ensure_ascii=False)}
        - Resoluciones DIAN: {json.dumps(resoluciones_db, ensure_ascii=False)}
        - Historial Agencia: {json.dumps(historial_db, ensure_ascii=False)}

        REGLAS DE ORO PARA EVITAR ERRORES DE CLASIFICACIÓN:
        1. MÁQUINAS MULTIFUNCIÓN (Nota 3 Sección XVI + RGI 6): Si un equipo realiza varias funciones (ej. hincar pilotes por impacto y opcionalmente perforar con barrena), clasifícalo por la FUNCIÓN PRINCIPAL que caracteriza su diseño estructural, NO por un parámetro secundario de tabla. Recuerda además verificar cuándo una subpartida de 1 guión (ej. 8430.10 martinetes) cubre tanto modelos autopropulsados como no autopropulsados sin enviarlos por error a "las demás máquinas de sondeo/perforación" (8430.41).
        2. AUDITORÍA DE LA SUBPARTIDA DEL CLIENTE: Si 'SUBPARTIDA SUGERIDA POR EL CLIENTE' tiene un código, estás OBLIGADO a evaluarlo imparcialmente. Si el cliente tiene la razón técnica, adopta su subpartida y fundamenta legalmente por qué prevalece sobre otras candidatas. Si el cliente está equivocado, demuestra con RGI y Notas Legales exactamente por qué se descarta.
        3. CALIBRACIÓN HONESTA DE CERTEZA (PROHIBIDO EXCESO DE CONFIANZA):
           - Solo usa "VERDE" (90-99%) cuando los documentos son completos, consistentes y no depende de cómo venga configurada la mercancía en factura.
           - Usa "AMARILLO" (70-89%) si hay funciones múltiples donde debe verificarse en factura/empaque qué cabezal o accesorio viene efectivamente importado, o si detectaste inconsistencias documentales entre anexos.
           - Usa "ROJO" (<70%) si falta composición/principio esencial indispensable para decidir.
        4. Incluye en 'alertas_y_preguntas_importador' TODAS las inconsistencias documentales halladas (ej. certificados o fichas de motor que no coincidan con la placa física) y controles especiales en Colombia (ej. Maquinaria Amarilla MinTransporte/GPS/Licencia Previa en partidas 84.29/84.30, ANLA, INVIMA, RETIE).

        Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
        {{
          "subpartida_10_digitos": "XXXX.XX.XX.XX",
          "descripcion_arancelaria": "Texto oficial de la subpartida a 10 dígitos",
          "verificado_en_bd_local": false,
          "semaforo_certeza": "VERDE",
          "porcentaje_confianza": 92,
          "evaluacion_hipotesis_cliente": "Análisis directo confirmando o refutando técnicamente la subpartida sugerida por el cliente (o 'No se indicó subpartida previa del cliente')",
          "inconsistencias_documentales": ["Lista clara de contradicciones detectadas entre los PDFs/fotos cargados, o [] si todo es consistente"],
          "perfil_merceologico": {{
            "nombre_tecnico": "...",
            "que_es": "...",
            "como_esta_hecho": "...",
            "para_que_sirve": "..."
          }},
          "paso_a_paso_rgi": [
            "1. Sección y Capítulo (Notas Legales y Nota 3 Sección XVI si aplica): ...",
            "2. Partida a 4 dígitos (RGI 1 / 2 / 3): ...",
            "3. Subpartida SA (6 dígitos) y NANDINA (8 dígitos) por RGI 6 (comparación estricta de mismo nivel de guiones): ...",
            "4. Subpartida Nacional DIAN (10 dígitos - Decreto 1881 de 2021): ..."
          ],
          "codigos_descartados": ["Subpartida X: motivo técnico/legal exacto por el que se descarta frente a la elegida"],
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
            model=GEMINI_MODEL,
            contents=partes_entrada + [prompt_fase_2],
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
        )
        resultado = limpiar_json(resp_2.text)
        resultado["documentos_analizados"] = nombres_archivos
        return resultado

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Detalle técnico del servidor: {str(e)}"})

    finally:
        # Limpiar archivos temporales locales y en Gemini Files API
        for ruta in rutas_temporales:
            try:
                os.remove(ruta)
            except Exception:
                pass
        if GEMINI_API_KEY and archivos_remotos_gemini:
            try:
                c_clean = genai.Client(api_key=GEMINI_API_KEY)
                for f_rem in archivos_remotos_gemini:
                    c_clean.files.delete(name=f_rem.name)
            except Exception:
                pass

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
