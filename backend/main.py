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

app = FastAPI(title="Motor Neuro-Simbólico de Clasificación y Requisitos Aduaneros DIAN v2.1")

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
        "version": "2.1-vuce-cobertura",
        "modelo": GEMINI_MODEL,
        "variables_ok": bool(SUPABASE_URL and SUPABASE_KEY and GEMINI_API_KEY)
    }

@app.get("/cobertura")
async def auditar_cobertura_supabase():
    """Indica exactamente qué capítulos del Arancel DIAN (01-98) están cargados y cuáles faltan."""
    todos_los_capitulos = [str(i).zfill(2) for i in range(1, 99) if i != 77]
    conteo_por_capitulo = {c: 0 for c in todos_los_capitulos}

    async with httpx.AsyncClient(timeout=25.0) as http:
        offset = 0
        limite = 1000
        while True:
            r = await http.get(
                f"{SUPABASE_URL}/rest/v1/arancel_dian?select=capitulo&limit={limite}&offset={offset}",
                headers=sb_headers()
            )
            if r.status_code != 200:
                break
            filas = r.json()
            if not filas:
                break
            for fila in filas:
                cap = str(fila.get("capitulo", "")).strip().zfill(2)
                if cap in conteo_por_capitulo:
                    conteo_por_capitulo[cap] += 1
            if len(filas) < limite:
                break
            offset += limite

    completos = [c for c, n in conteo_por_capitulo.items() if n >= 15]
    parciales = [{"capitulo": c, "subpartidas": n} for c, n in conteo_por_capitulo.items() if 0 < n < 15]
    faltantes = [c for c, n in conteo_por_capitulo.items() if n == 0]

    return {
        "total_subpartidas_cargadas": sum(conteo_por_capitulo.values()),
        "capitulos_completos": completos,
        "capitulos_parciales": parciales,
        "capitulos_faltantes": faltantes,
        "detalle_completo": conteo_por_capitulo
    }

@app.post("/clasificar")
async def clasificar_mercancia(
    descripcion: str = Form(...),
    cliente_nit: str = Form(""),
    pais_origen: str = Form("No especificado"),
    estado_mercancia: str = Form("Nueva"),
    subpartida_cliente: str = Form(""),
    contexto_clasificador: str = Form(""),
    archivos: List[UploadFile] = File(default=[])
):
    archivos_remotos_gemini = []
    rutas_temporales = []

    try:
        if not GEMINI_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
            return JSONResponse(status_code=400, content={"detail": "Faltan llaves en Render."})

        client = genai.Client(api_key=GEMINI_API_KEY)
        partes_entrada = []
        nombres_archivos = []

        for arc in archivos:
            if not arc or not arc.filename:
                continue
            contenido = await arc.read()
            if not contenido:
                continue

            mime = arc.content_type or "application/pdf"
            nombres_archivos.append(f"{arc.filename} ({round(len(contenido)/1024, 1)} KB)")
            partes_entrada.append(f"[Documento adjunto: {arc.filename}]")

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

        # FASE 1: Perfil Merceológico + Detección de Disparadores VUCE (Motor, kW, A/C, Químicos, Uso humano, etc.)
        prompt_fase_1 = f"""
        Eres un Ingeniero Merceólogo y Auditor de Cumplimiento Aduanero Senior en Colombia (DIAN / VUCE).
        Documentos recibidos ({len(nombres_archivos)}): {", ".join(nombres_archivos) if nombres_archivos else "Solo texto"}.
        - Descripción: {descripcion}
        - Estado de la mercancía: {estado_mercancia}
        - País de origen: {pais_origen}
        - Subpartida sugerida por cliente: {subpartida_cliente or "Ninguna"}
        - Indicaciones del clasificador: {contexto_clasificador or "Ninguna"}

        Extrae un perfil técnico exhaustivo y verifica TODOS los atributos que activan vistos buenos en Colombia:
        - Si tiene motor: tipo de combustible (diésel/gasolina/eléctrico), potencia neta exacta en kW, si es fuente móvil de carretera o fuera de carretera, idioma de la placa del motor.
        - Si tiene sistema de aire acondicionado o gases refrigerantes (Protocolo de Montreal).
        - Si tiene contacto humano/animal/agrícola/alimentos (INVIMA/ICA), aparatos eléctricos/telecomunicaciones (RETIE/RETIQ/CRC), sustancias controladas (MinJusticia/ANLA).
        - Revisa contradicciones entre documentos (placas vs fichas técnicas vs certificados).

        Devuelve EXCLUSIVAMENTE un JSON válido:
        {{
          "nombre_tecnico": "...",
          "que_es": "...",
          "como_esta_hecho": "...",
          "para_que_sirve": "...",
          "atributos_regulatorios_detectados": "Resumen exacto de motorización, kW, refrigerantes, voltaje, condición nueva/usada, uso, etc.",
          "inconsistencias_entre_documentos": [],
          "informacion_faltante_critica": [],
          "capitulos_candidatos": ["84"],
          "partidas_4_digitos_candidatas": ["8430"]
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

        # FASE 2: Consulta Determinista en Supabase (Arancel, Notas, Requisitos VUCE, Resoluciones)
        subpartidas_db, notas_db, requisitos_db, resoluciones_db, historial_db = [], [], [], [], []
        async with httpx.AsyncClient(timeout=20.0) as http:
            if capitulos:
                caps_str = ",".join([f'"{str(c).zfill(2)}"' for c in capitulos])
                r_aran = await http.get(f"{SUPABASE_URL}/rest/v1/arancel_dian?capitulo=in.({caps_str})&select=*&limit=400", headers=sb_headers())
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

                r_notas = await http.get(f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_str})&select=*", headers=sb_headers())
                if r_notas.status_code == 200:
                    notas_db = r_notas.json()

            r_req = await http.get(f"{SUPABASE_URL}/rest/v1/requisitos_importacion_dian?select=*&limit=200", headers=sb_headers())
            if r_req.status_code == 200:
                requisitos_db = r_req.json()

            r_res = await http.get(f"{SUPABASE_URL}/rest/v1/resoluciones_dian?select=*&limit=25", headers=sb_headers())
            if r_res.status_code == 200:
                resoluciones_db = r_res.json()

            r_hist = await http.get(f"{SUPABASE_URL}/rest/v1/historial_agencia?select=cliente_nit,nombre_mercancia,subpartida_10_digitos&order=fecha_registro.desc&limit=30", headers=sb_headers())
            if r_hist.status_code == 200:
                historial_db = r_hist.json()

        # FASE 3: Dictamen Arancelario + Matriz Exhaustiva de Requisitos de Importación en Puerto
        prompt_fase_2 = f"""
        Actúa como Director Técnico de Clasificación y Cumplimiento Aduanero de una Agencia de Aduanas Nivel 1 en Colombia.
        Tu dictamen será usado para nacionalizar carga en puerto colombiano sin margen de error, aprehensión ni rechazo de levante ante la DIAN.

        PERFIL TÉCNICO Y REGULATORIO EXTRAÍDO: {json.dumps(perfil, ensure_ascii=False)}
        ESTADO DE LA MERCANCÍA: {estado_mercancia} | PAÍS DE ORIGEN: {pais_origen} | CLIENTE: {cliente_nit}
        SUBPARTIDA SUGERIDA POR EL CLIENTE: "{subpartida_cliente or 'No indicada'}"
        OBSERVACIONES DEL CLASIFICADOR: "{contexto_clasificador or 'Ninguna'}"

        DATOS OFICIALES EN BASE LOCAL SUPABASE:
        - Subpartidas locales: {json.dumps(subpartidas_db, ensure_ascii=False)}
        - Requisitos de importación locales: {json.dumps(requisitos_db, ensure_ascii=False)}
        - Notas legales locales: {json.dumps(notas_db, ensure_ascii=False)}
        - Resoluciones DIAN: {json.dumps(resoluciones_db, ensure_ascii=False)}
        - Historial Agencia: {json.dumps(historial_db, ensure_ascii=False)}

        INSTRUCCIONES OBLIGATORIAS SOBRE REQUISITOS DE IMPORTACIÓN EN COLOMBIA (NORMATIVA VIGENTE 2026):
        Debes construir la lista 'matriz_requisitos_importacion' detallando CADA certificado, registro, visto bueno, etiquetado o permiso obligatorio (e indicando expresamente cuáles controles parecidos NO aplican para dar tranquilidad jurídica en puerto), verificando siempre:
        1. Régimen de Importación (Decreto 0925 de 2013 y Circular 018 de 2020 MinCIT y mod.):
           - Si requiere algún visto bueno previo (ANLA, INVIMA, ICA, SIC, MinMinas, etc.), el régimen operativo exige **Registro de Importación electrónico vía VUCE** antes de presentar la Declaración de Importación.
           - Si el estado de la mercancía es Usada, Remanufacturada o Saldo, alerta obligatoriedad de **Licencia Previa ante MinCIT (Comité de Importaciones)**.
        2. ANLA (Ventanilla VITAL -> VUCE):
           - **Certificado de Emisiones por Prueba Dinámica (CEPD)**: bajo Resolución 762 de 2022 MinAmbiente modificada por Resolución 683 de 2026, es OBLIGATORIO para fuentes móviles terrestres de carretera y de uso fuera de carretera (maquinaria amarilla/construcción/hincadoras/perforadoras con motor diésel de potencia nominal entre 19 kW y 560 kW, salvo uso exclusivo agrícola). Verifica si los documentos cargados ya incluyen homologación UE Stage V o EPA Tier 4 (ciclos NRSC y NRTC).
           - **Visto Bueno por Protocolo de Montreal (Sustancias Agotadoras de la Capa de Ozono / HFC)**: obligatorio en vehículos, maquinaria móvil con cabina/motor y equipos de climatización/refrigeración (incluso si NO tiene aire acondicionado en subpartidas controladas como 8430.10.00.00, debe tramitarse/acreditarse con carta del fabricante).
           - **Etiquetado Ambiental del Motor (Art. 28 Res. 762 de 2022)**: si la etiqueta original del motor está en inglés, en puerto es OBLIGATORIO tener adherida una etiqueta suplementaria en español fuera del motor titulada exactamente "Información importante del Motor".
        3. Maquinaria Amarilla (Decreto 2261 de 2012): distingue con exactitud quirúrgica si la subpartida elegida está en la lista cerrada (8429.11, 8429.19, 8429.51, 8429.52, 8429.59, 8431.41, 8431.49, 8905.10 -> exige Licencia Previa, GPS homologado Policía Nacional y RUNT) o si NO está listada (ej. 8430.10.00.00 -> NO aplica Decreto 2261/2012).
        4. Otros entes según naturaleza del producto: INVIMA (Registro Sanitario / Visto Bueno VUCE), ICA (Documento Zoosanitario/Fitosanitario / Inspección limpieza de tierra en maquinaria sobre orugas y sello NIMF-15 en madera), SIC / MinMinas (Reglamentos Técnicos RETIE, RETIQ, RETILAP vía VUCE), CRC (Homologación equipos con módulo celular SIM/IMEI), INDUMIL / MinDefensa, MinJusticia (Certificado Carencia Tráfico Estupefacientes).
        5. Si la subpartida exacta elegida aparece dentro de 'Subpartidas locales', marca `"verificado_en_bd_local": true` y usa sus tarifas exactas. Si no aparece esa subpartida exacta de 10 dígitos en 'Subpartidas locales', marca `"verificado_en_bd_local": false`.

        Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
        {{
          "subpartida_10_digitos": "XXXX.XX.XX.XX",
          "descripcion_arancelaria": "Texto oficial",
          "verificado_en_bd_local": true,
          "semaforo_certeza": "VERDE",
          "porcentaje_confianza": 92,
          "evaluacion_hipotesis_cliente": "...",
          "inconsistencias_documentales": [],
          "perfil_merceologico": {{
            "nombre_tecnico": "...",
            "que_es": "...",
            "como_esta_hecho": "...",
            "para_que_sirve": "..."
          }},
          "paso_a_paso_rgi": [
            "1. Sección y Capítulo (Notas Legales): ...",
            "2. Partida a 4 dígitos (RGI 1 / 2 / 3): ...",
            "3. Subpartida SA (6) y NANDINA (8) por RGI 6: ...",
            "4. Subpartida Nacional DIAN (10 dígitos - Decreto 1881/2021): ..."
          ],
          "codigos_descartados": ["..."],
          "precedentes_aplicados": "...",
          "liquidacion_tributaria": {{
            "gravamen_arancelario": "...",
            "iva": "...",
            "preferencia_tlc": "..."
          }},
          "regimen_importacion_resumen": "Ej: Libre Importación SUJETA A REGISTRO DE IMPORTACIÓN VUCE (por vistos buenos previos obligatorios ANLA)",
          "matriz_requisitos_importacion": [
            {{
              "estado": "OBLIGATORIO | CONDICIONAL | NO APLICA (ACLARACIÓN)",
              "nombre_exacto_requisito": "Nombre oficial exacto del certificado, registro o requisito",
              "entidad_ante_la_cual_se_tramita": "Nombre exacto de la entidad y plataforma (ej. ANLA vía VITAL y VUCE)",
              "norma_legal": "Decreto o Resolución colombiana vigente",
              "momento_exigibilidad": "Previo al embarque | Previo a Declaración (VUCE) | En inspección física en Puerto",
              "instruccion_operativa_agencia": "Qué debe verificar o radicar exactamente el analista de aduanas con los documentos del cliente"
            }}
          ],
          "plantilla_descripcion_minima": "Borrador completo conforme a Resolución 057 de 2015",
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
