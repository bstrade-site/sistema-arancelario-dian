import os
import re
import json
import asyncio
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

app = FastAPI(title="Motor Neuro-Simbólico de Clasificación y Cumplimiento DIAN v3.1")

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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# Lista de modelos de respaldo automático si el principal tiene alta demanda (Error 503 / 429)
MODELOS_RESPALDO = [
    GEMINI_MODEL,
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
]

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
        if limpio.rsplit("```", 1)[0]:
            limpio = limpio.rsplit("```", 1)[0]
    datos = json.loads(limpio.strip())
    if isinstance(datos, list):
        if len(datos) == 1 and isinstance(datos[0], dict):
            return datos[0]
        if len(datos) > 0 and isinstance(datos[0], dict):
            # Si devolvió directamente la lista de ítems clasificados, envolverla en la estructura esperada
            if "subpartida_10_digitos" in datos[0] or "item_nro" in datos[0]:
                return {"resumen_operacion": {}, "items_clasificados": datos}
            return datos[0]
        return {}
    return datos if isinstance(datos, dict) else {}
async def generar_con_respaldo(client, contents, temperature=0.0):
    """
    Reintenta automáticamente ante picos de demanda (503 / 429) y rota entre modelos
    disponibles para que la agencia nunca quede bloqueada por tráfico de Google.
    """
    ultimo_error = None
    # Probar primero 2 intentos en el modelo principal con pausa breve, luego rotar respaldos
    secuencia_intentos = [
        (GEMINI_MODEL, 2),
        (GEMINI_MODEL, 4),
        ("gemini-3.5-flash", 3),
        ("gemini-3-flash-preview", 3),
        ("gemini-3.1-flash-lite-preview", 3),
        (GEMINI_MODEL, 6),
    ]

    for modelo, espera in secuencia_intentos:
        try:
            resp = client.models.generate_content(
                model=modelo,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json"
                )
            )
            if resp and resp.text:
                return resp
        except Exception as e:
            ultimo_error = e
            msg = str(e).upper()
            # Si el modelo de respaldo no existe en esta cuenta (404), saltar de inmediato al siguiente sin esperar
            if "404" in msg or "NOT_FOUND" in msg or "NO LONGER AVAILABLE" in msg:
                continue
            # Si es alta demanda (503), cuota temporal (429) o timeout, esperar y reintentar
            if "503" in msg or "UNAVAILABLE" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg or "DEADLINE" in msg:
                await asyncio.sleep(espera)
                continue
            raise e

    raise ultimo_error

async def cargar_archivos_en_partes(client, archivos: List[UploadFile]):
    partes_entrada = []
    nombres_archivos = []
    archivos_remotos = []
    rutas_temp = []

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
            rutas_temp.append(tmp.name)

            subido = client.files.upload(
                file=tmp.name,
                config=types.UploadFileConfig(mime_type=mime, display_name=arc.filename)
            )
            archivos_remotos.append(subido)
            partes_entrada.append(subido)
        else:
            partes_entrada.append(types.Part.from_bytes(data=contenido, mime_type=mime))

    return partes_entrada, nombres_archivos, archivos_remotos, rutas_temp

def limpiar_temporales(rutas_temp, archivos_remotos):
    for ruta in rutas_temp:
        try:
            os.remove(ruta)
        except Exception:
            pass
    if GEMINI_API_KEY and archivos_remotos:
        try:
            c_clean = genai.Client(api_key=GEMINI_API_KEY)
            for f_rem in archivos_remotos:
                c_clean.files.delete(name=f_rem.name)
        except Exception:
            pass

@app.get("/")
def estado_servidor():
    return {
        "estado": "activo",
        "version": "3.1-anti-503",
        "modelo": GEMINI_MODEL,
        "variables_ok": bool(SUPABASE_URL and SUPABASE_KEY and GEMINI_API_KEY)
    }

@app.get("/cobertura")
async def auditar_cobertura_supabase():
    todos_los_capitulos = [str(i).zfill(2) for i in range(1, 99) if i != 77]
    conteo_por_capitulo = {c: 0 for c in todos_los_capitulos}

    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.post(
            f"{SUPABASE_URL}/rest/v1/rpc/resumen_capitulos_arancel",
            headers=sb_headers(),
            json={}
        )
        if r.status_code == 200:
            for fila in r.json():
                cap = str(fila.get("capitulo", "")).strip().zfill(2)
                if cap in conteo_por_capitulo:
                    conteo_por_capitulo[cap] = int(fila.get("total", 0))

    completos = [c for c, n in conteo_por_capitulo.items() if n >= 6]
    parciales = [{"capitulo": c, "subpartidas": n} for c, n in conteo_por_capitulo.items() if 0 < n < 6]
    faltantes = [c for c, n in conteo_por_capitulo.items() if n == 0]

    return {
        "total_subpartidas_cargadas": sum(conteo_por_capitulo.values()),
        "capitulos_completos": completos,
        "capitulos_parciales": parciales,
        "capitulos_faltantes": faltantes,
        "detalle_completo": conteo_por_capitulo
    }

# =====================================================================
# MODO 1: CLASIFICACIÓN PROFUNDA DE UN PRODUCTO / EXPEDIENTE TÉCNICO
# =====================================================================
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
    archivos_remotos, rutas_temp = [], []
    try:
        if not GEMINI_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
            return JSONResponse(status_code=400, content={"detail": "Faltan llaves en Render."})

        client = genai.Client(api_key=GEMINI_API_KEY)
        partes_entrada, nombres_archivos, archivos_remotos, rutas_temp = await cargar_archivos_en_partes(client, archivos)

        prompt_fase_1 = f"""
        Eres un Ingeniero Merceólogo y Auditor de Cumplimiento Aduanero Senior en Colombia (DIAN / VUCE).
        Documentos recibidos ({len(nombres_archivos)}): {", ".join(nombres_archivos) if nombres_archivos else "Solo texto"}.
        - Descripción: {descripcion}
        - Estado: {estado_mercancia} | Origen: {pais_origen}
        - Subpartida sugerida por cliente: {subpartida_cliente or "Ninguna"}
        - Indicaciones del clasificador: {contexto_clasificador or "Ninguna"}

        Devuelve EXCLUSIVAMENTE un JSON válido:
        {{
          "nombre_tecnico": "...",
          "que_es": "...",
          "como_esta_hecho": "...",
          "para_que_sirve": "...",
          "atributos_regulatorios_detectados": "...",
          "inconsistencias_entre_documentos": [],
          "informacion_faltante_critica": [],
          "capitulos_candidatos": ["84"],
          "partidas_4_digitos_candidatas": ["8430"]
        }}
        """

        resp_1 = await generar_con_respaldo(client, partes_entrada + [prompt_fase_1], temperature=0.0)
        perfil = limpiar_json(resp_1.text)
        capitulos = list(set(perfil.get("capitulos_candidatos", [])))
        if subpartida_cliente and len(subpartida_cliente.strip()) >= 2 and subpartida_cliente.strip()[:2].isdigit():
            cap_cli = subpartida_cliente.strip()[:2]
            if cap_cli not in capitulos:
                capitulos.append(cap_cli)

        subpartidas_db, notas_db, requisitos_db, resoluciones_db, historial_db = [], [], [], [], []
        async with httpx.AsyncClient(timeout=20.0) as http:
            if capitulos:
                caps_str = ",".join([f'"{str(c).zfill(2)}"' for c in capitulos])
                partidas_raw = perfil.get("partidas_4_digitos_candidatas", [])
                if subpartida_cliente and len(re.sub(r"\D", "", subpartida_cliente)) >= 4:
                    partidas_raw.append(re.sub(r"\D", "", subpartida_cliente)[:4])
                partidas_fmt = list(set([f'"{re.sub(r"[^0-9]", "", str(p))[:2]}.{re.sub(r"[^0-9]", "", str(p))[2:4]}"' for p in partidas_raw if len(re.sub(r"[^0-9]", "", str(p))) >= 4]))

                if partidas_fmt:
                    parts_str = ",".join(partidas_fmt)
                    r_aran = await http.get(f"{SUPABASE_URL}/rest/v1/arancel_dian?partida=in.({parts_str})&select=*&limit=500", headers=sb_headers())
                else:
                    r_aran = await http.get(f"{SUPABASE_URL}/rest/v1/arancel_dian?capitulo=in.({caps_str})&select=*&limit=1000", headers=sb_headers())
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

                r_notas = await http.get(f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_str})&select=*", headers=sb_headers())
                if r_notas.status_code == 200:
                    notas_db = r_notas.json()

            r_req = await http.get(f"{SUPABASE_URL}/rest/v1/requisitos_importacion_dian?select=*&limit=250", headers=sb_headers())
            if r_req.status_code == 200:
                requisitos_db = r_req.json()

            r_res = await http.get(f"{SUPABASE_URL}/rest/v1/resoluciones_dian?select=*&limit=25", headers=sb_headers())
            if r_res.status_code == 200:
                resoluciones_db = r_res.json()

            r_hist = await http.get(f"{SUPABASE_URL}/rest/v1/historial_agencia?select=cliente_nit,nombre_mercancia,subpartida_10_digitos&order=fecha_registro.desc&limit=30", headers=sb_headers())
            if r_hist.status_code == 200:
                historial_db = r_hist.json()

        prompt_fase_2 = f"""
        Actúa como Director Técnico de Clasificación y Cumplimiento Aduanero de una Agencia de Aduanas Nivel 1 en Colombia (DIAN).
        PERFIL TÉCNICO: {json.dumps(perfil, ensure_ascii=False)}
        ESTADO: {estado_mercancia} | ORIGEN: {pais_origen} | CLIENTE: {cliente_nit}
        SUBPARTIDA CLIENTE: "{subpartida_cliente or 'No indicada'}" | OBSERVACIONES: "{contexto_clasificador or 'Ninguna'}"
        SUBPARTIDAS LOCALES SUPABASE: {json.dumps(subpartidas_db, ensure_ascii=False)}
        REQUISITOS VUCE SUPABASE: {json.dumps(requisitos_db, ensure_ascii=False)}
        NOTAS LEGALES: {json.dumps(notas_db, ensure_ascii=False)}
        RESOLUCIONES/HISTORIAL: {json.dumps(resoluciones_db, ensure_ascii=False)} / {json.dumps(historial_db, ensure_ascii=False)}

        Devuelve EXCLUSIVAMENTE un JSON válido:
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
          "paso_a_paso_rgi": ["1. ...", "2. ...", "3. ...", "4. ..."],
          "codigos_descartados": ["..."],
          "precedentes_aplicados": "...",
          "liquidacion_tributaria": {{
            "gravamen_arancelario": "...",
            "iva": "...",
            "preferencia_tlc": "..."
          }},
          "regimen_importacion_resumen": "...",
          "matriz_requisitos_importacion": [
            {{
              "estado": "OBLIGATORIO | CONDICIONAL | NO APLICA (ACLARACIÓN)",
              "nombre_exacto_requisito": "...",
              "entidad_ante_la_cual_se_tramita": "...",
              "norma_legal": "...",
              "momento_exigibilidad": "...",
              "instruccion_operativa_agencia": "..."
            }}
          ],
          "plantilla_descripcion_minima": "...",
          "alertas_y_preguntas_importador": ["..."]
        }}
        """

        resp_2 = await generar_con_respaldo(client, partes_entrada + [prompt_fase_2], temperature=0.0)
        resultado = limpiar_json(resp_2.text)
        resultado["documentos_analizados"] = nombres_archivos
        return resultado

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Detalle técnico del servidor: {str(e)}"})
    finally:
        limpiar_temporales(rutas_temp, archivos_remotos)


# =====================================================================
# MODO 2: CLASIFICACIÓN MASIVA DE FACTURA Y PACKING LIST MULTI-ÍTEM
# =====================================================================
@app.post("/clasificar-factura")
async def clasificar_factura_multi_item(
    descripcion: str = Form(""),
    cliente_nit: str = Form(""),
    pais_origen: str = Form("No especificado"),
    estado_mercancia: str = Form("Nueva"),
    contexto_clasificador: str = Form(""),
    archivos: List[UploadFile] = File(default=[])
):
    archivos_remotos, rutas_temp = [], []
    try:
        if not GEMINI_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
            return JSONResponse(status_code=400, content={"detail": "Faltan llaves en Render."})

        client = genai.Client(api_key=GEMINI_API_KEY)
        partes_entrada, nombres_archivos, archivos_remotos, rutas_temp = await cargar_archivos_en_partes(client, archivos)

        prompt_extraccion = f"""
        Eres un Auditor Jefe de Arancel y Valoración de una Agencia de Aduanas Nivel 1 en Colombia (DIAN).
        Analiza íntegramente las Facturas Comerciales, Packing Lists y documentos adjuntos ({", ".join(nombres_archivos) if nombres_archivos else "texto suministrado"}).

        CONTEXTO SUMINISTRADO POR EL CLASIFICADOR DE LA AGENCIA:
        - Destino / Uso o notas de la operación: {descripcion} | {contexto_clasificador}
        - Importador / NIT: {cliente_nit}
        - País de origen: {pais_origen} | Condición: {estado_mercancia}

        TAREAS OBLIGATORIAS EN FASE 1:
        1. Extrae ABSOLUTAMENTE TODAS LAS LÍNEAS / ÍTEMS de la Factura Comercial (sin omitir ni fusionar ninguna, incluyendo líneas de cajas/embalajes si aparecen facturadas).
        2. Cruza Factura vs. Packing List: detecta discrepancias en cantidades de bultos, falta de pesos netos/brutos por ítem, valores o unidades.
        3. Evalúa RGI 2a (artículo completo o incompleto desmontado) y Capítulo 98 (CKD ensambladoras autorizadas): determina si el conjunto de ítems constituye la máquina/vehículo completo con carácter esencial o si, por faltar componentes esenciales (ej. chasis, motor, batería), DEBE clasificarse ítem por ítem en su régimen propio.
        4. Aplica estrictamente las Notas de Exclusión de Partes (Nota 2 Sección XV, Nota 2 Sección XVI y Nota 2 Sección XVII):
           - Ballestas/muelles de acero -> partida 73.20 (JAMÁS en 87.08 ni 87.14).
           - Espejos retrovisores de vidrio -> partida 70.09 (JAMÁS en 87.08 ni 87.14).
           - Controladores, interruptores, faros, convertidores, cables -> Capítulo 85 (85.37, 85.36, 85.12, 85.04, 85.44).
           - Cajas/huacales de madera que contienen la carga -> evaluar RGI 5b (embalaje que se clasifica con la mercancía y se prorratea en valor en aduana, exigiendo sello NIMF-15 ICA).
           - Agrupaciones genéricas (ej. "Electrical components: switch, lamp, converter, cable, instrument..."): alerta obligación de DESGLOSAR individualmente porque NO califican como surtido RGI 3b para venta al por menor.
        5. Para cada ítem indica hasta 3 partidas de 4 dígitos candidatas (formato '87.14', '73.20', '85.37', etc.) para consultar el Arancel DIAN real en Supabase.

        Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura:
        {{
          "numero_factura": "...",
          "proveedor": "...",
          "moneda_y_total": "...",
          "incoterm": "...",
          "analisis_conjunto_rgi2a_ckd": "...",
          "inconsistencias_factura_vs_packing": ["..."],
          "partidas_4_digitos_a_consultar": ["87.14", "87.08", "85.37", "73.20", "70.09", "40.11", "85.12", "85.36", "85.04", "85.44", "90.29", "44.15"],
          "items_detectados": [
            {{
              "item_nro": 1,
              "producto_factura": "...",
              "descripcion_factura": "...",
              "cantidad": "...",
              "valor_unitario": "...",
              "valor_total": "...",
              "partidas_candidatas": ["87.14", "87.08"]
            }}
          ]
        }}
        """

        resp_1 = await generar_con_respaldo(client, partes_entrada + [prompt_extraccion], temperature=0.0)
        fase1 = limpiar_json(resp_1.text)
        partidas_raw = fase1.get("partidas_4_digitos_a_consultar", [])

        partidas_fmt = []
        capitulos_set = set()
        for p in partidas_raw:
            digs = re.sub(r"\D", "", str(p))
            if len(digs) >= 4:
                partidas_fmt.append(f'"{digs[:2]}.{digs[2:4]}"')
                capitulos_set.add(f'"{digs[:2]}"')

        subpartidas_db, notas_db, requisitos_db = [], [], []
        async with httpx.AsyncClient(timeout=25.0) as http:
            if partidas_fmt:
                parts_str = ",".join(list(set(partidas_fmt)))
                r_aran = await http.get(
                    f"{SUPABASE_URL}/rest/v1/arancel_dian?partida=in.({parts_str})&select=subpartida,partida,descripcion,gravamen,iva,vistos_buenos_vuce&limit=1000",
                    headers=sb_headers()
                )
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

            if capitulos_set:
                caps_str = ",".join(list(capitulos_set))
                r_not = await http.get(
                    f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_str})&select=*",
                    headers=sb_headers()
                )
                if r_not.status_code == 200:
                    notas_db = r_not.json()

            r_req = await http.get(
                f"{SUPABASE_URL}/rest/v1/requisitos_importacion_dian?select=*&limit=350",
                headers=sb_headers()
            )
            if r_req.status_code == 200:
                requisitos_db = r_req.json()

        prompt_clasificacion_items = f"""
        Actúa como Comité Técnico de Clasificación y Cumplimiento Aduanero DIAN (Colombia - Decreto 1881 de 2021, Circular 004 de 2024 MinCIT/VUCE y Ley 2586 de 2026).

        AUDITORÍA FASE 1 DE LA FACTURA:
        {json.dumps(fase1, ensure_ascii=False)}

        CONTEXTO DEL USUARIO:
        - Destino/ensamble indicado: {descripcion} | {contexto_clasificador}
        - País de origen: {pais_origen} | Estado: {estado_mercancia}

        NOTAS LEGALES DE SECCIÓN Y CAPÍTULO EN SUPABASE:
        {json.dumps(notas_db, ensure_ascii=False)}

        CATÁLOGO OFICIAL DE SUBPARTIDAS VIGENTES EN SUPABASE (ELIGE ÚNICAMENTE CÓDIGOS REALES DE ESTA LISTA SIEMPRE QUE ESTÉN PRESENTES):
        {json.dumps(subpartidas_db, ensure_ascii=False)}

        REQUISITOS DE IMPORTACIÓN / VUCE EN SUPABASE:
        {json.dumps(requisitos_db, ensure_ascii=False)}

        INSTRUCCIONES OBLIGATORIAS PARA CLASIFICAR CADA ÍTEM DE LA FACTURA:
        1. Devuelve el 100% de los ítems de la factura en 'items_clasificados', uno por uno, en el mismo orden.
        2. Si un ítem es una agrupación heterogénea (ej. "Electrical components" con faro, switch, convertidor, cable, instrumento, manigueta), pon 'requiere_desglose_factura': true, 'semaforo_certeza': 'ROJO', indica la subpartida principal referencial y lista en 'subpartidas_desglose_obligatorio' el código exacto de 10 dígitos de cada subcomponente que debe separarse en factura o en reconocimiento previo.
        3. Si un ítem es el envase/embalaje normal de transporte facturado por separado (ej. "wooden box"), marca 'tratamiento_rgi5b_embalaje': true, explica que por **RGI 5b y Valoración OMC** NO se declara aparte sino que se clasifica con las mercancías contenidas prorrateando su valor en aduana, y exige sello fitosanitario **NIMF-15 (ICA)**.
        4. Si hay dualidad técnica (ej. partes de triciclo/motocarro entre `87.14` tipo motocicleta con manubrio/horquilla `87.11` vs `87.08` tipo vehículo automóvil `87.04`, o ruedas con llanta ya montada en rin vs neumáticos sueltos `40.11` sujetos a **ANLA SRS Anexo 23** y Reglamento Técnico SIC), pon certeza **AMARILLO** y explica exactamente qué verificar físicamente.

        Devuelve EXCLUSIVAMENTE un JSON válido con esta estructura exacta:
        {{
          "resumen_operacion": {{
            "numero_factura": "...",
            "proveedor": "...",
            "importador": "{cliente_nit}",
            "pais_origen": "{pais_origen}",
            "moneda_y_total": "...",
            "total_items_factura": 11,
            "dictamen_rgi2a_y_cap98_ckd": "...",
            "inconsistencias_factura_vs_packing": ["..."],
            "recomendaciones_operativas_puerto": ["..."]
          }},
          "items_clasificados": [
            {{
              "item_nro": 1,
              "producto_factura": "...",
              "cantidad_y_valor": "...",
              "subpartida_10_digitos": "XXXX.XX.XX.XX",
              "descripcion_arancelaria": "...",
              "verificado_en_bd_local": true,
              "requiere_desglose_factura": false,
              "tratamiento_rgi5b_embalaje": false,
              "semaforo_certeza": "VERDE | AMARILLO | ROJO",
              "porcentaje_confianza": 90,
              "sustento_tecnico_rgi": "...",
              "subpartidas_desglose_obligatorio": [],
              "gravamen": "...",
              "iva": "19%",
              "requisitos_vuce_y_puerto": "...",
              "descripcion_minima_res057": "..."
            }}
          ]
        }}
        """

        resp_2 = await generar_con_respaldo(client, partes_entrada + [prompt_clasificacion_items], temperature=0.0)
        resultado = limpiar_json(resp_2.text)

        codigos_locales = {fila.get("subpartida") for fila in subpartidas_db}
       for it in resultado.get("items_clasificados", []):
    if isinstance(it, dict):
        it["verificado_en_bd_local"] = it.get("subpartida_10_digitos") in codigos_locales

        resultado["documentos_analizados"] = nombres_archivos
        return resultado

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Detalle técnico del servidor: {str(e)}"})
    finally:
        limpiar_temporales(rutas_temp, archivos_remotos)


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

@app.post("/historial-lote")
async def guardar_historial_lote(registros: List[RegistroHistorial]):
    payload = [reg.model_dump() for reg in registros]
    async with httpx.AsyncClient(timeout=25.0) as http:
        r = await http.post(
            f"{SUPABASE_URL}/rest/v1/historial_agencia",
            headers=sb_headers(),
            json=payload
        )
        if r.status_code not in (200, 201):
            return JSONResponse(status_code=400, content={"detail": f"Error Supabase Lote: {r.text}"})
        return {"mensaje": f"Se guardaron {len(payload)} ítems en el historial", "cantidad": len(payload)}

@app.get("/historial")
async def listar_historial():
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.get(
            f"{SUPABASE_URL}/rest/v1/historial_agencia?select=*&order=fecha_registro.desc&limit=60",
            headers=sb_headers()
        )
        return r.json() if r.status_code == 200 else []
