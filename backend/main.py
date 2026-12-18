import io
import os
import re
import json
import time
import base64
import asyncio
import tempfile
import traceback
import httpx
import pypdf
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
from google import genai
from google.genai import types

app = FastAPI(title="Motor Neuro-Simbólico Multi-IA de Clasificación DIAN v3.8")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def limpiar_url_entorno(valor: str) -> str:
    limpio = (valor or "").strip()
    m = re.search(r"\((https?://[^)\s]+)\)", limpio)
    if m:
        limpio = m.group(1)
    limpio = limpio.strip("[]() \"'").rstrip("/")
    esquema_http = "http" + "://"
    esquema_https = "https" + "://"
    if limpio and not limpio.startswith((esquema_http, esquema_https)):
        limpio = esquema_https + limpio
    return limpio


SUPABASE_URL = limpiar_url_entorno(os.getenv("SUPABASE_URL", ""))
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_ENV = os.getenv("GEMINI_MODEL", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

DOMINIO_GROQ = ".".join(["api", "groq", "com"])
GROQ_CHAT_URL = "/".join(["https:", "", DOMINIO_GROQ, "openai", "v1", "chat", "completions"])
GROQ_MODELS_URL = "/".join(["https:", "", DOMINIO_GROQ, "openai", "v1", "models"])

# Caché en memoria de modelos realmente activos en las cuentas del usuario (se refresca cada hora)
CACHE_MODELOS = {
    "gemini_ts": 0.0,
    "gemini_lista": [],
    "groq_ts": 0.0,
    "groq_texto": [],
    "groq_vision": []
}


def sb_headers():
    headers = {
        "apikey": SUPABASE_KEY,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }
    if SUPABASE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_KEY}"
    return headers


def normalizar_subpartida_10(codigo: str) -> str:
    digs = re.sub(r"\D", "", str(codigo or ""))
    if len(digs) == 10:
        return f"{digs[:4]}.{digs[4:6]}.{digs[6:8]}.{digs[8:10]}"
    return str(codigo or "").strip()


def extraer_bloque_json(texto: str) -> str:
    limpio = (texto or "").strip()
    if limpio.startswith("```"):
        limpio = limpio.split("\n", 1)[-1]
        if "```" in limpio:
            limpio = limpio.rsplit("```", 1)[0]
    limpio = limpio.strip()
    if not (limpio.startswith("{") or limpio.startswith("[")):
        inicio_obj = limpio.find("{")
        fin_obj = limpio.rfind("}")
        if inicio_obj != -1 and fin_obj != -1 and fin_obj > inicio_obj:
            limpio = limpio[inicio_obj:fin_obj + 1]
    return limpio


def limpiar_json(texto: str) -> dict:
    limpio = extraer_bloque_json(texto)
    datos = json.loads(limpio)
    if isinstance(datos, list):
        if len(datos) == 1 and isinstance(datos[0], dict):
            return datos[0]
        if len(datos) > 0 and isinstance(datos[0], dict):
            if "subpartida_10_digitos" in datos[0] or "item_nro" in datos[0]:
                return {"resumen_operacion": {}, "items_clasificados": datos}
            return datos[0]
        return {}
    return datos if isinstance(datos, dict) else {}


def descubrir_modelos_gemini(client, forzar=False) -> List[str]:
    """Consulta directamente a Google qué modelos existen y soportan generateContent en esta llave."""
    ahora = time.time()
    if not forzar and CACHE_MODELOS["gemini_lista"] and (ahora - CACHE_MODELOS["gemini_ts"] < 3600):
        return CACHE_MODELOS["gemini_lista"]

    encontrados = []
    if client and GEMINI_API_KEY:
        try:
            for m in client.models.list():
                nombre = getattr(m, "name", "") or ""
                if nombre.startswith("models/"):
                    nombre = nombre.replace("models/", "", 1)
                low = nombre.lower()
                acciones = [str(a).lower() for a in (getattr(m, "supported_actions", None) or [])]
                if acciones and not any("generatecontent" in a for a in acciones):
                    continue
                # Excluir modelos que no son de texto/multimodal JSON estándar
                if any(excl in low for excl in ("embedding", "imagen", "veo", "aqa", "tts", "audio", "live", "robotics", "learnlm", "gemma")):
                    continue
                if "gemini" in low:
                    encontrados.append(nombre)
        except Exception:
            pass

    def puntaje_gemini(n: str) -> int:
        low = n.lower()
        p = 50
        if "2.5-flash" in low and "lite" not in low and "preview" not in low:
            p = 1
        elif "2.5-flash-lite" in low and "preview" not in low:
            p = 2
        elif "2.0-flash" in low and "lite" not in low and "exp" not in low:
            p = 3
        elif "flash" in low and "preview" not in low and "exp" not in low:
            p = 4
        elif "pro" in low and "preview" not in low and "exp" not in low:
            p = 5
        elif "flash" in low:
            p = 6
        elif "pro" in low:
            p = 7
        return p

    ordenados = sorted(list(set(encontrados)), key=puntaje_gemini)

    # Si el usuario definió en Render un modelo que SÍ existe en su cuenta, ponerlo primero
    if GEMINI_MODEL_ENV and GEMINI_MODEL_ENV in ordenados:
        ordenados.remove(GEMINI_MODEL_ENV)
        ordenados.insert(0, GEMINI_MODEL_ENV)

    if not ordenados:
        ordenados = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]

    CACHE_MODELOS["gemini_lista"] = ordenados
    CACHE_MODELOS["gemini_ts"] = ahora
    return ordenados


async def descubrir_modelos_groq(forzar=False):
    """Consulta directamente a Groq (/openai/v1/models) qué modelos están activos en la cuenta."""
    ahora = time.time()
    if not forzar and CACHE_MODELOS["groq_texto"] and (ahora - CACHE_MODELOS["groq_ts"] < 3600):
        return CACHE_MODELOS["groq_texto"], CACHE_MODELOS["groq_vision"]

    modelos_texto = []
    modelos_vision = []

    if GROQ_API_KEY:
        try:
            async with httpx.AsyncClient(timeout=12.0) as http:
                r = await http.get(
                    GROQ_MODELS_URL,
                    headers={"Authorization": f"Bearer {GROQ_API_KEY}"}
                )
                if r.status_code == 200:
                    data = r.json().get("data", [])
                    for item in data:
                        if not isinstance(item, dict):
                            continue
                        if item.get("active") is False:
                            continue
                        mid = str(item.get("id", "")).strip()
                        low = mid.lower()
                        if not mid or any(x in low for x in ("whisper", "tts", "guard", "safeguard", "embed", "playai", "orpheus", "allam")):
                            continue
                        if any(v in low for v in ("vision", "scout", "maverick", "pixtral")):
                            modelos_vision.append(mid)
                        modelos_texto.append(mid)
        except Exception:
            pass

    def puntaje_groq(n: str) -> int:
        low = n.lower()
        if "llama-3.3-70b-versatile" in low:
            return 1
        if "70b" in low and "specdec" not in low:
            return 2
        if "qwen" in low or "deepseek" in low:
            return 3
        if "maverick" in low or "scout" in low:
            return 4
        if "llama-3.1-8b-instant" in low or "8b" in low:
            return 5
        if "mixtral" in low or "gemma" in low:
            return 6
        return 10

    modelos_texto = sorted(list(set(modelos_texto)), key=puntaje_groq)
    if not modelos_texto:
        modelos_texto = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]

    CACHE_MODELOS["groq_texto"] = modelos_texto
    CACHE_MODELOS["groq_vision"] = modelos_vision
    CACHE_MODELOS["groq_ts"] = ahora
    return modelos_texto, modelos_vision


async def cargar_archivos_multimotor(client, archivos: List[UploadFile]):
    partes_gemini = []
    nombres_archivos = []
    archivos_remotos = []
    rutas_temp = []
    textos_respaldo = []
    imagenes_b64_respaldo = []

    for arc in archivos:
        if not arc or not arc.filename:
            continue
        contenido = await arc.read()
        if not contenido:
            continue

        mime = (arc.content_type or "application/pdf").lower()
        nombres_archivos.append(f"{arc.filename} ({round(len(contenido)/1024, 1)} KB)")
        partes_gemini.append(f"[Documento adjunto: {arc.filename}]")

        if "pdf" in mime or arc.filename.lower().endswith(".pdf"):
            try:
                lector = pypdf.PdfReader(io.BytesIO(contenido))
                pags_txt = []
                for idx, pag in enumerate(lector.pages[:60]):
                    t = (pag.extract_text() or "").strip()
                    if t:
                        pags_txt.append(f"--- Pág {idx+1} ---\n{t}")
                texto_doc = "\n".join(pags_txt)[:40000]
                textos_respaldo.append(f"=== CONTENIDO PDF: {arc.filename} ===\n{texto_doc}")
            except Exception:
                textos_respaldo.append(f"=== PDF ADJUNTO (sin capa de texto extraíble): {arc.filename} ===")
        elif mime.startswith("image/") and len(contenido) <= 3_500_000 and len(imagenes_b64_respaldo) < 3:
            b64 = base64.b64encode(contenido).decode("utf-8")
            imagenes_b64_respaldo.append({"filename": arc.filename, "data_url": f"data:{mime};base64,{b64}"})

        if client:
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
                partes_gemini.append(subido)
            else:
                partes_gemini.append(types.Part.from_bytes(data=contenido, mime_type=mime))

    respaldo_ctx = {
        "texto_extraido": "\n\n".join(textos_respaldo),
        "imagenes": imagenes_b64_respaldo
    }
    return partes_gemini, nombres_archivos, archivos_remotos, rutas_temp, respaldo_ctx


def compactar_prompt_para_groq(texto_docs: str, prompt_texto: str, max_chars: int) -> str:
    """Garantiza que las instrucciones finales JSON nunca se corten si el plan gratuito limita tokens."""
    bloque = f"{texto_docs}\n\n{prompt_texto}" if texto_docs else prompt_texto
    if len(bloque) <= max_chars:
        return bloque
    # Conservar inicio del documento + inicio y cierre completo del prompt (donde va el esquema JSON obligatorio)
    cupo_doc = max(4000, int(max_chars * 0.30))
    cupo_prompt_ini = int(max_chars * 0.30)
    cupo_prompt_fin = max_chars - cupo_doc - cupo_prompt_ini - 120
    doc_rec = texto_docs[:cupo_doc] if texto_docs else ""
    if len(prompt_texto) > (cupo_prompt_ini + cupo_prompt_fin):
        pr_rec = prompt_texto[:cupo_prompt_ini] + "\n...[catálogo intermedio resumido por límite TPM]...\n" + prompt_texto[-cupo_prompt_fin:]
    else:
        pr_rec = prompt_texto
    return f"{doc_rec}\n\n{pr_rec}".strip()


async def llamar_groq_respaldo(prompt_texto: str, respaldo_ctx: dict, err_previo=None):
    if not GROQ_API_KEY:
        raise RuntimeError(f"Gemini no disponible ({err_previo}) y falta GROQ_API_KEY en Render.")

    modelos_texto, modelos_vision = await descubrir_modelos_groq()
    texto_docs = respaldo_ctx.get("texto_extraido", "")
    imagenes = respaldo_ctx.get("imagenes", [])

    headers_groq = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    intentos = []
    # Si hay imágenes y la cuenta tiene algún modelo de visión habilitado, probarlo primero
    if imagenes and modelos_vision:
        txt_vis = compactar_prompt_para_groq(texto_docs, prompt_texto, 28000)
        cont_vis = [{"type": "text", "text": txt_vis}]
        for img in imagenes:
            cont_vis.append({"type": "image_url", "image_url": {"url": img["data_url"]}})
        intentos.append((modelos_vision[0], cont_vis, True))

    # Probar los mejores modelos de texto activos en la cuenta del usuario (con tamaño normal y tamaño compacto anti-413/429)
    for mod_id in modelos_texto[:4]:
        intentos.append((mod_id, compactar_prompt_para_groq(texto_docs, prompt_texto, 32000), True))
    # Último recurso ultracompacto por si el límite por minuto (TPM) del tier gratis está ajustado
    intentos.append((modelos_texto[0], compactar_prompt_para_groq(texto_docs, prompt_texto, 18000), False))

    errores_groq = []
    async with httpx.AsyncClient(timeout=75.0) as http:
        for modelo_g, cont_msg, usar_json_mode in intentos:
            try:
                payload = {
                    "model": modelo_g,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Eres el Motor Técnico Aduanero DIAN Colombia. Responde EXCLUSIVAMENTE con un objeto JSON válido, sin comentarios ni bloques markdown."
                        },
                        {"role": "user", "content": cont_msg}
                    ],
                    "temperature": 0.0
                }
                if usar_json_mode:
                    payload["response_format"] = {"type": "json_object"}

                r = await http.post(GROQ_CHAT_URL, headers=headers_groq, json=payload)
                if r.status_code == 200:
                    txt = r.json()["choices"][0]["message"]["content"]
                    # Validar que sea JSON parseable antes de darlo por bueno
                    _ = limpiar_json(txt)
                    return txt, f"Groq Cloud ({modelo_g})"

                errores_groq.append(f"{modelo_g} -> HTTP {r.status_code}: {r.text[:160]}")
                if r.status_code == 404:
                    # Refrescar lista de modelos de Groq si alguno dejó de existir
                    await descubrir_modelos_groq(forzar=True)
                elif r.status_code == 429:
                    await asyncio.sleep(2.5)
            except Exception as e:
                errores_groq.append(f"{modelo_g} -> {str(e)[:140]}")

    resumen_err = " | ".join(errores_groq[:3])
    raise RuntimeError(f"Respaldo Groq agotó intentos ({resumen_err}) || Causa previa Gemini: {err_previo}")


async def generar_con_respaldo(client, partes_gemini, prompt_texto: str, respaldo_ctx: dict, temperature=0.0):
    errores_gemini = []
    if client and GEMINI_API_KEY:
        modelos_activos = descubrir_modelos_gemini(client)
        for modelo in modelos_activos[:4]:
            try:
                resp = client.models.generate_content(
                    model=modelo,
                    contents=partes_gemini + [prompt_texto],
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json"
                    )
                )
                if resp and resp.text:
                    _ = limpiar_json(resp.text)
                    return resp.text, f"Google Gemini ({modelo})"
            except Exception as e:
                msg = str(e)
                errores_gemini.append(f"{modelo}: {msg[:140]}")
                up = msg.upper()
                if "404" in up or "NOT_FOUND" in up:
                    descubrir_modelos_gemini(client, forzar=True)
                    continue
                if any(k in up for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "DEADLINE", "500", "502", "504")):
                    await asyncio.sleep(1.5)
                    continue
                continue

    causa_gemini = " ; ".join(errores_gemini[:2]) if errores_gemini else "Sin llave Gemini"
    if GROQ_API_KEY:
        return await llamar_groq_respaldo(prompt_texto, respaldo_ctx, err_previo=causa_gemini)

    raise RuntimeError(f"Ningún proveedor pudo responder. Detalle Gemini: {causa_gemini}")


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
        "version": "3.8-autodescubrimiento-dinamico-ia",
        "respaldo_groq_activo": bool(GROQ_API_KEY),
        "variables_ok": bool(SUPABASE_URL and SUPABASE_KEY and (GEMINI_API_KEY or GROQ_API_KEY))
    }


@app.get("/diagnostico-ia")
async def diagnostico_modelos_en_vivo():
    """Permite auditar en tiempo real qué modelos están habilitados en las llaves de Gemini y Groq."""
    client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
    gem_mods = descubrir_modelos_gemini(client, forzar=True) if client else []
    groq_txt, groq_vis = await descubrir_modelos_groq(forzar=True) if GROQ_API_KEY else ([], [])
    return {
        "version": "3.8",
        "gemini_modelos_detectados": gem_mods,
        "groq_modelos_texto_detectados": groq_txt,
        "groq_modelos_vision_detectados": groq_vis,
        "supabase_url_configurada": SUPABASE_URL
    }


@app.get("/health")
async def keep_alive_render_y_supabase():
    db_viva = False
    try:
        async with httpx.AsyncClient(timeout=8.0) as http:
            r = await http.get(
                f"{SUPABASE_URL}/rest/v1/arancel_dian?select=subpartida&limit=1",
                headers=sb_headers()
            )
            db_viva = (r.status_code == 200)
    except Exception:
        db_viva = False
    return {"ok": True, "render": "awake", "supabase_db": "awake" if db_viva else "unreachable"}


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
        if not SUPABASE_URL or not SUPABASE_KEY or not (GEMINI_API_KEY or GROQ_API_KEY):
            return JSONResponse(status_code=400, content={"detail": "Faltan llaves en Render."})

        client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
        partes_gemini, nombres_archivos, archivos_remotos, rutas_temp, respaldo_ctx = await cargar_archivos_multimotor(client, archivos)

        prompt_fase_1 = f"""
        Eres un Ingeniero Merceólogo y Auditor de Cumplimiento Aduanero Senior en Colombia (DIAN / VUCE).
        Documentos recibidos ({len(nombres_archivos)}): {", ".join(nombres_archivos) if nombres_archivos else "Solo texto"}.
        - Descripción: {descripcion}
        - Estado: {estado_mercancia} | Origen: {pais_origen}
        - Subpartida sugerida por cliente: {subpartida_cliente or "Ninguna"}
        - Indicaciones del clasificador: {contexto_clasificador or "Ninguna"}

        Devuelve EXCLUSIVAMENTE un objeto JSON válido:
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

        txt_1, _ = await generar_con_respaldo(client, partes_gemini, prompt_fase_1, respaldo_ctx, temperature=0.0)
        perfil = limpiar_json(txt_1)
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
                partidas_fmt = list(set([
                    f'"{re.sub(r"[^0-9]", "", str(p))[:2]}.{re.sub(r"[^0-9]", "", str(p))[2:4]}"'
                    for p in partidas_raw if len(re.sub(r"[^0-9]", "", str(p))) >= 4
                ]))

                if partidas_fmt:
                    parts_str = ",".join(partidas_fmt)
                    r_aran = await http.get(f"{SUPABASE_URL}/rest/v1/arancel_dian?partida=in.({parts_str})&select=subpartida,partida,descripcion,gravamen,iva,iva_condicion_especial,tarifa_verificada&limit=250", headers=sb_headers())
                else:
                    r_aran = await http.get(f"{SUPABASE_URL}/rest/v1/arancel_dian?capitulo=in.({caps_str})&select=subpartida,partida,descripcion,gravamen,iva,iva_condicion_especial,tarifa_verificada&limit=350", headers=sb_headers())
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

                r_notas = await http.get(f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_str})&select=*", headers=sb_headers())
                if r_notas.status_code == 200:
                    notas_db = r_notas.json()

                or_filtros = ",".join([f"subpartida_prefijo.like.{str(c).zfill(2)}*" for c in capitulos])
                r_req = await http.get(f"{SUPABASE_URL}/rest/v1/requisitos_importacion_dian?or=({or_filtros})&select=*&limit=300", headers=sb_headers())
                if r_req.status_code == 200:
                    requisitos_db = r_req.json()

                r_res = await http.get(f"{SUPABASE_URL}/rest/v1/resoluciones_dian?capitulo=in.({caps_str})&select=*&limit=25", headers=sb_headers())
                if r_res.status_code == 200:
                    resoluciones_db = r_res.json()
            else:
                r_res = await http.get(f"{SUPABASE_URL}/rest/v1/resoluciones_dian?select=*&limit=15", headers=sb_headers())
                if r_res.status_code == 200:
                    resoluciones_db = r_res.json()

            r_hist = await http.get(
                f"{SUPABASE_URL}/rest/v1/historial_agencia?select=cliente_nit,numero_factura,nombre_mercancia,subpartida_10_digitos&order=fecha_registro.desc&limit=20",
                headers=sb_headers()
            )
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
        RESOLUCIONES VINCULANTES DIAN / HISTORIAL AGENCIA: {json.dumps(resoluciones_db, ensure_ascii=False)} / {json.dumps(historial_db, ensure_ascii=False)}

        Si la certeza NO es VERDE (es AMARILLO o ROJO), indica en 'documentos_sugeridos_para_certeza' qué documento técnico o fotografía solicitar al proveedor/importador para despejar la duda.

        Devuelve EXCLUSIVAMENTE un objeto JSON válido:
        {{
          "subpartida_10_digitos": "XXXX.XX.XX.XX",
          "descripcion_arancelaria": "Texto oficial",
          "verificado_en_bd_local": true,
          "semaforo_certeza": "VERDE",
          "porcentaje_confianza": 92,
          "evaluacion_hipotesis_cliente": "...",
          "inconsistencias_documentales": [],
          "documentos_sugeridos_para_certeza": ["Ej: Ficha técnica..."],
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

        txt_2, motor_usado = await generar_con_respaldo(client, partes_gemini, prompt_fase_2, respaldo_ctx, temperature=0.0)
        resultado = limpiar_json(txt_2)

        mapa_aran = {f.get("subpartida"): f for f in subpartidas_db if isinstance(f, dict)}
        cod_elegido = normalizar_subpartida_10(resultado.get("subpartida_10_digitos", ""))
        resultado["subpartida_10_digitos"] = cod_elegido
        if cod_elegido in mapa_aran:
            fila_oficial = mapa_aran[cod_elegido]
            resultado["verificado_en_bd_local"] = True
            resultado["descripcion_arancelaria"] = fila_oficial.get("descripcion") or resultado.get("descripcion_arancelaria", "")
            resultado.setdefault("liquidacion_tributaria", {})
            if fila_oficial.get("tarifa_verificada"):
                resultado["liquidacion_tributaria"]["gravamen_arancelario"] = f"{fila_oficial.get('gravamen')} (Verificado Decreto 1881/1131 en Supabase)"
            else:
                resultado["liquidacion_tributaria"]["gravamen_arancelario"] = f"{fila_oficial.get('gravamen')} ⚠️ Confirmar % en perfil MUISCA DIAN"
            iva_of = fila_oficial.get("iva", "")
            cond_iva = fila_oficial.get("iva_condicion_especial", "")
            resultado["liquidacion_tributaria"]["iva"] = f"{iva_of} — {cond_iva}" if cond_iva else iva_of
        else:
            resultado["verificado_en_bd_local"] = False

        resultado["motor_ia_utilizado"] = motor_usado
        resultado["documentos_analizados"] = nombres_archivos + [f"Motor IA: {motor_usado}"]
        return resultado

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Detalle técnico del servidor: {str(e)}"})
    finally:
        limpiar_temporales(rutas_temp, archivos_remotos)


# =====================================================================
# MODO 2: CLASIFICACIÓN MASIVA DE FACTURA / PROFORMA + DESCRIPCIÓN BL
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
        if not SUPABASE_URL or not SUPABASE_KEY or not (GEMINI_API_KEY or GROQ_API_KEY):
            return JSONResponse(status_code=400, content={"detail": "Faltan llaves en Render."})

        client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
        partes_gemini, nombres_archivos, archivos_remotos, rutas_temp, respaldo_ctx = await cargar_archivos_multimotor(client, archivos)

        prompt_extraccion = f"""
        Eres un Auditor Jefe de Arancel y Valoración de una Agencia de Aduanas Nivel 1 en Colombia (DIAN).
        Analiza íntegramente las Facturas Comerciales, Proformas, Packing Lists y documentos adjuntos ({", ".join(nombres_archivos) if nombres_archivos else "texto suministrado"}).

        CONTEXTO SUMINISTRADO POR EL CLASIFICADOR DE LA AGENCIA:
        - Destino / Uso o notas de la operación: {descripcion} | {contexto_clasificador}
        - Importador / NIT: {cliente_nit}
        - País de origen: {pais_origen} | Condición: {estado_mercancia}

        TAREAS OBLIGATORIAS EN FASE 1:
        1. Extrae TODAS LAS LÍNEAS / ÍTEMS de la Factura o Proforma (sin omitir ninguna).
        2. Cruza Factura vs. Packing List (si se adjuntó): detecta discrepancias en bultos, pesos netos/brutos, valores o unidades.
        3. Evalúa RGI 2a (artículo desmontado) y Capítulo 98 (CKD ensambladoras autorizadas).
        4. Aplica Notas de Exclusión de Partes (Nota 2 Sección XV, Nota 2 Sección XVI y Nota 2 Sección XVII).
        5. Para cada ítem indica hasta 3 partidas de 4 dígitos candidatas (ej. '87.14', '73.20', '85.37').

        Devuelve EXCLUSIVAMENTE un objeto JSON válido (NO una lista):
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

        txt_1, _ = await generar_con_respaldo(client, partes_gemini, prompt_extraccion, respaldo_ctx, temperature=0.0)
        fase1 = limpiar_json(txt_1)
        partidas_raw = fase1.get("partidas_4_digitos_a_consultar", [])
        for it_det in (fase1.get("items_detectados") or []):
            if isinstance(it_det, dict):
                partidas_raw.extend(it_det.get("partidas_candidatas") or [])

        partidas_fmt = []
        capitulos_set = set()
        prefijos_4 = []
        for p in partidas_raw:
            digs = re.sub(r"\D", "", str(p))
            if len(digs) >= 4:
                partidas_fmt.append(f'"{digs[:2]}.{digs[2:4]}"')
                capitulos_set.add(f'"{digs[:2]}"')
                prefijos_4.append(digs[:4])

        subpartidas_db, notas_db, requisitos_db, resoluciones_db = [], [], [], []
        async with httpx.AsyncClient(timeout=25.0) as http:
            if partidas_fmt:
                parts_str = ",".join(list(set(partidas_fmt)))
                r_aran = await http.get(
                    f"{SUPABASE_URL}/rest/v1/arancel_dian?partida=in.({parts_str})&select=subpartida,partida,descripcion,gravamen,iva,iva_condicion_especial,tarifa_verificada&limit=350",
                    headers=sb_headers()
                )
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

            if capitulos_set:
                caps_str = ",".join(list(capitulos_set))
                r_not = await http.get(f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_str})&select=*", headers=sb_headers())
                if r_not.status_code == 200:
                    notas_db = r_not.json()

                r_res = await http.get(f"{SUPABASE_URL}/rest/v1/resoluciones_dian?capitulo=in.({caps_str})&select=*&limit=20", headers=sb_headers())
                if r_res.status_code == 200:
                    resoluciones_db = r_res.json()

            if prefijos_4:
                or_req = ",".join([f"subpartida_prefijo.like.{p[:2]}*{p[2:4]}*" for p in set(prefijos_4)])
                r_req = await http.get(f"{SUPABASE_URL}/rest/v1/requisitos_importacion_dian?or=({or_req})&select=subpartida_prefijo,entidad,requisito,norma_legal&limit=250", headers=sb_headers())
                if r_req.status_code == 200:
                    requisitos_db = r_req.json()

        # Catálogo compacto para que quepa holgadamente tanto en Gemini como en Groq gratuito
        catalogo_compacto = [
            f"{x.get('subpartida')} | {x.get('descripcion')} | Arancel:{x.get('gravamen')} | IVA:{x.get('iva')}"
            for x in subpartidas_db if isinstance(x, dict)
        ]

        prompt_clasificacion_items = f"""
        Actúa como Comité Técnico de Clasificación y Cumplimiento Aduanero DIAN (Colombia - Decreto 1881 de 2021, Circular 004 de 2024 MinCIT/VUCE y Res. 057/2015).

        AUDITORÍA FASE 1 DE LA FACTURA / PROFORMA: {json.dumps(fase1, ensure_ascii=False)}
        CONTEXTO DEL USUARIO: Destino: {descripcion} | {contexto_clasificador} | Origen: {pais_origen} | Estado: {estado_mercancia}
        NOTAS LEGALES EN SUPABASE: {json.dumps(notas_db, ensure_ascii=False)}
        DOCTRINA VINCULANTE DIAN EN SUPABASE: {json.dumps(resoluciones_db, ensure_ascii=False)}
        REQUISITOS VUCE EN SUPABASE: {json.dumps(requisitos_db, ensure_ascii=False)}
        SUBPARTIDAS VIGENTES EN SUPABASE:
        {chr(10).join(catalogo_compacto)}

        INSTRUCCIONES OBLIGATORIAS:
        1. Clasifica TODOS los ítems de la factura/proforma en 'items_clasificados', en el mismo orden.
        2. Si un ítem agrupa mercancías de distintas partidas (ej. "Electrical components" con faro, switch, convertidor, cable, instrumento), pon 'requiere_desglose_factura': true, 'semaforo_certeza': 'ROJO', y lista en 'subpartidas_desglose_obligatorio' los códigos de 10 dígitos de cada subcomponente.
        3. Si es envase/embalaje normal de transporte facturado aparte (ej. "wooden box"), pon 'tratamiento_rgi5b_embalaje': true, aplica RGI 5b y exige sello NIMF-15 (ICA).
        4. Para cada ítem en AMARILLO o ROJO llena 'documentos_sugeridos_subsanacion' y 'preguntas_tecnicas_subsanacion'.
        5. Redacta en 'resumen_operacion' la DESCRIPCIÓN GENERAL PARA EL BILL OF LADING (BL):
           - Evita frases vagas ("SPARE PARTS", "GENERAL CARGO") y evita declarar "COMPLETE VEHICLE / CKD" si se nacionalizará como partes individuales sin resolución CKD.
           - Agrupa de forma concisa las familias reales de mercancías, referencia el número de factura, incluye los principales HS Codes a 6 dígitos (sin embalajes RGI 5b) y menciona NIMF-15 / ISPM-15 si hay madera.
           - Entrega versión en ESPAÑOL (MUISCA 1166) y en INGLÉS (Draft BL Shipper), en MAYÚSCULAS.

        Devuelve EXCLUSIVAMENTE un objeto JSON válido (NO una lista):
        {{
          "resumen_operacion": {{
            "numero_factura": "...",
            "proveedor": "...",
            "importador": "{cliente_nit}",
            "pais_origen": "{pais_origen}",
            "moneda_y_total": "...",
            "total_items_factura": 11,
            "descripcion_general_bl_espanol": "PARTES Y COMPONENTES NUEVOS PARA... SEGUN FACTURA ... HS CODES: XXXX.XX, YYYY.YY",
            "descripcion_general_bl_ingles": "NEW PARTS AND COMPONENTS FOR... AS PER INVOICE ... HS CODES: XXXXXX, YYYYYY",
            "hs_codes_6_digitos_bl": ["8714.10", "8537.10", "7320.10"],
            "notas_instruccion_bl": "Verificar coincidencia de bultos y peso bruto con Packing List; incluir sello NIMF-15/ISPM-15 si hay madera.",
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
              "semaforo_certeza": "VERDE",
              "porcentaje_confianza": 90,
              "sustento_tecnico_rgi": "...",
              "subpartidas_desglose_obligatorio": [],
              "documentos_sugeridos_subsanacion": [],
              "preguntas_tecnicas_subsanacion": [],
              "dictamen_comparativo_subpartida": "",
              "gravamen": "...",
              "iva": "19%",
              "requisitos_vuce_y_puerto": "...",
              "descripcion_minima_res057": "..."
            }}
          ]
        }}
        """

        # Para Fase 2 en Groq usamos el resumen estructurado de Fase 1 sin repetir 40k caracteres crudos del PDF
        respaldo_fase2 = {
            "texto_extraido": (respaldo_ctx.get("texto_extraido") or "")[:10000],
            "imagenes": []
        }
        txt_2, motor_usado = await generar_con_respaldo(client, partes_gemini, prompt_clasificacion_items, respaldo_fase2, temperature=0.0)
        resultado = limpiar_json(txt_2)

        mapa_aran = {fila.get("subpartida"): fila for fila in subpartidas_db if isinstance(fila, dict)}
        codigos_faltantes_consulta = []
        for it in resultado.get("items_clasificados", []):
            if isinstance(it, dict):
                cod = normalizar_subpartida_10(it.get("subpartida_10_digitos", ""))
                it["subpartida_10_digitos"] = cod
                if cod and cod not in mapa_aran and len(re.sub(r"\D", "", cod)) == 10:
                    codigos_faltantes_consulta.append(f'"{cod}"')

        if codigos_faltantes_consulta:
            async with httpx.AsyncClient(timeout=12.0) as http:
                r_extra = await http.get(
                    f"{SUPABASE_URL}/rest/v1/arancel_dian?subpartida=in.({','.join(set(codigos_faltantes_consulta))})&select=subpartida,descripcion,gravamen,iva,tarifa_verificada",
                    headers=sb_headers()
                )
                if r_extra.status_code == 200:
                    for fx in r_extra.json():
                        mapa_aran[fx.get("subpartida")] = fx

        for it in resultado.get("items_clasificados", []):
            if isinstance(it, dict):
                cod = it.get("subpartida_10_digitos", "")
                if cod in mapa_aran:
                    f_of = mapa_aran[cod]
                    it["verificado_en_bd_local"] = True
                    it["descripcion_arancelaria"] = f_of.get("descripcion") or it.get("descripcion_arancelaria", "")
                    it["gravamen"] = f_of.get("gravamen") if f_of.get("tarifa_verificada") else f"{f_of.get('gravamen')} (Confirmar MUISCA)"
                    it["iva"] = f_of.get("iva", it.get("iva", "19%"))
                else:
                    it["verificado_en_bd_local"] = False

        resultado["motor_ia_utilizado"] = motor_usado
        resultado["documentos_analizados"] = nombres_archivos + [f"Motor IA: {motor_usado}"]
        return resultado

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Detalle técnico del servidor: {str(e)}"})
    finally:
        limpiar_temporales(rutas_temp, archivos_remotos)


# =====================================================================
# MEJORA 4: SUBSANACIÓN QUIRÚRGICA DE ÍTEM + JUICIO COMPARATIVO DE SUBPARTIDA
# =====================================================================
@app.post("/subsanar-item-factura")
async def subsanar_item_individual(
    item_actual_json: str = Form(...),
    contexto_operacion: str = Form(""),
    pais_origen: str = Form("No especificado"),
    aclaracion_clasificador: str = Form(""),
    subpartida_sugerida: str = Form(""),
    archivos: List[UploadFile] = File(default=[])
):
    archivos_remotos, rutas_temp = [], []
    try:
        item_actual = json.loads(item_actual_json)
        client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
        partes_gemini, nombres_archivos, archivos_remotos, rutas_temp, respaldo_ctx = await cargar_archivos_multimotor(client, archivos)

        cod_actual = normalizar_subpartida_10(item_actual.get("subpartida_10_digitos", ""))
        cod_sugerido = normalizar_subpartida_10(subpartida_sugerida) if subpartida_sugerida.strip() else ""

        codigos_interes = [cod_actual]
        if cod_sugerido:
            codigos_interes.append(cod_sugerido)
        for s_desg in (item_actual.get("subpartidas_desglose_obligatorio") or []):
            for m_c in re.findall(r"\d{4}[\.\s]?\d{2}[\.\s]?\d{2}[\.\s]?\d{2}", str(s_desg)):
                codigos_interes.append(normalizar_subpartida_10(m_c))

        prompt_radar = f"""
        Ítem de factura a subsanar: {json.dumps(item_actual, ensure_ascii=False)}
        Contexto general de factura: {contexto_operacion} | Origen: {pais_origen}
        Nueva aclaración del clasificador: {aclaracion_clasificador or "Ninguna"}
        Subpartida sugerida por el clasificador para comparar: {cod_sugerido or "Ninguna"}
        Archivos soporte nuevos adjuntos: {", ".join(nombres_archivos) if nombres_archivos else "Ninguno"}

        Indica hasta 6 partidas arancelarias de 4 dígitos (formato '87.14', '85.12', etc.) que deban consultarse en Supabase.
        Devuelve EXCLUSIVAMENTE un objeto JSON: {{"partidas_4_digitos": ["87.14", "87.08"]}}
        """
        txt_rad, _ = await generar_con_respaldo(client, partes_gemini, prompt_radar, respaldo_ctx, temperature=0.0)
        partidas_radar = limpiar_json(txt_rad).get("partidas_4_digitos", [])

        partidas_fmt = set()
        capitulos_set = set()
        prefijos_4 = set()

        for c in codigos_interes + partidas_radar:
            digs = re.sub(r"\D", "", str(c))
            if len(digs) >= 4:
                partidas_fmt.add(f'"{digs[:2]}.{digs[2:4]}"')
                capitulos_set.add(f'"{digs[:2]}"')
                prefijos_4.add(digs[:4])

        subpartidas_db, notas_db, requisitos_db, resoluciones_db = [], [], [], []
        fila_sugerida_exacta = None
        async with httpx.AsyncClient(timeout=20.0) as http:
            if partidas_fmt:
                r_aran = await http.get(
                    f"{SUPABASE_URL}/rest/v1/arancel_dian?partida=in.({','.join(partidas_fmt)})&select=subpartida,partida,descripcion,gravamen,iva,iva_condicion_especial,tarifa_verificada&limit=350",
                    headers=sb_headers()
                )
                if r_aran.status_code == 200:
                    subpartidas_db = r_aran.json()

            if cod_sugerido and len(re.sub(r"\D", "", cod_sugerido)) == 10:
                r_sug = await http.get(
                    f"{SUPABASE_URL}/rest/v1/arancel_dian?subpartida=eq.{cod_sugerido}&select=*",
                    headers=sb_headers()
                )
                if r_sug.status_code == 200 and r_sug.json():
                    fila_sugerida_exacta = r_sug.json()[0]

            if capitulos_set:
                caps_q = ",".join(capitulos_set)
                r_not = await http.get(
                    f"{SUPABASE_URL}/rest/v1/notas_legales?codigo_referencia=in.({caps_q})&select=*",
                    headers=sb_headers()
                )
                if r_not.status_code == 200:
                    notas_db = r_not.json()

                r_res = await http.get(
                    f"{SUPABASE_URL}/rest/v1/resoluciones_dian?capitulo=in.({caps_q})&select=*&limit=20",
                    headers=sb_headers()
                )
                if r_res.status_code == 200:
                    resoluciones_db = r_res.json()

            if prefijos_4:
                or_req = ",".join([f"subpartida_prefijo.like.{p[:2]}*{p[2:4]}*" for p in prefijos_4])
                r_req = await http.get(
                    f"{SUPABASE_URL}/rest/v1/requisitos_importacion_dian?or=({or_req})&select=subpartida_prefijo,entidad,requisito,norma_legal&limit=250",
                    headers=sb_headers()
                )
                if r_req.status_code == 200:
                    requisitos_db = r_req.json()

        catalogo_compacto = [
            f"{x.get('subpartida')} | {x.get('descripcion')} | Arancel:{x.get('gravamen')} | IVA:{x.get('iva')}"
            for x in subpartidas_db if isinstance(x, dict)
        ]

        prompt_subsanacion = f"""
        Actúa como Comité Técnico de Clasificación Arancelaria de la DIAN (Colombia).
        Estás resolviendo la SUBSANACIÓN TÉCNICA Y/O JUICIO COMPARATIVO DE SUBPARTIDA de un ítem específico de una Factura Comercial.

        1. ESTADO ANTERIOR DEL ÍTEM: {json.dumps(item_actual, ensure_ascii=False)}
        2. NUEVA EVIDENCIA APORTADA:
        - Contexto de la operación: {contexto_operacion} | País de origen: {pais_origen}
        - Aclaración técnica escrita: "{aclaracion_clasificador or 'No suministrada'}"
        - Nuevos documentos/fotos subidos: {", ".join(nombres_archivos) if nombres_archivos else "Ninguno"}
        - SUBPARTIDA SUGERIDA POR EL USUARIO PARA COMPARAR: "{cod_sugerido or 'No se sugirió código alternativo'}"
        - Datos oficiales en Supabase de la subpartida sugerida: {json.dumps(fila_sugerida_exacta, ensure_ascii=False) if fila_sugerida_exacta else "No ingresada o no existe en Arancel vigente"}

        3. BASE OFICIAL SUPABASE:
        - Notas Legales: {json.dumps(notas_db, ensure_ascii=False)}
        - Resoluciones Vinculantes DIAN: {json.dumps(resoluciones_db, ensure_ascii=False)}
        - Requisitos VUCE: {json.dumps(requisitos_db, ensure_ascii=False)}
        - Subpartidas Vigentes:
        {chr(10).join(catalogo_compacto)}

        REGLAS DE DECISIÓN:
        - Si el usuario ingresó una subpartida sugerida, realiza juicio comparativo riguroso por RGI 1, Notas Legales y RGI 6 entre el código anterior y el sugerido (no aceptes códigos que violen Notas de Exclusión ni códigos inexistentes en Supabase).
        - Si el ítem era un conjunto heterogéneo y el usuario aportó o pidió desglose en sus componentes, puedes devolver múltiples filas en 'items_resultantes' (ej. item_nro "6.1", "6.2"...).

        Devuelve EXCLUSIVAMENTE un objeto JSON válido:
        {{
          "resumen_subsanacion": "Síntesis ejecutiva de lo resuelto o del juicio comparativo entre subpartidas",
          "items_resultantes": [
            {{
              "item_nro": "{item_actual.get('item_nro', 1)}",
              "producto_factura": "...",
              "cantidad_y_valor": "...",
              "subpartida_10_digitos": "XXXX.XX.XX.XX",
              "descripcion_arancelaria": "...",
              "verificado_en_bd_local": true,
              "requiere_desglose_factura": false,
              "tratamiento_rgi5b_embalaje": false,
              "semaforo_certeza": "VERDE",
              "porcentaje_confianza": 96,
              "sustento_tecnico_rgi": "...",
              "dictamen_comparativo_subpartida": "Comparación directa entre código A vs código B (si aplica)",
              "subpartidas_desglose_obligatorio": [],
              "documentos_sugeridos_subsanacion": [],
              "preguntas_tecnicas_subsanacion": [],
              "gravamen": "...",
              "iva": "19%",
              "requisitos_vuce_y_puerto": "...",
              "descripcion_minima_res057": "..."
            }}
          ]
        }}
        """

        txt_res, motor_usado = await generar_con_respaldo(client, partes_gemini, prompt_subsanacion, respaldo_ctx, temperature=0.0)
        resultado = limpiar_json(txt_res)

        mapa_aran = {fila.get("subpartida"): fila for fila in subpartidas_db if isinstance(fila, dict)}
        if fila_sugerida_exacta and fila_sugerida_exacta.get("subpartida"):
            mapa_aran[fila_sugerida_exacta["subpartida"]] = fila_sugerida_exacta

        for it in resultado.get("items_resultantes", []):
            if isinstance(it, dict):
                cod = normalizar_subpartida_10(it.get("subpartida_10_digitos", ""))
                it["subpartida_10_digitos"] = cod
                if cod in mapa_aran:
                    f_of = mapa_aran[cod]
                    it["verificado_en_bd_local"] = True
                    it["descripcion_arancelaria"] = f_of.get("descripcion") or it.get("descripcion_arancelaria", "")
                    it["gravamen"] = f_of.get("gravamen") if f_of.get("tarifa_verificada") else f"{f_of.get('gravamen')} (Confirmar MUISCA)"
                    it["iva"] = f_of.get("iva", it.get("iva", "19%"))
                else:
                    it["verificado_en_bd_local"] = False

        resultado["motor_ia_utilizado"] = motor_usado
        return resultado

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Error al subsanar ítem: {str(e)}"})
    finally:
        limpiar_temporales(rutas_temp, archivos_remotos)


# =====================================================================
# HISTORIAL CONSOLIDADO POR CLIENTE + NO. FACTURA (UPSERT + BUSCADOR)
# =====================================================================
class RegistroHistorial(BaseModel):
    cliente_nit: str
    numero_factura: str = "SIN-FACTURA"
    nombre_mercancia: str
    subpartida_10_digitos: str
    certeza: str
    perfil_merceologico: dict
    sustento_rgi: str
    liquidacion_y_vuce: dict
    descripcion_minima_casilla91: str = ""


def preparar_fila_historial(datos: RegistroHistorial) -> dict:
    cli = (datos.cliente_nit or "CLIENTE GENERAL").strip().upper()
    cli = re.sub(r"\s*\(FACT\.\s*[^)]+\)", "", cli).strip() or "CLIENTE GENERAL"
    fac = (datos.numero_factura or "SIN-FACTURA").strip().upper() or "SIN-FACTURA"
    nom = (datos.nombre_mercancia or "MERCANCIA").strip()
    clave = re.sub(r"\s+", " ", nom.upper()).strip()[:180]
    return {
        "cliente_nit": cli,
        "numero_factura": fac,
        "item_clave": clave,
        "nombre_mercancia": nom,
        "subpartida_10_digitos": normalizar_subpartida_10(datos.subpartida_10_digitos),
        "certeza": datos.certeza,
        "perfil_merceologico": datos.perfil_merceologico,
        "sustento_rgi": datos.sustento_rgi,
        "liquidacion_y_vuce": datos.liquidacion_y_vuce,
        "descripcion_minima_casilla91": datos.descripcion_minima_casilla91 or "",
        "fecha_registro": "now()"
    }


@app.post("/historial")
async def guardar_historial(datos: RegistroHistorial):
    headers_up = sb_headers()
    headers_up["Prefer"] = "resolution=merge-duplicates,return=representation"
    fila = preparar_fila_historial(datos)
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.post(
            f"{SUPABASE_URL}/rest/v1/historial_agencia?on_conflict=cliente_nit,numero_factura,item_clave",
            headers=headers_up,
            json=fila
        )
        if r.status_code not in (200, 201):
            return JSONResponse(status_code=400, content={"detail": f"Error Supabase: {r.text}"})
        return {"mensaje": "Actualizado en Base Consolidada", "dato": r.json()}


@app.post("/historial-lote")
async def guardar_historial_lote(registros: List[RegistroHistorial]):
    headers_up = sb_headers()
    headers_up["Prefer"] = "resolution=merge-duplicates,return=representation"
    mapa_unico = {}
    for reg in registros:
        f = preparar_fila_historial(reg)
        llave = (f["cliente_nit"], f["numero_factura"], f["item_clave"])
        mapa_unico[llave] = f
    payload = list(mapa_unico.values())

    async with httpx.AsyncClient(timeout=25.0) as http:
        r = await http.post(
            f"{SUPABASE_URL}/rest/v1/historial_agencia?on_conflict=cliente_nit,numero_factura,item_clave",
            headers=headers_up,
            json=payload
        )
        if r.status_code not in (200, 201):
            return JSONResponse(status_code=400, content={"detail": f"Error Supabase Lote: {r.text}"})
        return {
            "mensaje": f"Se consolidaron/actualizaron {len(payload)} partidas de la factura (sin duplicar versiones anteriores).",
            "cantidad": len(payload)
        }


@app.get("/historial")
async def listar_historial(q: str = ""):
    termino = (q or "").strip()
    url = f"{SUPABASE_URL}/rest/v1/historial_agencia?select=*&order=fecha_registro.desc&limit=250"
    if termino:
        t_limpio = re.sub(r"[(),*]", "", termino)
        t_cod = normalizar_subpartida_10(t_limpio) if len(re.sub(r"\D", "", t_limpio)) == 10 else t_limpio
        filtro_or = (
            f"subpartida_10_digitos.ilike.*{t_cod}*,"
            f"subpartida_10_digitos.ilike.*{t_limpio}*,"
            f"numero_factura.ilike.*{t_limpio}*,"
            f"cliente_nit.ilike.*{t_limpio}*,"
            f"nombre_mercancia.ilike.*{t_limpio}*"
        )
        url = f"{SUPABASE_URL}/rest/v1/historial_agencia?or=({filtro_or})&select=*&order=fecha_registro.desc&limit=250"

    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.get(url, headers=sb_headers())
        return r.json() if r.status_code == 200 else []


@app.delete("/historial/{registro_id}")
async def eliminar_registro_historial(registro_id: int):
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.delete(f"{SUPABASE_URL}/rest/v1/historial_agencia?id=eq.{registro_id}", headers=sb_headers())
        if r.status_code not in (200, 204):
            return JSONResponse(status_code=400, content={"detail": f"No se pudo eliminar: {r.text}"})
        return {"ok": True}


@app.delete("/historial-factura")
async def eliminar_factura_completa_historial(cliente_nit: str, numero_factura: str):
    cli = cliente_nit.strip().upper()
    fac = numero_factura.strip().upper()
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.delete(
            f"{SUPABASE_URL}/rest/v1/historial_agencia?cliente_nit=eq.{cli}&numero_factura=eq.{fac}",
            headers=sb_headers()
        )
        if r.status_code not in (200, 204):
            return JSONResponse(status_code=400, content={"detail": f"No se pudo limpiar factura: {r.text}"})
        return {"ok": True}


# =====================================================================
# MEJORA 5: VALIDADOR ESTRICTO DE CASILLA 91 (RESOLUCIÓN 057 DE 2015)
# =====================================================================
class SolicitudValidarCasilla91(BaseModel):
    subpartida_10_digitos: str
    borrador_casilla_91: str
    contexto_mercancia: str = ""
    estado_mercancia: str = "Nueva"


def seleccionar_prefijos_res057(subpartida: str):
    digs = re.sub(r"\D", "", subpartida or "")
    if len(digs) < 2:
        return ["GENERAL"]
    cap = int(digs[:2])
    part4 = digs[:4]
    prefijos = ["GENERAL"]
    if 28 <= cap <= 39:
        prefijos.append("28-38")
    if part4 == "4011":
        prefijos.append("4011")
    if 50 <= cap <= 60:
        prefijos.append("50-60")
    if 61 <= cap <= 63:
        prefijos.append("61-63")
    if cap == 64:
        prefijos.append("64")
    if 72 <= cap <= 76:
        prefijos.append("72-76")
    if cap == 84:
        prefijos.append("84")
    if cap == 85:
        prefijos.append("85")
    if part4 in {"8701", "8702", "8703", "8704", "8705", "8711"}:
        prefijos.append("8701-8711")
    if part4 in {"8708", "8714"}:
        prefijos.append("8708-8714")
    if cap == 90:
        prefijos.append("90")
    return prefijos


@app.post("/validar-casilla91")
async def validar_descripcion_minima_casilla91(req: SolicitudValidarCasilla91):
    try:
        cod = normalizar_subpartida_10(req.subpartida_10_digitos)
        borrador = (req.borrador_casilla_91 or "").strip()

        alertas_duras = []
        palabras_prohibidas = re.findall(
            r"\b(ETC\.?|VARIOS|ACCESORIOS EN GENERAL|REPUESTOS EN GENERAL|MISCELANEOS|ASSORTED)\b",
            borrador.upper()
        )
        if palabras_prohibidas:
            alertas_duras.append(
                f"PALABRA PROHIBIDA EN CASILLA 91 DETECTADA ({', '.join(set(palabras_prohibidas))}): La DIAN rechaza descripciones abiertas o genéricas."
            )
        if "MARCA" not in borrador.upper():
            alertas_duras.append("Falta atributo explícito 'MARCA:' (si físicamente no ostenta marca, debe declararse expresamente 'MARCA: NO TIENE' o 'SIN MARCA').")
        if not any(k in borrador.upper() for k in ("REF", "REFERENCIA", "MODELO", "PART")):
            alertas_duras.append("Falta atributo explícito 'REFERENCIA:' o 'MODELO:' (si no trae, declarar 'REFERENCIA: NO TIENE' tras verificación física).")

        prefijos = seleccionar_prefijos_res057(cod)
        prefs_str = ",".join([f'"{p}"' for p in prefijos])
        fila_arancel = {}
        reglas_db = []

        async with httpx.AsyncClient(timeout=15.0) as http:
            r_a = await http.get(
                f"{SUPABASE_URL}/rest/v1/arancel_dian?subpartida=eq.{cod}&select=subpartida,descripcion,unidad_fisica_dian",
                headers=sb_headers()
            )
            if r_a.status_code == 200 and r_a.json():
                fila_arancel = r_a.json()[0]

            r_reg = await http.get(
                f"{SUPABASE_URL}/rest/v1/reglas_descripcion_minima?prefijo_arancel=in.({prefs_str})&select=*",
                headers=sb_headers()
            )
            if r_reg.status_code == 200:
                reglas_db = r_reg.json()

        exige_serial_norma = any(r.get("exige_serial") for r in reglas_db)
        if exige_serial_norma and not any(k in borrador.upper() for k in ("SERIAL", "SERIE", "S/N", "IMEI", "VIN", "CHASIS")):
            alertas_duras.append("ALERTA DE APREHENSIÓN (MERCANCÍA SINGULARIZADA): Este capítulo exige NÚMERO DE SERIAL / VIN / IMEI cuando el bien lo ostenta físicamente.")

        client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
        prompt_auditoria_91 = f"""
        Actúa como Inspector Jefe de Fiscalización Aduanera DIAN en Puerto (Colombia - Resolución Conjunta 057 de 2015 MinCIT/DIAN y Decreto Ley 920 de 2023).
        Audita rigurosamente este borrador de CASILLA 91 (Descripción de las Mercancías en la Declaración de Importación Formulario 500):

        - SUBPARTIDA A DECLARAR: {cod} — {fila_arancel.get('descripcion', 'Verificar texto arancelario')}
        - CONDICIÓN: {req.estado_mercancia}
        - CONTEXTO DE LA MERCANCÍA EN FACTURA: {req.contexto_mercancia}
        - BORRADOR ACTUAL DE CASILLA 91: "{borrador}"
        - HALLAZGOS AUTOMÁTICOS DETECTADOS: {json.dumps(alertas_duras, ensure_ascii=False)}
        - REGLAS OFICIALES RESOLUCIÓN 057 DE 2015 EN SUPABASE: {json.dumps(reglas_db, ensure_ascii=False)}

        INSTRUCCIONES ESTRICTAS:
        1. Verifica atributo por atributo exigido por la Resolución 057 de 2015 para la subpartida {cod}.
        2. Clasifica cada atributo obligatorio como "CUMPLIDO", "FALTANTE" o "INCOMPLETO".
        3. Determina el 'estado_casilla_91': "APROBADA PARA MUISCA", "REQUIERE COMPLETAR DATOS" o "RIESGO DE APREHENSIÓN / SANCIÓN".
        4. Redacta en 'texto_blindado_muisca_mayusculas' la redacción oficial en ESPAÑOL y en MAYÚSCULAS lista para MUISCA/SYGA (usa marcadores entre [CORCHETES] si falta un dato real como serial o marca, sin inventarlo).

        Devuelve EXCLUSIVAMENTE un objeto JSON válido:
        {{
          "subpartida_auditada": "{cod}",
          "estado_casilla_91": "APROBADA PARA MUISCA | REQUIERE COMPLETAR DATOS | RIESGO DE APREHENSIÓN / SANCIÓN",
          "puntaje_cumplimiento": 85,
          "exige_serial_singularizado": {str(exige_serial_norma).lower()},
          "checklist_atributos_res057": [
            {{
              "atributo": "Producto / Marca / Referencia / Serial / Uso",
              "estado": "CUMPLIDO | FALTANTE | INCOMPLETO",
              "detalle": "Detalle técnico"
            }}
          ],
          "alertas_sancion_o_aprehension": ["Lista concreta de riesgos detectados en inspección DIAN"],
          "texto_blindado_muisca_mayusculas": "PRODUCTO: ...; MARCA: ...; REFERENCIA: ...; SERIAL: ...; USO: ..."
        }}
        """

        txt_resp, motor_usado = await generar_con_respaldo(client, [], prompt_auditoria_91, {"texto_extraido": "", "imagenes": []}, temperature=0.0)
        resultado = limpiar_json(txt_resp)
        resultado["motor_ia_utilizado"] = motor_usado
        return resultado

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Error auditando Casilla 91: {str(e)}"})


# =====================================================================
# MEJORA 6: GESTOR Y EXTRACTOR AUTOMÁTICO DE RESOLUCIONES OFICIALES DIAN
# =====================================================================
@app.get("/resoluciones")
async def listar_resoluciones_dian(capitulo: str = ""):
    filtro = f"&capitulo=eq.{capitulo.strip().zfill(2)}" if capitulo.strip() else ""
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.get(
            f"{SUPABASE_URL}/rest/v1/resoluciones_dian?select=*{filtro}&order=id.desc&limit=100",
            headers=sb_headers()
        )
        return r.json() if r.status_code == 200 else []


class NuevaResolucionManual(BaseModel):
    numero_resolucion: str
    fecha_resolucion: str = ""
    subpartida_otorgada: str
    producto_resuelto: str
    criterio_rgi_vinculante: str
    palabras_clave: str = ""


@app.post("/resoluciones-manual")
async def guardar_resolucion_manual(req: NuevaResolucionManual):
    cod = normalizar_subpartida_10(req.subpartida_otorgada)
    digs = re.sub(r"\D", "", cod)
    cap = digs[:2] if len(digs) >= 2 else "00"
    part = f"{digs[:2]}.{digs[2:4]}" if len(digs) >= 4 else ""
    fila = {
        "numero_resolucion": req.numero_resolucion.strip(),
        "fecha_resolucion": req.fecha_resolucion.strip(),
        "capitulo": cap,
        "partida": part,
        "subpartida_otorgada": cod,
        "producto_resuelto": req.producto_resuelto.strip(),
        "criterio_rgi_vinculante": req.criterio_rgi_vinculante.strip(),
        "palabras_clave": req.palabras_clave.strip()
    }
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.post(f"{SUPABASE_URL}/rest/v1/resoluciones_dian", headers=sb_headers(), json=fila)
        if r.status_code not in (200, 201):
            return JSONResponse(status_code=400, content={"detail": f"Error Supabase: {r.text}"})
        return {"mensaje": "Resolución DIAN guardada como precedente vinculante", "dato": r.json()}


@app.post("/cargar-resolucion-pdf")
async def extraer_y_guardar_resoluciones_pdf(archivos: List[UploadFile] = File(...)):
    archivos_remotos, rutas_temp = [], []
    try:
        client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
        partes_gemini, nombres_archivos, archivos_remotos, rutas_temp, respaldo_ctx = await cargar_archivos_multimotor(client, archivos)

        prompt_res = """
        Lee íntegramente estos documentos oficiales de Resoluciones de Clasificación Arancelaria expedidas por la DIAN (Colombia).
        Por cada Resolución encontrada en los archivos adjuntos, extrae con exactitud:
        - numero_resolucion (ej. "Resolución 001245 de 2024")
        - fecha_resolucion (ej. "15 de marzo de 2024")
        - subpartida_otorgada (código exacto de 10 dígitos XXXX.XX.XX.XX resuelto en el artículo "RESUELVE: Clasificar la mercancía...")
        - producto_resuelto (descripción técnica resumida de la mercancía clasificada)
        - criterio_rgi_vinculante (síntesis rigurosa de las Reglas Generales Interpretativas, Notas Legales y razones técnicas por las que la DIAN asignó esa subpartida y descartó otras)
        - palabras_clave (5 a 8 términos clave separados por coma)

        Devuelve EXCLUSIVAMENTE un objeto JSON válido:
        {
          "resoluciones_extraidas": [
            {
              "numero_resolucion": "...",
              "fecha_resolucion": "...",
              "subpartida_otorgada": "XXXX.XX.XX.XX",
              "producto_resuelto": "...",
              "criterio_rgi_vinculante": "...",
              "palabras_clave": "..."
            }
          ]
        }
        """

        txt_res, motor_usado = await generar_con_respaldo(client, partes_gemini, prompt_res, respaldo_ctx, temperature=0.0)
        extraidas = limpiar_json(txt_res).get("resoluciones_extraidas", [])

        filas_insertar = []
        for item in extraidas:
            if not isinstance(item, dict):
                continue
            cod = normalizar_subpartida_10(item.get("subpartida_otorgada", ""))
            digs = re.sub(r"\D", "", cod)
            filas_insertar.append({
                "numero_resolucion": item.get("numero_resolucion", "Resolución DIAN"),
                "fecha_resolucion": item.get("fecha_resolucion", ""),
                "capitulo": digs[:2] if len(digs) >= 2 else "00",
                "partida": f"{digs[:2]}.{digs[2:4]}" if len(digs) >= 4 else "",
                "subpartida_otorgada": cod,
                "producto_resuelto": item.get("producto_resuelto", ""),
                "criterio_rgi_vinculante": item.get("criterio_rgi_vinculante", ""),
                "palabras_clave": item.get("palabras_clave", "")
            })

        if not filas_insertar:
            return JSONResponse(status_code=400, content={"detail": "No se detectaron resoluciones válidas en el PDF."})

        async with httpx.AsyncClient(timeout=20.0) as http:
            r = await http.post(f"{SUPABASE_URL}/rest/v1/resoluciones_dian", headers=sb_headers(), json=filas_insertar)
            if r.status_code not in (200, 201):
                return JSONResponse(status_code=400, content={"detail": f"Error guardando en Supabase: {r.text}"})

        return {
            "mensaje": f"Se extrajeron y guardaron {len(filas_insertar)} Resoluciones Oficiales DIAN en Supabase.",
            "motor_ia": motor_usado,
            "resoluciones": filas_insertar
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Error procesando PDF de resolución: {str(e)}"})
    finally:
        limpiar_temporales(rutas_temp, archivos_remotos)
