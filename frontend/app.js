'use strict';

const API_URL = 'https://motor-arancel-dian.onrender.com';
const get = (id) => document.getElementById(id);
const fechaColombia = new Intl.DateTimeFormat('es-CO', { dateStyle: 'long', timeZone: 'America/Bogota' });
const fechaHistorial = new Intl.DateTimeFormat('es-CO', { dateStyle: 'short', timeZone: 'America/Bogota' });
const textoInterno = /\b(?:supabase|onrender|render|gemini|google\s+ai|genai|fastapi|uvicorn|localhost|api|endpoints?|traceback|json|stack\s+trace|arancel_dian|notas_legales|historial_agencia|verificado_en_bd_local|base(?:\s+de\s+datos)?\s+local|tabla\s+local|detalle\s+t[eé]cnico\s+del\s+servidor|cap[ií]tulo\s+(?:a[uú]n\s+)?no\s+(?:est[aá]|se\s+encuentra)\s+cargado)\b/iu;
let ultimoEstudio = null;

function textoDictamen(valor) {
  if (typeof valor !== 'string') return '';
  return valor.normalize('NFKC').replace(/[\u200B-\u200D\uFEFF]/gu, '')
    .split(/(?<=[.!?])\s+|[\r\n]+/u)
    .map((fragmento) => fragmento.trim())
    .filter((fragmento) => /[\p{L}\p{N}]/u.test(fragmento) && !textoInterno.test(fragmento))
    .join(' ');
}

function valorDictamen(id, valor, alternativo = 'No informado') {
  get(id).textContent = textoDictamen(valor) || alternativo;
}

function listaDictamen(id, valores) {
  const elementos = (Array.isArray(valores) ? valores : []).map(textoDictamen).filter(Boolean);
  get(id).replaceChildren(...elementos.map((texto) => {
    const item = document.createElement('li');
    item.textContent = texto;
    return item;
  }));
  return elementos.length;
}

function mostrarResultado({ datos, importador, origen, fecha }) {
  get('resFecha').textContent = fechaColombia.format(fecha);
  valorDictamen('resImportador', importador);
  valorDictamen('resOrigen', origen);
  valorDictamen('resSubpartida', datos.subpartida_10_digitos, 'Sin determinar');
  valorDictamen('resDescArancel', datos.descripcion_arancelaria, '');
  get('resValidacion').hidden = datos.verificado_en_bd_local === true;

  const semaforo = get('resSemaforo');
  const niveles = { VERDE: 'alta', AMARILLO: 'media', ROJO: 'baja' };
  const nivel = Object.hasOwn(niveles, datos.semaforo_certeza) ? niveles[datos.semaforo_certeza] : '';
  const porcentaje = Number(datos.porcentaje_confianza);
  const confianza = datos.porcentaje_confianza != null && Number.isFinite(porcentaje) && porcentaje >= 0 && porcentaje <= 100;
  semaforo.textContent = nivel ? `Confianza estimada: ${nivel}${confianza ? ` (${porcentaje} %)` : ''}` : '';
  semaforo.hidden = !nivel;

  valorDictamen('resQueEs', datos.perfil_merceologico?.que_es);
  valorDictamen('resComoHecho', datos.perfil_merceologico?.como_esta_hecho);
  valorDictamen('resParaQue', datos.perfil_merceologico?.para_que_sirve);
  get('resRGI').hidden = !listaDictamen('resRGI', datos.paso_a_paso_rgi);
  const descartados = Array.isArray(datos.codigos_descartados) ? datos.codigos_descartados : [];
  get('resDescartados').textContent = descartados.map(textoDictamen).filter(Boolean).join(' · ') || 'No informados';
  valorDictamen('resPrecedentes', datos.precedentes_aplicados);
  valorDictamen('resGravamen', datos.liquidacion_tributaria?.gravamen_arancelario);
  valorDictamen('resIVA', datos.liquidacion_tributaria?.iva);
  valorDictamen('resTLC', datos.liquidacion_tributaria?.preferencia_tlc);
  valorDictamen('resRegimen', datos.restricciones_y_vuce?.regimen);
  valorDictamen('resVUCE', datos.restricciones_y_vuce?.vistos_buenos);
  valorDictamen('resDescMinima', datos.restricciones_y_vuce?.plantilla_descripcion_minima);
  get('btnCopiar').hidden = !textoDictamen(datos.restricciones_y_vuce?.plantilla_descripcion_minima);
  get('bloqueAlertas').hidden = !listaDictamen('resAlertas', datos.alertas_y_preguntas_importador);

  get('mensajeAccion').textContent = '';
  get('mensajeCopia').textContent = '';
  const panel = get('panelResultado');
  panel.hidden = false;
  panel.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
}

function estadoServicio(estado) {
  const badge = get('estadoServidor');
  badge.dataset.state = estado;
  badge.textContent = estado === 'online' ? 'Servicio en línea' : 'Servicio no disponible';
}

async function verificarServidor() {
  try {
    const respuesta = await fetch(`${API_URL}/`);
    estadoServicio(respuesta.ok ? 'online' : 'offline');
  } catch {
    estadoServicio('offline');
  }
}

get('formClasificar').addEventListener('submit', async (evento) => {
  evento.preventDefault();
  const boton = get('btnClasificar');
  const descripcion = get('descripcion').value.trim();
  const error = get('errorClasificar');
  if (!descripcion) {
    error.textContent = 'Ingresa una descripción de la mercancía para continuar.';
    error.hidden = false;
    get('descripcion').focus();
    return;
  }

  const importador = get('cliente_nit').value.trim();
  const origen = get('pais_origen').value.trim();
  const archivo = get('archivo').files[0];
  const formulario = new FormData();
  formulario.append('descripcion', descripcion);
  formulario.append('cliente_nit', importador);
  formulario.append('pais_origen', origen || 'No especificado');
  if (archivo) formulario.append('archivo', archivo);
  boton.disabled = true;
  error.hidden = true;
  get('mensajeCarga').hidden = false;

  try {
    const respuesta = await fetch(`${API_URL}/clasificar`, { method: 'POST', body: formulario });
    if (!respuesta.ok) throw new Error();
    const datos = await respuesta.json();
    if (!datos || typeof datos !== 'object' || Array.isArray(datos)) throw new Error();
    const estudio = { datos, importador, origen, descripcion, fecha: new Date() };
    mostrarResultado(estudio);
    ultimoEstudio = estudio;
    estadoServicio('online');
  } catch {
    error.textContent = 'No se pudo completar la clasificación. Revisa los datos y vuelve a intentarlo.';
    error.hidden = false;
  } finally {
    boton.disabled = false;
    get('mensajeCarga').hidden = true;
  }
});

get('btnDescargar').addEventListener('click', async () => {
  if (!ultimoEstudio) return;
  const logo = document.querySelector('.report-brand img');
  await logo.decode().catch(() => {});
  const titulo = document.title;
  document.title = 'Dictamen técnico de clasificación arancelaria - Cextac Business Group';
  try {
    window.print();
  } finally {
    document.title = titulo;
  }
});

get('btnCopiar').addEventListener('click', async () => {
  const estado = get('mensajeCopia');
  try {
    await navigator.clipboard.writeText(get('resDescMinima').textContent);
    estado.textContent = 'Descripción copiada.';
  } catch {
    estado.textContent = 'No se pudo copiar automáticamente. Selecciona el texto para copiarlo.';
  }
});

get('btnGuardarHistorial').addEventListener('click', async () => {
  if (!ultimoEstudio) return;
  const estudio = ultimoEstudio;
  const { datos, importador, descripcion } = estudio;
  const boton = get('btnGuardarHistorial');
  const estado = get('mensajeAccion');
  const registro = {
    cliente_nit: importador || 'Cliente General',
    nombre_mercancia: datos.perfil_merceologico?.nombre_tecnico || descripcion.slice(0, 120),
    subpartida_10_digitos: datos.subpartida_10_digitos,
    certeza: datos.semaforo_certeza,
    perfil_merceologico: datos.perfil_merceologico || {},
    sustento_rgi: (datos.paso_a_paso_rgi || []).join('\n'),
    liquidacion_y_vuce: { tributos: datos.liquidacion_tributaria, vuce: datos.restricciones_y_vuce }
  };
  boton.disabled = true;
  estado.textContent = 'Guardando estudio…';
  try {
    const respuesta = await fetch(`${API_URL}/historial`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(registro)
    });
    if (!respuesta.ok) throw new Error();
    if (ultimoEstudio === estudio) estado.textContent = 'Clasificación guardada en el historial.';
    cargarHistorial();
  } catch {
    if (ultimoEstudio === estudio) estado.textContent = 'No se pudo guardar la clasificación. Vuelve a intentarlo.';
  } finally {
    boton.disabled = false;
  }
});

async function cargarHistorial() {
  const contenedor = get('tablaHistorial');
  const boton = get('btnActualizar');
  boton.disabled = true;
  contenedor.textContent = 'Cargando historial…';
  try {
    const respuesta = await fetch(`${API_URL}/historial`);
    if (!respuesta.ok) throw new Error();
    const filas = await respuesta.json();
    if (!Array.isArray(filas)) throw new Error();
    if (!filas.length) {
      contenedor.textContent = 'Aún no hay estudios guardados.';
      return;
    }

    const tabla = document.createElement('table');
    const encabezado = tabla.createTHead().insertRow();
    for (const titulo of ['Fecha', 'Importador / NIT', 'Mercancía', 'Subpartida', 'Certeza']) {
      const celda = encabezado.appendChild(document.createElement('th'));
      celda.scope = 'col';
      celda.textContent = titulo;
    }
    const cuerpo = tabla.createTBody();
    for (const fila of filas) {
      const fecha = new Date(fila.fecha_registro);
      const valores = [fila.fecha_registro && Number.isFinite(fecha.valueOf()) ? fechaHistorial.format(fecha) : null,
        fila.cliente_nit, fila.nombre_mercancia, fila.subpartida_10_digitos, fila.certeza];
      const renglon = cuerpo.insertRow();
      for (const valor of valores) renglon.insertCell().textContent = valor ?? '—';
    }
    contenedor.replaceChildren(tabla);
  } catch {
    contenedor.textContent = 'No se pudo consultar el historial. Pulsa Actualizar para reintentar.';
  } finally {
    boton.disabled = false;
  }
}

get('btnActualizar').addEventListener('click', cargarHistorial);
verificarServidor();
cargarHistorial();
