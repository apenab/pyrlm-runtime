# Nota de seguridad: cómo ejecuta RLM el código generado por el modelo (backend Monty)

## El planteamiento

En un RLM, el modelo de lenguaje **escribe código Python y ese código se
ejecuta**. Esa frase es la que dispara una revisión de seguridad. La pregunta
correcta no es "¿se ejecuta código?" (sí), sino **"¿dónde se ejecuta y qué puede
hacer?"**.

Con el backend Monty, el código no confiable del modelo corre en un intérprete
aislado en Rust con capacidades casi nulas, y su única salida al exterior es una
lista explícita de funciones que nosotros controlamos.

## Hay que distinguir dos cosas

1. **El código que escribe el LLM** — la entrada **no confiable**. Es arbitrario.
2. **Las "funciones al vuelo"** (`ask`, `llm_query`, `ctx.find(...)`, …) — **código
   nuestro, auditado**, definido en `rlm.py`. El modelo **no** las escribe; solo
   puede *invocarlas por nombre*.

La confusión típica es pensar que el modelo "crea funciones que se ejecutan con
permisos totales". No es así. El modelo solo puede **llamar** a una lista cerrada
de funciones que registramos previamente.

## Dónde se ejecuta el código del modelo: NO es `exec()` de Python

Con `repl_backend="monty"`, el código del LLM **nunca llega al intérprete de
Python del proceso anfitrión**. Se ejecuta dentro de
[pydantic-monty](https://github.com/pydantic/pydantic-monty), un intérprete de un
subconjunto de Python **escrito en Rust** y diseñado como sandbox. En cada paso
se crea una instancia nueva de Monty (`MontyREPL._run_monty`, `env_monty.py`):

```python
monty = Monty(code, inputs=..., external_functions=ext_fn_names)
monty.run(external_functions=dict(self._external_fns), limits=..., ...)
```

## Qué NO puede hacer el código del modelo (el argumento central)

El código del modelo, corriendo en Monty:

- **Casi no puede importar módulos.** `socket`, `subprocess`, `re`, `json` y el
  resto de la biblioteca estándar no existen (`ModuleNotFoundError`). Monty sí
  acepta `import sys`, `os`, `typing`, `asyncio` y `pathlib` (comprobado con
  pydantic-monty 0.0.7), pero sin acceso al sistema: `os.getenv`, `os.environ`,
  `Path.read_text`, `Path.write_text` y `Path.exists` lanzan
  `NotImplementedError`, porque Monty solo las ejecuta a través del callback
  `os=` de `Monty.run` y `MontyREPL` no lo pasa. `os.system`, `os.listdir` y
  `sys.argv` no existen. `tests/test_monty_prompt.py` comprueba cada caso.
- **Sin acceso al sistema de ficheros** — no puede abrir, leer ni escribir
  archivos.
- **Sin acceso a red** — no puede abrir sockets ni hacer peticiones.
- **No puede ejecutar comandos del sistema** ni lanzar procesos.
- **No puede acceder a la memoria ni a las variables del proceso anfitrión.**
  Monty es un intérprete separado: el código solo ve los *inputs* que le pasamos
  explícitamente y las funciones externas que registramos.
- **No es Python real**, así que los trucos clásicos de fuga de sandbox de Python
  (`__builtins__`, `().__class__.__mro__`, `eval`, …) no aplican: ese modelo de
  objetos no existe en Monty.

## La única puerta hacia el exterior: la allowlist de funciones externas

El código del modelo solo puede salir del sandbox de **una** forma: llamando a una
función que **nosotros hayamos registrado explícitamente** como función externa.
Monty solo conoce los nombres que le pasamos en `external_functions`
(`MontyREPL._run_monty`). Una función que no esté en esa lista **no existe**
para el modelo.

Mecanismo de registro: `MontyREPL.set()` guarda cada callable en
`self._external_fns`. Un objeto que no es un dato plano, como `Context`, entra como
input (para leer `ctx.text`) y cada método público suyo se registra como
`ctx__<método>` (`MontyREPL._register_object`). Un reescritor de AST traduce
`ctx.find(...)` en `ctx__find(...)` antes de ejecutar. El modelo escribe Python
idiomático, pero por debajo solo puede llamar a funciones de la lista.

Esas funciones sí son código Python real que corre en el proceso anfitrión. Esta es
la lista completa que registra `RLM.run()`, sacada del código.
`tests/test_security_monty_allowlist.py` falla si el código y estas tablas dejan de
coincidir.

**Siempre registradas** (`RLM.run()`, con cualquier configuración):

<!-- allowlist:always -->
| Función | Qué hace en el anfitrión |
|---|---|
| `peek`, `tail`, `lenP` | Leen `P`, el texto del contexto ya cargado en memoria. |
| `ctx__slice`, `ctx__find`, `ctx__chunk`, `ctx__page`, `ctx__chunk_documents`, `ctx__get_document`, `ctx__num_documents`, `ctx__document_lengths`, `ctx__len_chars`, `ctx__metadata` | Métodos de `Context`: leen o trocean texto en memoria. `ctx.find(..., regex=True)` ejecuta `re` del anfitrión sobre ese texto. |
| `ctx__from_text`, `ctx__from_documents` | Constructores de `Context`: crean un objeto en memoria a partir de texto que ya tiene el sandbox. |
| `llm_query`, `llm_query_batch`, `llm_batch`, `llm_query_json`, `llm_batch_json`, `llm_query_records`, `llm_batch_records`, `ask`, `ask_chunk`, `ask_chunked`, `ask_chunks`, `ask_chunks_first` | Subcalls: una llamada al proveedor del LLM por el adapter configurado, contada por `Policy`. Con `recursive_subcalls=True` cada subcall ejecuta un RLM hijo en el mismo proceso, con su propio sandbox Monty y los mismos límites. |
| `_parse_jsonish_response`, `pick_first_answer`, `extract_after` | Procesan texto que ya tiene el sandbox. Sin E/S. |
| `SHOW_VARS` | Lista las variables del propio sandbox. |
<!-- /allowlist -->

**Con `retriever` configurado** (`RLM(retriever=...)`): las doce funciones de
recuperación. Leen del índice que configuró el anfitrión. El modelo elige la
consulta, los filtros y los `doc_id`, pero no el índice, el cliente ni las
credenciales. Las claves de `filters` son nombres de campo arbitrarios (H3 del
RFC-0001): quien publique el RLM debe acotar qué campos acepta.

<!-- allowlist:retriever -->
| Función | Qué hace en el anfitrión |
|---|---|
| `es_search`, `es_vector_search`, `es_hybrid_search`, `es_hybrid_doc_search`, `es_hybrid_search_in_doc` | Búsqueda léxica, vectorial o híbrida en el índice. |
| `es_get`, `es_get_text`, `es_get_pages`, `es_get_pages_text` | Leen un documento o un rango de páginas por id. |
| `es_find_pages`, `es_find_pages_text` | Buscan patrones (texto o regex del anfitrión) dentro de las páginas de un documento lógico. |
| `es_list_logical_doc_ids` | Lista ids de documentos lógicos del índice. |
<!-- /allowlist -->

**Registradas por el consumidor.** `repl_extensions` y `doc_tools` añaden las
funciones que devuelva quien construye el `RLM` (por ejemplo, las seis de
`create_doc_tools`). Entran en la allowlist con el mismo mecanismo y se revisan
como código propio del consumidor.

Además de funciones, el sandbox recibe como inputs `P` (texto), `ctx` (el
`Context`) y, con `compaction=True`, `history` (lista de turnos). Son datos: no dan
acceso a nada fuera del sandbox.

## Límites de recursos (anti-DoS)

Cada ejecución en Monty se corre con límites duros aplicados por el runtime de
Rust (`MontyLimits`, `env_monty.py`):

| Límite | Valor por defecto |
|---|---|
| Tiempo de ejecución (`max_duration_secs`) | 5 s |
| Memoria (`max_memory`) | 128 MB |
| Asignaciones (`max_allocations`) | 1.000.000 |
| Profundidad de recursión (`max_recursion_depth`) | 100 |

Esto acota el coste de un bucle infinito o de una bomba de memoria escrita por el
modelo: la ejecución se aborta al superar el límite.

`RLM(monty_limits=MontyLimits(...))` cambia estos valores para todas las celdas del
run, sub-RLMs recursivos incluidos. El tiempo es de **reloj** e incluye el tiempo
dentro de las funciones externas (`llm_query`, `es_*`): una celda que espera al LLM
consume su límite sin gastar CPU. Subir el límite para permitir subcalls largos
también permite ese tiempo de CPU por celda; lo acota el timeout del run de quien
lo publique.

## Frontera de confianza

```
┌─ Entrada NO confiable ─────────────────────────────┐
│  Código generado por el LLM                         │
│        │ se ejecuta dentro de ↓                     │
│  ┌─ Sandbox Monty (intérprete Rust) ─────────────┐  │
│  │  imports sin SO · sin FS · sin red · sin shell │  │
│  │  sin acceso a la memoria del proceso anfitrión │  │
│  │  límites de CPU/memoria/recursión              │  │
│  │       │ única salida ↓                         │  │
│  │  external_functions  (ALLOWLIST cerrada,       │  │
│  │  código nuestro auditado: ask/llm_query,       │  │
│  │  métodos de Context, es_* con retriever)       │  │
│  └────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────┘
```

**Mensaje para seguridad:** el código no confiable (el del LLM) nunca se ejecuta
como Python en nuestro proceso; corre en un intérprete Rust aislado sin sistema
de ficheros, sin red, sin módulos con acceso al sistema y sin shell. Lo único
que toca el mundo exterior es una lista explícita y auditable de funciones que
nosotros decidimos exponer, y cuyo alcance hoy es: llamar al propio LLM, leer
texto ya cargado en memoria y, con `retriever`, leer del índice configurado. La
vía de control de seguridad, por tanto, es **revisar y restringir esa
allowlist** — no "confiar en lo que escriba el modelo".

