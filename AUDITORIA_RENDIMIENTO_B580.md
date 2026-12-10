# Auditoría de rendimiento — capa de traducción Xbox Series X → PC (D3D12)

**Alcance:** solo lectura del repo (`crates/*`, `apps/victory`). No se modificó ningún archivo de código; este documento es el único archivo creado.
**Convención:** *VERIFICADO* = visto en el código (ruta:línea). `[SUPOSICIÓN]` = inferencia no comprobada en el código. Los números de línea corresponden al árbol actual (incluye los cambios locales G5-1…G5-3); los de `lower.rs` posteriores a la línea ~7200 pueden diferir ±10 líneas.
**Origen de las cifras de runtime:** provienen de los logs `foxhound-*.log` que ya existían en el equipo y de la telemetría que el usuario aportó (GPA); aquí no se ejecutó el juego.

---

## 1. Arquitectura general

### 1.1 Mapa de módulos

| Crate | Papel | Estado de verificación |
|---|---|---|
| `crates/victory-shader` | Traduce **ISA nativa GFX10 (RDNA2)** guardada dentro de la parte `DXIL` del contenedor de la consola → **DXIL SM 6.6** emitido directamente (no usa DXC en runtime). | VERIFICADO (`native.rs:1-40`, `emit/mod.rs:1-30`) |
| `crates/victory-gpu` | Host D3D12: intercepta `ID3D12CommandQueue/CommandList/Device` del título (`queue.rs`, `list.rs`, `draw.rs`, `resource.rs`, `texture.rs`, `descriptor.rs`), memoria (`shadow.rs`, `pool.rs`, `inplace.rs`), PSOs (`pipeline/`), indirectos (`indirect*.rs`), envío (`host.rs`). | VERIFICADO |
| `crates/victory-formats` | Layouts tileados de textura (algoritmo de AMD addrlib: gfx10addrlib) y copias tile↔lineal; `bcpack.rs`. | VERIFICADO (`texture.rs:3-13`) |
| `crates/victory-hle`, `victory-loader`, `victory-pe`, `victory-core`, `victory-game`, `victory-pipeline` | Carga del PE y HLE del SO/servicios de la consola. | **[SUPOSICIÓN]** por nombre; no se leyeron para esta auditoría |
| `apps/victory` | Ejecutable; exporta símbolos del Agility SDK (`agility.rs`). | VERIFICADO |

### 1.2 Flujo de un frame (VERIFICADO salvo lo marcado)

1. El título llama `ExecuteCommandLists` → `queue.rs:593 execute()`; con `behind::on()` va a `behind::submit` (`queue.rs:607-610`) o `submit_cut` (`queue.rs:611`). *[SUPOSICIÓN: el detalle de `queue/behind.rs` no se releyó.]*
2. El host prepara la submission: refrescos de copias de memoria del título (`shadow.rs`), `card_take` / hash+compare en GPU (`host.rs` ~5700-6300), pasos diferidos y preludios de texturas (`host.rs:9980 prelude_uploads`).
3. Envío real: `host.rs:7151-7185` — `ExecuteCommandLists` (por tramos) + `Signal(fence)` en la cola elegida.
4. Un hilo "relay" recupera (`fetch`) lo que los shaders escribieron en copias VRAM y lo funde en la memoria del título (`host.rs` ~6780-6850; log `copying back`).
5. `Present`: título → `queue.rs:929 present` → `host.rs:12372 present` → `swap_chain.Present(0, ALLOW_TEARING | 0)` en `host.rs:12708`.

### 1.3 Agility SDK / barreras / Shader Model

- **Agility SDK:** `apps/victory/src/agility.rs:28` exporta `D3D12SDKVersion = 614` (carga `D3D12Core.dll` de la carpeta si existe).
- **Dispositivo:** `D3D12CreateDevice(..., D3D_FEATURE_LEVEL_12_0)` — `host.rs:1168`.
- **Shader Model objetivo:** 6.6 (`emit/mod.rs:2`; el host lo exige en `host.rs:13375-13387`; root signature con `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` en `host.rs:13400`).
- **Barreras:** el host usa **barreras legacy** (`ResourceBarrier`) en todo el camino caliente. El **Enhanced Barriers** del título se *decodifica* (`list.rs:2290-2600`) y solo hay un uso de `Barrier()` enhanced en el host: `host/place.rs:150-163` (si `OPTIONS12.EnhancedBarriersSupported`).

```rust
// crates/victory-gpu/src/host/place.rs:150-163
if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
    let all = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    }];
    list.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_GLOBAL, NumBarriers: 1, .. }]);
    return;
}
```

---

## 2. Barreras y sincronización

### 2.1 Traducción de barreras del título (`list.rs`)

```rust
// crates/victory-gpu/src/list.rs:856-864  (barrera UAV global, pResource = NULL)
const UAV_BARRIER: Barrier = Barrier { kind: 2, flags: 0, first: std::ptr::null(), second: 0, last: 0 };

// list.rs ~884-895 (dentro de `extern "system" fn barrier`)
// "Buffers have host copies, not resources the barrier can name:
//  a barrier on one waits for every shader write before it"
if barriers.iter().any(|b| b.kind != 1 && !b.first.is_null()
        && crate::resource::buffer_bytes(b.first).is_some()) {
    if !targeted_barriers() || list.take_uav_dirty() {
        host.push(UAV_BARRIER);                 // global UAV
        note_barrier_stat(BSTAT_LEGACY_GLOBAL);
    } else { note_barrier_stat(BSTAT_COALESCED); }
}
```

- **VERIFICADO:** sí se emiten barreras UAV globales (`pResource = NULL`): `list.rs:858` (constante), `list.rs:~888` (barrera de buffers), `list.rs:1708-1717 / 2515-2593` (grupos enhanced → global), `host/place.rs:176-185`, `indirect.rs:~642` (fallback `uav_barrier()`), `host.rs:455` y `host/card_steps.rs:823`.
- **Mitigación existente:** "targeted barriers" activadas por defecto (`list.rs:2285-2287`, escape `VICTORY_TARGETED_BARRIERS=0`): solo emite global si hubo escritura UAV desde la última (`uav_dirty`, `host.rs:8768-8773`). El log `list.rs:2387` de la corrida Release limpia (`foxhound-20261207-210636`) mostró **0.0 globales/frame, ~78 targeted_tex, ~133 targeted_buf, ~490 skipped_non_uav, 0 coalesced**.
- **Clasificación de barreras enhanced del título** (`list.rs:2433-2500`): un `AccessBefore == COMMON` se trata como UAV (conservador) y fuerza barrera:

```rust
// list.rs:2438-2440
const ACCESS_COMMON: u32 = 0;
const ACCESS_UAV: u32 = 0x80;
let is_uav_before = |access: u32| access == ACCESS_COMMON || (access & ACCESS_UAV) != 0;
```

### 2.2 `SYNC_ALL`, `COMMON`, `GENERIC_READ` por defecto

- `D3D12_BARRIER_SYNC_ALL` + `ACCESS_COMMON`: solo en `place.rs:152-155` (ver §1.3). *No se trazó el llamador exacto.*
- `COMMON` como estado de reposo: `uav_buffer` crea en `COMMON` (`host.rs:13202`); los scratch de indirect vuelven a `COMMON` al cerrar la lista (`host.rs:~9808-9844 batches_common / indirect_common`, una barrera por lista); `shared_buffer` "empieza en COMMON" (`host.rs:13019`).
- `GENERIC_READ`: solo para buffers `UPLOAD` (`gpu.rs:131`, `host.rs:11657`), requisito de D3D12.

### 2.3 Agrupación

- **Agrupadas:** el handler del título emite **un** `ResourceBarrier(host_slice)` por llamada del título (`list.rs:~908`); el envío de copias→SRV de `card_hash` junta todas en una llamada (`host.rs:5844-5846`). Desde G5-3 se deduplican barreras idénticas dentro de esa llamada (`list.rs:~896-912`).
- **Una por una (VERIFICADO):** transiciones de texturas por recurso (`host.rs:8879 settle`: `ResourceBarrier(&[barrier])`), `batches_common/indirect_common` (`host.rs:9843`), `host.rs:2301/2320/2339`, y las del prelude (`host.rs:9180-9272` acumulan en `Vec` → 1 llamada por grupo).

```rust
// host.rs:8872-8880 (settle): una barrera de transición por recurso
if let Some(before) = before {
    let barrier = transition(&copy.texture, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(wanted as i32));
    unsafe { self.list.ResourceBarrier(&[barrier]) };
}
```

### 2.4 Split barriers

**No se emiten.** El inicio de un split barrier del título se descarta y el final se trata como transición completa:

```rust
// list.rs:805-809
// A split barrier's first half: its second half transitions.
const BEGIN_ONLY: u32 = 1;
if b.flags & BEGIN_ONLY != 0 { return None; }
```

### 2.5 Estimación por frame y contadores existentes

- Por lectura: cada `indirect_clamp` (≈154/frame en la escena medida) emite 1-2 `ResourceBarrier` previos (UAV por fuente + transición a UAV) y 1 posterior (a `INDIRECT_ARGUMENT`) — `indirect/batch.rs:268-320`. Mucho de lo anterior ya se redujo en G5-3 (no se midió en esta auditoría).
- Medición aportada por el usuario (modo diag): **~2,334 `TransitionBarrier`/frame y ~72 cambios Compute↔Graphics**. El contador de diagnóstico es `copystat.rs:1461-1466` (`note_transition()` en `host.rs:13311`, solo con `feature = "diagnostics"`).
- Contador siempre activo: `list.rs:2343-2390` (log "UAV barriers/frame").

---

## 3. Memoria y heaps

### 3.1 Cómo se traduce la memoria unificada

La consola da una memoria única; el host mantiene **copias de memoria del título** (`Shadow`, `shadow.rs`) que la GPU PC lee/escribe, y sincroniza los cambios de CPU (vigilados con `write watch`, módulo `watch`) hacia/desde esas copias. Textos: `shadow.rs:239-263` (diseño "dos lados": lado CPU en memoria del PC + lado GPU en VRAM) y `texture.rs:1-16` (texturas que el título escribe: detile en CPU a un buffer *staging* y copia a la textura).

### 3.2 Tipos de heap usados

| Heap | Dónde (VERIFICADO) | Para qué |
|---|---|---|
| `UPLOAD` | `host.rs:11628 upload_buffer`; `host.rs:3153` (list uploads); `pool.rs:593` (staging de texturas); `texture.rs:2401` | Subidas de lista, *staging* de texturas, tablas de jobs/indirect |
| `CUSTOM` L0 `WRITE_BACK` | `host.rs:13020-13039 shared_buffer` | **Copia host de buffers del título que los shaders también escriben** (no caben en UPLOAD) → la GPU los lee/escribe **por PCIe** |
| `CUSTOM` L0 `NOT_AVAILABLE` | `pool.rs:916-928 texture_pc`; `resource.rs:3110-3117 (IN_PC)` | Texturas que el título rellena y solo se leen; cuando la VRAM no alcanza |
| `DEFAULT` | `host.rs:13174 uav_buffer`; `pool.rs:868/885/1279`; `resource.rs:488 (twins de depth)` | Lado-GPU de copias (`shadow.rs:6311 card_for`), texturas host, scratch de indirect |
| `GPU_UPLOAD` (ReBAR) | `host.rs:13092 mapped_card_memory`, `13115 mapped_card_buffer`; `shadow.rs:2895 wc_mapped_for`, `shadow.rs:662 window_mapped_for` | Copias en VRAM mapeables por CPU (buffers WC, ventanas, y desde G5-3 la tabla `jobs` de `card_compare`) |
| `READBACK` | `host.rs:~11598 (read-back buffer)`, `host.rs:8460` (timestamps) | Lectura de resultados / diag |

### 3.3 Recursos que la GPU lee cada frame y viven en memoria del sistema (PRIORITARIO)

1. **Copias de buffers del título por debajo del umbral de "card buffers"** se crean con `shared_buffer` → `CUSTOM L0 WRITE_BACK`:

```rust
// host.rs:13034-13039
let heap = D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_CUSTOM,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
    ..Default::default()
};
// shadow.rs:6307   let (buffer, data) = host()?.shared_buffer(size)?;   (lado GPU solo si card_for(size) falla/umbral)
```

   El umbral viene de `card_limits` (`shadow.rs:269-290`): para ≤12 GiB de presupuesto, mínimo 16 MiB (configurable: el usuario usa `VICTORY_CARD_BUFFERS_MIN_KB=64`) y tope 512–2048 MiB. El propio comentario documenta el síntoma: *"its shaders read over the bus: … 42, 32, 27 ms … 97% busy at 3 fps"* (`shadow.rs:274-281`).
2. **Ventanas de memoria del título (`LOOSE`, `loose()` `shadow.rs:6665-6770`)**: caen en L0 cuando se agota `window_card_most` o el guardia `WINDOW_HEADROOM = 1_200 MiB` (`shadow.rs:616-640`). Log medido: **L0 ≈ 18-19 % de los accesos de ventanas (87-99 k hits/s), 80 % en 31-59 ventanas (124-236 MB)** (`shadow L0/L1 window hits`, `foxhound-20261207-221224/-223014`).
3. **Texturas en bloques PC (`texture_pc`)** cuando la VRAM está llena (`pool.rs:912-928`, referencia a "frame rate fell from 27 to 10" en `pool.rs:905-906`).
4. **Scratch de `UPLOAD`**: tabla `jobs` de `CARD_COMPARE_BATCH` estaba en UPLOAD (`host.rs:5631`); movida a ReBAR en G5-3.

### 3.4 Placed resources, aliasing, residencia

- Placed: `pool.rs:1002-1017` (heaps `DEFAULT`/`CUSTOM` en bloques + `CreatePlacedResource`), `inplace.rs:268` (buffers `ALLOW_CROSS_ADAPTER` sobre memoria del título), `texture.rs:2918`, `indirect.rs:1400/1648/2128`.
- Aliasing: barrera de aliasing `place.rs:166-175` (fallback legacy).
- Residencia: `CREATE_NOT_RESIDENT` + `MakeResident` esperado (`host.rs:252-254, 353-360`, `wait_resident`), cola propia para "mapear" memoria nueva (`host.rs:256-330`, cola **COPY**), `QueryVideoMemoryInfo` LOCAL/NON_LOCAL (`host.rs:12979-12995, 13002`), `residency.rs` (`pressured()`, `headroom()`, `allow_staging_growth()`). **`Evict`: No encontrado** (solo `MakeResident`/`EnqueueMakeResident`, `indirect.rs:2096-2103`).

### 3.5 Escrituras de CPU que consume la GPU

Cambios de CPU se detectan con *write watch* y se envían como rangos: `CopyBufferRegion(card, staging)` (`host.rs:5823-5826`); uploads de lista con pool de buffers reutilizables (`host.rs:3125-3170`, `LIST_UPLOAD_POOL`); texturas via staging UPLOAD detilado en CPU (`texture.rs:1-16`). Log medido: **~24.6 MB/frame subidos en ~6,678 rangos** (`host copies in the card's memory`).

---

## 4. Creación de recursos y flags

- **Texturas del título → host (`resource.rs:3042-3125 host_texture_as`)**: se enmascaran los flags del título (`PC_FLAGS = 0xf`: RT, DS, UAV, DENY_SRV); el UAV **solo se mantiene si el título lo pidió**.

```rust
// resource.rs:3060-3080
const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
let mut d = *desc;  d.layout = 0;  d.alignment = 0;  d.flags &= PC_FLAGS;
// PC refuses depth targets that are also unordered-access ... shaders write a colour twin instead
if d.flags & DEPTH != 0 { d.flags &= !UNORDERED; }
```

- **Typeless:** formatos de depth → typeless (`resource.rs:3086-3091`); sRGB+UAV → familia typeless (`resource.rs:3092-3096`).
- **`ALLOW_SIMULTANEOUS_ACCESS`: No encontrado.** Solo `ALLOW_CROSS_ADAPTER` en `inplace.rs:266`.
- **`ALLOW_UNORDERED_ACCESS` en buffers:** todos los buffers host (`shared_buffer`, `uav_buffer`, `mapped_card_buffer`) lo llevan (`host.rs:13051, 13137, 13192`). [SUPOSICIÓN] En buffers no hay compresión de superficie, por lo que el impacto es nulo; en texturas con UAV (twins de depth `resource.rs:486`, targets con UAV) **[SUPOSICIÓN]** puede deshabilitar compresión de color en Xe2.
- **Twins de depth:** cada depth con UAV de la consola crea una textura `DEFAULT` `ALLOW_UNORDERED_ACCESS` + copias (`resource.rs:~460-589`); medido ≈ 5.0 + 4.0 copias/frame y 44 twins vivos (log `depth twins`).
- **Tiling / swizzle de la consola:** se **decodifica en CPU** (algoritmo gfx10 addrlib, `victory-formats/src/texture.rs:3-13`; `texture.rs:1-16` del host: "un cambio detila toda la textura"). Compresión (HTILE/CMASK/FMASK/DCC): **no soportada**, está documentado como *shortcut*: `victory-formats/src/texture.rs:945` ("no compression metadata planes"). Decodificación en GPU en runtime: no encontrada para texturas (sí compute propio para hash/compare de buffers).

---

## 5. Traducción de shaders

- **Origen → destino:** ISA nativa GFX10 (almacenada en la parte `DXIL`, formato `XBCH/FSSM`, `native.rs:1-40`) → DXIL SM 6.6 emitido por el propio crate (`emit/bitcode.rs`, `emit/lower.rs`), validado con `dxil.dll` (`emit/validator.rs`). **DXC solo se usa en tests** (`diff_tests.rs:5,678`).
- **Flags de optimización:** `VICTORY_SHADER_OPT` (bits `bitcode::opt`, `emit/mod.rs:290-305, 491-501`); por defecto `opt::DEFAULT`; `WIDE` (cargas de 4 dwords) probado y rechazado (+2.5-3.3 ms, sesión previa).
- **Wave size (VERIFICADO):**

```rust
// lower.rs:3029-3048
if self.s.wave_size.is_none() && self.s.threads.is_some() && self.s.mesh.is_none()
    && host_min_wave() > 0 && host_min_wave() < 32 && host_max_wave() >= 32 && super::force_wave32()
    && ((if super::wave16_free() { self.s.m.has_wave_size_dependent_ops() } else { self.s.flags & flags::WAVE_OPS != 0 })
        || self.halves.is_some() || self.exchange.is_some() || self.split_lds
        || (self.s.lds_dwords > 0 && (self.intel_lds_conservative || !self.intel_lds_fenced.is_empty())))
{ self.s.wave_size = Some(32); }
```
  Comentario del propio código (`lower.rs:3020-3028`): sin `WaveSize` IGC elige SIMD16; se fuerza `WaveSize(32)` solo si hay ops de wave/LDS wave-split; el resto queda libre ("Xe2 can pick optimal SIMD16"). Host reporta `WaveLaneCountMin/Max` (`host.rs:1237-1250`). Wave64 de consola en host de 32: se retranslada por mitades (`lower.rs:1975-2030`). LDS host: `HOST_LDS_DWORDS = 8192` (`lower.rs:1352`).
- **Intrínsecos `Wave*`:** `waveActiveOp/waveActiveBit` y `WaveReadLaneFirst` emitidos (`lower.rs:2597-2677`). `[SUPOSICIÓN]` Shaders con wave ops/LDS fuerzan SIMD32 en Xe2 y pueden bajar ocupación frente a SIMD16.
- **Tamaño de threadgroup:** se conserva el de la consola (`emit/mod.rs:3`); `dispatch_groups` en `draw.rs:5790`. **Distribución de tamaños más comunes: No encontrada estáticamente**; la mide `copystat.rs:1405-1426` (log "by dispatch size") — en la escena medida ≈ 2,592 dispatches ≤16 grupos = 19.43 ms.
- **Tipos de 16 bits:** **No se usa `min16float` ni `-enable-16bit-types` en la traducción**; los f16 de la consola se decodifican/ensanchan a f32 (`lower.rs:198-262`, `legacyF16ToF32`); `-enable-16bit-types` solo aparece en tests (`diff_tests.rs:678`). [SUPOSICIÓN] se pierde el ancho de banda/ALU de FP16 packed.
- **Precompilación y caché:** `ID3D12PipelineLibrary` (`pipeline/library.rs:515`, `pipeline/host.rs:652,841 Load*Pipeline`); caché de traducciones DXIL en disco indexada por `translation_fingerprint()` (`emit/mod.rs:466-489`, `shader_cache.rs`); "libro" de pipelines conocidos para precompilar (`pipeline/known.rs:1-19`, `VICTORY_PIPELINE_BOOK`).

---

## 6. Dibujado, dispatches y ExecuteIndirect

- **Command signatures:** una sola signature por `(kind, stride)` con **un único argumento** (draw / indexed / dispatch / mesh) y **sin root arguments** — no cambian root constants ni VB por draw:

```rust
// draw.rs:5840-5849
let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32), ..Default::default() };
let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: 1, pArgumentDescs: &argument, NodeMask: 0 };
// CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, ...)   // draw.rs:5853
```
- **Clamp de argumentos:** antes de cada ExecuteIndirect los argumentos del título se *acotan* con un compute propio (`indirect.rs:596-630 open_batch`, `indirect/batch.rs:268-320`), en lotes (`draw.rs:5387-5422 batched`). Cada lote = 1 dispatch + barreras. ≈154 lotes/frame (log).
- **Efecto de ExecuteIndirect:** cada `ExecuteIndirect` ejecuta **1 comando** (`draw.rs:5712`); los rebinds entre ellos cambian la tabla de descriptores (medido: 100 % cambios de tabla, `indirect/merge.rs` descartado en la sesión previa).
- **Dispatches pequeños:** abundantes (ver §5). Origen: dispatches del título pasados 1:1 (`draw.rs:3952 note_op("dispatch XxYxZ")`).
- **Mesh/Amplification:** `draw.rs:4557-4585 dispatch_mesh` usa `DispatchMesh(x.min(65535), 1, 1)` vía `ID3D12GraphicsCommandList6`. Shaders de amplificación **no se encontraron** como ruta propia en `victory-gpu/src` (`known.rs:38` solo lista el stage por nombre).

---

## 7. Colas y fences

| Cola | Creación (VERIFICADO) | Uso |
|---|---|---|
| **DIRECT** | `host.rs:1257-1263` (opcionalmente vía proxy de Streamline) | Todo el trabajo del título y del host (`two_queues.rs:197-209`: con `real()` solo `force_compute` va a COMPUTE; por defecto todo a DIRECT) |
| **COMPUTE** | `host.rs:1265-1268` (se crea siempre) | Solo con `VICTORY_ASYNC_QUEUE=1` (apagado por defecto; rechazado en driver 9175 por `DXGI_ERROR_DEVICE_HUNG`) |
| **COPY** | `host.rs:6317` (prioridad HIGH, `VICTORY_RELAY_COPY=1`) y `host.rs:308` (cola auxiliar para forzar el mapeo de memoria nueva) | Fetch de piezas modificadas hacia memoria del PC / mapeo de memoria |

- **Async compute de la consola:** se modela con `two_queues.rs` (plan/`real()`); en la práctica serializado en DIRECT.
- **Esperas entre colas (VERIFICADO):** `Wait(other_fence)` y listas de *handoff* — `host.rs:7159-7184` (`handoff_list` → `Signal`, `target_queue.Wait(other_fence, wait_val)`, `sync_list` en `ExecuteCommandLists` propio).
- **CPU espera a GPU dentro del frame (VERIFICADO):** `SetEventOnCompletion + WaitForSingleObject(INFINITE)` en `host.rs:330/331`, `954/955`, `4558/4561`, `4750/4751`, `5987/5988`, `6517/6520`, `6532/6535`, `6842/6844`, `7251`; el log lo etiqueta `waiting for flights` (`host.rs:7475`) y midió **54-64 ms/frame esperando a la tarjeta** (GPU-bound).

---

## 8. Instrumentación existente

- **PIX:** **No hay `PIXBeginEvent`/WinPixEventRuntime.** Solo `SetMarker(UNICODE)` por operación cuando `dred_on()` (`host.rs:9395-9413`).
- **Timestamps de GPU por comando:** `VICTORY_GPU_TIMING` (`host.rs:8451-8545`, `copystat.rs:1370-1450`: tiempo por comando, por hash de shader, por tamaño de dispatch, infra propia `card_hash/compare/indirect_clamp`).
- **Contadores/logs:** `list.rs:2387` (barreras UAV/frame), `copystat.rs:1461` (transiciones, compute↔graphics), `copystat.rs:1474-1486` (rangos comparados con `wc=`, tamaño, ubicación — añadido en el build diag), `shadow L0/L1 window hits`, `the card's clock per frame`, `preparing per frame`, `host copies in the card's memory`.
- **Debug:** `VICTORY_D3D12_DEBUG`, `VICTORY_D3D12_DRED` (breadcrumbs), `VICTORY_TIMELINE` (`timeline.rs`).

### Propuesta (SIN aplicar) de contadores mínimos por frame
1. **Barreras globales vs por recurso:** incrementar un contador en cada punto de emisión real — `list.rs` (tras armar `host`, ~908), `host.rs:8879`, `host.rs:9843`, `indirect/batch.rs:305-317`, `place.rs:157/185` — separando `{UAV global, UAV recurso, transición, aliasing}`. Hoy `note_transition()` solo cuenta transiciones y solo en diagnostics.
2. **Bytes leídos desde heaps de sistema:** en `Shadow::refresh/gpu_writes` y en el enlace de vistas (`draw.rs:2370-2390`, `readable()` `draw.rs:6069-6092`) sumar `len` del rango declarado clasificando por `place` (`card_vram | mapped_bar | placed_sysmem | shared_sysmem`) — reutilizar `shadow::diag_range_info` (ya existe en el build diag). Es la cifra que falta para correlacionar con `SysMem Read 485k`.
3. **Draws/dispatches y tamaño:** el histograma por grupos ya existe pero solo en *timing run* (`copystat.rs:231, 1405`); moverlo a un contador atómico barato en `draw.rs:3952` (dispatch) y `5088/5318` (draw) para tenerlo siempre.
4. **Eventos PIX:** envolver submission/refresh/card_compare/indirect_clamp con `SetMarker`/`BeginEvent` también fuera de DRED (coste bajo) para ver bloques en PIX/GPA.

---

## 9. Resumen de sospechosos

| # | Hallazgo | Archivo:línea | Relación con síntomas | Confianza |
|---|---|---|---|---|
| 1 | Copias de buffers del título bajo el umbral / ventanas sin hueco en VRAM viven en `CUSTOM L0 WRITE_BACK` y la GPU las lee/escribe por PCIe | `host.rs:13020-13039`, `shadow.rs:6307, 6732, 616-640` | **SysMem reads/writes altos**; **XVE Stall** (latencia PCIe) | Alta (código + log L0 ≈18.9 % hits) |
| 2 | ~2,600 dispatches ≤16 grupos (19.4 ms) pasados 1:1 | `draw.rs:3952`, `copystat.rs:1405-1426` | **XVE inactivos ~58 %** (no se llenan los 20 Xe cores) | Alta (medido en log) |
| 3 | `indirect_clamp` (≈154 lotes/frame, 1 dispatch + barreras c/u) | `indirect/batch.rs:268-320`, `draw.rs:5387-5422` | XVE inactivos (drenaje entre pases) | Media-alta |
| 4 | ~2,334 `TransitionBarrier`/frame, emitidas en gran parte de una en una | `host.rs:8872-8880, 9843`, `list.rs:~896-912` | XVE inactivos / stall | Media (cifra del usuario/diag; mitigada en G5-3, sin medir) |
| 5 | Sin split barriers (BEGIN descartado) | `list.rs:805-809` | Menos solape de trabajo entre barreras | Media |
| 6 | Barrera global UAV / `SYNC_ALL` como fallback | `list.rs:858,~888`, `place.rs:150-185`, `indirect.rs:~642` | Drenaje total si ocurre | Baja hoy (log: 0 globales/frame), alta si el fallback se activa |
| 7 | Barrido de 174 MB (`card_hash/compare`) ≈ 365 MB/frame por 1.9 MB reales | `host.rs:5880-5960, 6028-6060`, `draw.rs:2383-2388` | Ancho de banda VRAM; GPU Busy | Alta (log) — estrechado en G5-3 |
| 8 | Cargas escalares multi-dword `rawBufferLoad` de 1 dword (ahora vectorizadas) | `lower.rs:~7383-7404` | **XVE Stall** (transacciones de memoria) | Media |
| 9 | `WaveSize(32)` forzado por wave-ops/LDS en Xe2 (SIMD16 sería más ocupación) | `lower.rs:3029-3048` | Ocupación / XVE Active bajo | Media `[SUPOSICIÓN]` sobre el impacto |
| 10 | Sin FP16 nativo: f16 de consola se ensancha a f32 | `lower.rs:198-262` | ALU/ancho de banda de registros | Baja-media `[SUPOSICIÓN]` |
| 11 | Texturas con UAV (twins de depth, targets con UAV) pueden perder compresión | `resource.rs:486, 3060-3096` | Ancho de banda / SysMem indirecto | Baja `[SUPOSICIÓN]` |
| 12 | Detile de texturas en CPU a staging UPLOAD y copia (toda la textura al cambiar) | `texture.rs:1-16` | Tráfico PCIe/SysMem, carga CPU | Media (diseño documentado) |
| 13 | `waiting for flights` 54-64 ms: frame limitado por la GPU, CPU en espera | `host.rs:7475, 4558, 6842` | Confirma GPU-bound; no es serialización de CPU | Alta |
| 14 | Cola COMPUTE creada siempre pero no usada (async off) | `host.rs:1265-1268`, `two_queues.rs:197-209` | Sin async compute → sin solape | Alta (código); impacto real limitado por el driver 9175 |
| 15 | Instrumentación: sin eventos PIX fuera de DRED | `host.rs:9395-9413` | Dificulta atribuir stalls en PIX/GPA | Alta |

*Fin del informe.*
