"use strict";

function h3Native(c) {
  return c.mode === "ref2va" && c.ref_format === "convrot";
}

function h3Family(mode) {
  return mode === "t2va" ? "T2VA" : mode === "ref2va" ? "Ref2VA" : "I2VA";
}

function h3Frames() {
  const options = [
    ["first", t("Primer fotograma del vídeo", "First video frame")],
    ["last", t("Último fotograma del vídeo", "Last video frame")],
    ["both", t("Primer y último fotograma", "First and last frames")],
  ];
  if (boot.modes?.includes("i2va"))
    options.unshift(["i2va", t("Imagen inicial externa", "Separate first image")]);
  return options;
}

function h3ModeLabel(mode) {
  const frame = h3Frames().find(([key]) => key === mode);
  return h3Family(mode) + (frame ? " · " + frame[1] : "");
}

function h3Selector() {
  const family = h3Family(cfg.mode);
  const options = [
    ["t2va", t("Texto a vídeo", "Text to video")],
    [family === "I2VA" ? cfg.mode : h3Frames()[0][0], t("Imagen a vídeo", "Image to video")],
    ["ref2va", t("Referencias multimodales", "Multimodal references")],
  ];
  return `<fieldset class="h3-modes" ${cfg.resume || state.busy ? "disabled" : ""}>
    <legend>${t("Modalidad de entrenamiento", "Training mode")}</legend>
    <div>${options.map(([mode, description]) => `<label>
      <input type="radio" name="h3-mode" data-key="mode" value="${mode}" ${mode === cfg.mode ? "checked" : ""}>
      <span><strong>${h3Family(mode)}</strong><small>${esc(description)}</small></span>
    </label>`).join("")}</div>
    ${family === "I2VA" ? select("mode", t("Origen de la imagen", "Image source"), h3Frames()) : ""}
  </fieldset>` + (cfg.resume ? flex(hint(t("La modalidad está vinculada al checkpoint.", "The checkpoint sets the training mode.")),
    btn(t("Desvincular checkpoint", "Detach checkpoint"), "clearResume")) : "");
}

function h3DatasetGuide() {
  const mode = cfg.mode;
  const example = [["clip.mp4", t("Vídeo con audio", "Video with audio")], ["clip.txt", t("Descripción UTF-8", "UTF-8 caption")]];
  let note = t("El texto describe la escena, la acción y el sonido del vídeo.", "The caption describes the scene, action and sound in the video.");
  if (mode === "i2va") {
    example.push(["clip.png", t("Imagen inicial", "First image")]);
    note = t("Añade una imagen RGB por vídeo con el mismo nombre base y las mismas dimensiones. Admite PNG, JPG, JPEG y WebP.",
             "Add one RGB image per video with the same base name and dimensions. PNG, JPG, JPEG and WebP are supported.");
  } else if (mode === "ref2va") {
    example.push(["clip.jpg", t("Imagen de referencia", "Reference image")]);
    note = t("Guarda los tres archivos juntos con el mismo nombre base. También se admiten las carpetas video/, txt/ y refs/. Para varias referencias, usa clip.refs/ en lugar de clip.jpg.",
             "Keep all three files together with the same base name. Separate video/, txt/ and refs/ folders are also supported. For multiple references, use clip.refs/ instead of clip.jpg.");
  } else if (mode !== "t2va") {
    note = t("La caché toma los fotogramas seleccionados directamente del vídeo. No hace falta una imagen aparte.",
             "Cache preparation takes the selected frames directly from the video. No separate image is needed.");
  }
  return `<div class="stack h3-guide"><h3>${esc(h3ModeLabel(mode))}</h3>
    <ul>${example.map(([file, description]) => `<li><code>${file}</code><small>${description}</small></li>`).join("")}</ul>
    ${help(note)}</div>`;
}

function h3FrameGuide() {
  const rules = boot.video_rules;
  if (!rules) return help(t("Usa 17 × n + 5 fotogramas a 24 FPS.", "Use 17 × n + 5 frames at 24 FPS."));
  const extra = rules.reference.filter(n => !rules.target.includes(n));
  return help(t("Cada bucket agrupa el mismo ancho, alto y número de fotogramas. Se admiten proporciones de 1:4 a 4:1. Sin recortes ni reescalado.",
                "Buckets group identical widths, heights and frame counts. Aspect ratios from 1:4 to 4:1. No cropping or resizing.")) +
    `<div class="h3-frames"><strong>${t("Fotogramas del objetivo", "Target frames")} · 17 × n + 5</strong>
      <div>${rules.target.map(n => `<span title="${num(+(n / rules.fps).toFixed(2))} s">${n}</span>`).join("")}</div></div>` +
    help(t("Para entrenar se admiten clips desde 73 fotogramas (3,04 s a 24 FPS).",
           "Training accepts clips starting at 73 frames (3.04 s at 24 FPS).")) +
    (cfg.mode === "ref2va" ? help(t("Los vídeos de referencia también admiten", "Reference videos also allow") +
      " " + extra.join(", ") + " " + t("fotogramas.", "frames.")) : "");
}

function h3AudioAction() {
  const fixed = state.audio_corrected ? hint(t("Pistas corregidas", "Corrected tracks") + " · " + state.audio_corrected) : "";
  if (!state.audio_pending) return fixed;
  return fixed + flex(btn(t("Corregir audio", "Fix audio") + " · " + state.audio_pending, "audio", "primary"),
    help(t("Guarda solo el audio a 32 kHz estéreo en la caché. Conserva los originales y los fotogramas.",
           "Save only 32 kHz stereo audio to the cache. Original files and frames are preserved.")));
}

function h3AudioProgress() {
  const [done, total] = state.progress;
  const percent = total ? Math.floor(100 * done / total) : 0;
  const failed = state.audio_failed || 0;
  const title = state.busy ? t("Corrigiendo audio", "Fixing audio") :
    state.error ? t("Error al corregir audio", "Audio repair error") :
    state.result === "cancelled" ? t("Corrección cancelada", "Repair cancelled") :
    t("Corrección de audio finalizada", "Audio repair complete");
  return card(title,
    `<div class="between"><span>${done} / ${total} · 32 kHz · ${t("Estéreo", "Stereo")}</span><strong>${percent}%</strong></div>
     <progress aria-label="${esc(title)}" max="${total || 1}" value="${done}"></progress>`,
    flex(hint(t("Corregidos", "Fixed") + " · " + (done - failed)), hint(t("Errores", "Errors") + " · " + failed)),
    state.audio_errors?.length ? help(t("Primeros errores", "First errors")) + h3Issues(state.audio_errors) : "",
    state.busy ? help(t("Solo se procesa la pista de audio.", "Only the audio track is processed.")) :
      help(t("Vuelve a verificar el dataset para comprobar el audio y las incidencias pendientes.",
             "Verify the dataset again to check the audio and remaining issues.")) +
      btn(t("Volver a verificar", "Verify again"), "review", "primary"));
}

function h3Issues(items) {
  return `<div class="h3-issues">${items.map(issue => {
    const [file, ...reasons] = issue.split(" · ");
    return `<div><strong>${esc(file)}</strong>${reasons.join(" · ").split(" | ").map(reason => `<p>${esc(reason)}</p>`).join("")}</div>`;
  }).join("")}</div>`;
}

function h3ReviewResult() {
  if (!info.count) return help(t("Se comprueban cabeceras, tiempos y captions. Solo se listan las incidencias.",
                                 "Checks headers, timing and captions. Only issues are listed."));
  const title = t("Buckets nativos", "Native buckets") + " · " + info.buckets;
  const status = flex(hint(t("Datos validados") + " · " + info.count + (info.count === 1 ? " clip" : " clips")), btn(t("Volver a revisar"), "review"));
  const note = info.dataset_only ? help(t("Revisión sin pesos. Comprueba los modelos y repite la revisión antes de preparar la caché.",
      "Dataset checked without weights. Check the models and repeat the review before preparing the cache.")) : "";
  const headers = [t("Resolución"), t("Fotogramas", "Frames"), t("Duración"), "Clips", t("Tokens de vídeo", "Video tokens")];
  const rows = info.bucket_rows.map(b => `<tr><td>${b.width} × ${b.height}</td><td>${b.frames}</td>
    <td>${num(+(b.frames / boot.video_rules.fps).toFixed(2))} s</td><td>${b.count}</td><td>${b.tokens}</td></tr>`);
  return card(title, status, note, h3AudioAction(), `<div class="table h3-buckets"><table><thead><tr>${headers.map(x => `<th>${x}</th>`).join("")}</tr></thead>
    <tbody>${rows.join("")}</tbody></table></div>`, help(t("Los tokens corresponden solo al vídeo objetivo. El audio, el texto y las referencias se suman aparte.",
    "Tokens are for the target video only. Audio, text and references add more tokens.")));
}

function h3Memory() {
  return card(t("Memoria", "Memory"),
    input("gpus", t("Cantidad de GPU", "GPU count")),
    check("stream", t("Leer bloques desde disco", "Stream blocks from disk")),
    recompute(),
    h3Native(cfg) ? help(t("Para 32 GiB mantén la lectura por bloques y Gradient Checkpointing. Qwen se procesa por separado. El consumo depende de los vídeos y referencias.",
                           "For 32 GiB keep block streaming and gradient checkpointing enabled. Qwen runs separately. Memory usage depends on clips and references."))
    : help(t("Con lectura por bloques se requiere Gradient Checkpointing. Usa un SSD rápido. El modelo residente necesita más de 60 GiB solo para pesos.",
           "Streaming requires gradient checkpointing. Use a fast SSD. Resident weights alone exceed 60 GiB.")));
}
function h3Page() {
  switch (page) {
    case 0:
      return '<div class="stack">' + h3Selector() + grid(
        card("MiniMax H3 · Base",
          input("name", "Nombre de ejecución"),
          h3DatasetGuide(),
          boot.video_rules && !modelsOK ? btn(t("Revisar dataset sin modelos", "Review dataset without models"), "go:1", "", "data") : "",
          btn(t("Restaurar perfil inicial"), "reset")),
        card(t("Pesos locales", "Local weights"),
          cfg.mode === "ref2va" ? select("ref_format", t("Formato de Ref2VA", "Ref2VA format"), [
            ["convrot", "INT8 ConvRot · Pruned + Training Adapter v3"], ["diffusers", "Diffusers · transformer_ref/"]
          ]) : hint("FL2VA · Diffusers · transformer/"),
          modelFields(),
          h3Native(cfg) ? input("adapter_strength", t("Intensidad del adaptador v3", "v3 adapter strength"), true) +
            help(t("Valor experimental de 1. Usa 0 para desactivar su efecto. El adaptador permanece congelado y se excluye del LoRA exportado.",
                   "Experimental default of 1. Use 0 to disable its effect. The adapter stays frozen and is excluded from the exported LoRA."))
            : help(t("Usa los componentes de la raíz de MiniMax-H3. Se requiere el tokenizador H3.",
                     "Use the components at the root of MiniMax-H3. The H3 tokenizer is required.")),
          help("Powered by MiniMax H3"))) + '</div>';
    case 1:
      return grid(
        card(t("Datos de entrenamiento"),
          pathField("data", "Carpeta del dataset"),
          cfg.mode === "ref2va" ? help(t("Elige la carpeta del dataset. El formato se detecta automáticamente.",
                                        "Select the dataset folder. Its layout is detected automatically."))
            : help(t("Elige directamente la carpeta que contiene los vídeos y sus .txt del mismo nombre.",
                     "Select the folder that directly contains the videos and matching .txt files.")),
          h3DatasetGuide(),
          '<p id="outputPath" class="accent wrap"></p>',
          flex(btn(t("Cambiar modalidad", "Change mode"), "go:0", "", "left"), btn(t("Actualizar"), "reload", "", "refresh"))),
        card(t("Resolución nativa estricta"),
          hint(t("24 FPS · estéreo a 32 kHz · lados múltiplos de 32", "24 FPS · 32 kHz stereo · sides divisible by 32")),
          h3FrameGuide(),
          pair(t("Vídeo objetivo", "Target video"), "MP4 · MOV · MKV · WebM"),
          cfg.mode === "ref2va" ? "<hr>" + pair(t("Imágenes RGB", "RGB images"), "≤ 9 · PNG / JPEG / WebP") +
            pair(t("Vídeos", "Videos"), "≤ 3 · 2–15 s") + pair(t("Audios", "Audio clips"), "≤ 3 · 2–15 s") +
            help(t("Hasta 12 archivos por carpeta y 15 s acumulados por tipo. Los vídeos de referencia pueden ir sin audio. Admite audio WAV, FLAC, M4A y OGG.",
                   "Up to 12 files per folder and 15 s total per type. Reference videos may be silent. WAV, FLAC, M4A and OGG audio are supported.")) : "")
      ) + '<br><div id="review" class="stack"></div>';
    case 3:
      return grid(
        card(t("Caché"),
          hint(h3ModeLabel(cfg.mode)),
          pathField("cache", t("Carpeta de caché", "Cache folder")),
          select("refresh", t("Preparación", "Preparation"), [
            [0, t("Reutilizar caché", "Reuse cache")], [1, t("Regenerar todo", "Regenerate all")]]),
          help(t("Primero Qwen3-VL, luego los VAE de vídeo y audio. La preparación no inicia el entrenamiento.",
                 "Qwen3-VL first, then video and audio VAEs. Preparation does not start training."))),
        h3Memory());
    case 4:
      return grid(
        card("MiniMax H3 · LoRA", hint(cfg.name + " · " + h3ModeLabel(cfg.mode)), '<div class="stack" id="plan"></div>',
          pair(t("Optimizador"), boot.optimizers[cfg.optimizer]), pair(t("Tasa de aprendizaje"), num(cfg.lr)),
          btn(t("Ajustar entrenamiento"), "go:2")),
        card(t("Caché disponible"), hint(info.directory), btn(t("Salida"), "go:6", "", "folder")));
    default:
      return null;
  }
}
