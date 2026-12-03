// Interfaz del servicio: dibujar un dígito, pedir la predicción y ver el registro.
(() => {
  const lienzo = document.getElementById("lienzo");
  const ctx = lienzo.getContext("2d");
  const ayuda = document.getElementById("ayuda");
  const btnPredecir = document.getElementById("btn-predecir");
  const btnBorrar = document.getElementById("btn-borrar");
  const btnRefrescar = document.getElementById("btn-refrescar");
  const archivo = document.getElementById("archivo");
  const resultado = document.getElementById("resultado");
  const digito = document.getElementById("digito");
  const confianza = document.getElementById("confianza");
  const meta = document.getElementById("meta");
  const barras = document.getElementById("barras");
  const error = document.getElementById("error");
  const registro = document.getElementById("registro");

  let dibujando = false;
  let hayTrazo = false;

  // ---------- Lienzo ----------
  function borrar() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, lienzo.width, lienzo.height);
    hayTrazo = false;
    ayuda.hidden = false;
  }

  function punto(evento) {
    const r = lienzo.getBoundingClientRect();
    return {
      x: ((evento.clientX - r.left) / r.width) * lienzo.width,
      y: ((evento.clientY - r.top) / r.height) * lienzo.height,
    };
  }

  lienzo.addEventListener("pointerdown", (e) => {
    dibujando = true;
    hayTrazo = true;
    ayuda.hidden = true;
    lienzo.setPointerCapture(e.pointerId);
    const p = punto(e);
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineTo(p.x + 0.1, p.y + 0.1);
    ctx.stroke();
  });
  lienzo.addEventListener("pointermove", (e) => {
    if (!dibujando) return;
    const p = punto(e);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
  });
  const terminar = () => {
    dibujando = false;
  };
  lienzo.addEventListener("pointerup", terminar);
  lienzo.addEventListener("pointercancel", terminar);

  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 20;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  borrar();

  // ---------- Barras de probabilidad ----------
  for (let d = 0; d < 10; d++) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${d}</span><span class="pista"><span class="relleno"></span></span><span class="valor">–</span>`;
    barras.appendChild(li);
  }

  function mostrarResultado(r) {
    resultado.classList.remove("resultado--vacio");
    digito.textContent = r.prediccion;
    confianza.textContent = `Confianza: ${(r.confianza * 100).toFixed(1)} %`;
    const estadoRegistro = r.registrado ? "registrada en el TXT ✓" : "⚠ no se pudo registrar";
    meta.textContent = `${r.modelo} · ${r.latencia_ms} ms · id ${r.id} · ${estadoRegistro}`;
    [...barras.children].forEach((li, d) => {
      const p = r.probabilidades[d];
      li.classList.toggle("activa", d === r.prediccion);
      li.querySelector(".relleno").style.width = `${(p * 100).toFixed(1)}%`;
      li.querySelector(".valor").textContent = `${(p * 100).toFixed(1)} %`;
    });
  }

  function mostrarError(mensaje) {
    error.hidden = !mensaje;
    error.textContent = mensaje || "";
  }

  // ---------- Llamadas a la API ----------
  async function predecir(imagenBase64) {
    mostrarError("");
    btnPredecir.disabled = true;
    try {
      const respuesta = await fetch("/predecir", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ imagen_base64: imagenBase64, origen: "web" }),
      });
      const datos = await respuesta.json();
      if (!respuesta.ok) {
        const detalle = Array.isArray(datos.detail) ? datos.detail.map((d) => d.msg).join("; ") : datos.detail;
        throw new Error(detalle || `Error ${respuesta.status}`);
      }
      mostrarResultado(datos);
      cargarRegistro();
    } catch (e) {
      mostrarError(`No se pudo predecir: ${e.message}`);
    } finally {
      btnPredecir.disabled = false;
    }
  }

  async function cargarInfo() {
    try {
      const info = await (await fetch("/info")).json();
      const chip = document.getElementById("chip-entorno");
      chip.textContent = info.entorno;
      chip.dataset.entorno = ["dev", "prod"].includes(info.entorno) ? info.entorno : "local";
      document.getElementById("chip-modelo").textContent = info.modelo;
      document.getElementById("chip-commit").textContent = String(info.commit).slice(0, 7);
      document.getElementById("archivo-txt").textContent = info.registro_predicciones.split("/").pop();
      document.title = `Dígitos MNIST · ${info.entorno.toUpperCase()}`;
    } catch (e) {
      mostrarError("No se pudo leer /info");
    }
  }

  async function cargarRegistro() {
    try {
      const texto = await (await fetch("/predicciones?n=12")).text();
      registro.textContent = texto.trim() || "Todavía no hay predicciones en este entorno.";
    } catch (e) {
      registro.textContent = "No se pudo leer el registro de predicciones.";
    }
  }

  // ---------- Eventos ----------
  btnPredecir.addEventListener("click", () => {
    if (!hayTrazo) {
      mostrarError("Dibuje un dígito primero.");
      return;
    }
    predecir(lienzo.toDataURL("image/png"));
  });
  btnBorrar.addEventListener("click", () => {
    borrar();
    mostrarError("");
  });
  btnRefrescar.addEventListener("click", cargarRegistro);
  archivo.addEventListener("change", () => {
    const f = archivo.files[0];
    if (!f) return;
    const lector = new FileReader();
    lector.onload = () => predecir(lector.result);
    lector.readAsDataURL(f);
    archivo.value = "";
  });

  cargarInfo();
  cargarRegistro();
})();
