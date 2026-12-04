// Hammers the real plot wasm with randomized operation sequences. Under a
// canary-heap build, the first out-of-bounds heap write panics at the write
// instead of surfacing later inside dlmalloc — the console then names the
// corrupting call. Run long; corruption in this class needs allocation-size
// variety, so sizes and sequences are randomized rather than round-robin.

import init, { WebPlot, PlotPayload } from "/src/wasm/scan_kit_plot.js";

// ?gl=1 forces the WebGL2 backend — the production corruption report ran on
// Gl, so reproduction needs wgpu's GL path, not WebGPU. Hiding navigator.gpu
// before init makes wgpu's detection fall through to GL.
if (new URLSearchParams(location.search).get("gl") != null) {
  Object.defineProperty(Navigator.prototype, "gpu", { get: () => undefined, configurable: true });
}

const log = (text, cls) => {
  const line = document.createElement("div");
  if (cls) line.className = cls;
  line.textContent = `${new Date().toISOString().slice(11, 19)} ${text}`;
  document.getElementById("log").prepend(line);
  console.log(text);
};

const rand = (lo, hi) => lo + Math.random() * (hi - lo);

async function main() {
  await init();
  const fixture = await (await fetch("./fixture.plot")).arrayBuffer();
  const bytes = new Uint8Array(fixture);
  log(`fixture ${bytes.length} bytes`);
  const canvas = document.getElementById("plot");
  const plot = await WebPlot.create(canvas);
  log(`backend: ${plot.backend()}`);
  const payload = new PlotPayload(bytes);

  let frame = 0;
  const errors = [];
  const op = () => {
    frame += 1;
    const roll = Math.random();
    if (roll < 0.5) {
      plot.render();
    } else if (roll < 0.68) {
      plot.pan(rand(0, 600), rand(0, 400), rand(-40, 40), rand(-30, 30), 1, Math.random() < 0.2);
    } else if (roll < 0.82) {
      plot.zoom(rand(0, 600), rand(0, 400), rand(-240, 240));
    } else if (roll < 0.9) {
      const w = Math.round(rand(120, 1600));
      const h = Math.round(rand(120, 1100));
      canvas.width = w;
      canvas.height = h;
      plot.resize(w, h);
    } else if (roll < 0.93) {
      plot.reset();
    } else if (roll < 0.96) {
      // Volumetric paths: slice rotation, integrals, cursor hops — the
      // production crash surface. Panel ids beyond the scene are harmless.
      const action = Math.random() < 0.5 ? "rotate" : "integral";
      plot.dose_action(Math.random() < 0.5 ? 0 : 1, action);
      plot.set_dose_cursor(
        Math.round(rand(0, 31)),
        Math.round(rand(0, 31)),
        Math.round(rand(0, 31)),
      );
    } else if (roll < 0.98) {
      plot.load_shared(payload);
    } else {
      plot.load(bytes);
    }
  };

  document.getElementById("go").addEventListener("click", async () => {
    const total = Number(document.getElementById("count").value) || 2000;
    const status = document.getElementById("status");
    status.textContent = "running…";
    log(`starting ${total} randomized operations`);
    const started = performance.now();
    for (let index = 0; index < total; index += 1) {
      try {
        op();
      } catch (reason) {
        const text = reason instanceof Error ? reason.message : String(reason);
        errors.push({ frame, text });
        log(`frame ${frame}: ${text}`, "fail");
        // A trap bricks the instance — report and stop rather than cascade.
        status.textContent = `FAILED at operation ${index + 1}/${total}`;
        log(`stopping after ${index + 1} operations — the first error is the real one`, "fail");
        return;
      }
      // Let the queue drain and the browser breathe every so often.
      if (index % 64 === 63) {
        status.textContent = `${index + 1}/${total}`;
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    status.textContent = `done — ${total} operations clean in ${seconds}s`;
    log(`PASS: ${total} operations, zero errors`, "pass");
  });
  log("ready — press start");
  const auto = new URLSearchParams(location.search).get("auto");
  if (auto != null) {
    document.getElementById("count").value = auto;
    document.getElementById("go").click();
  }
}

main().catch((reason) => log(`harness init failed: ${reason?.message ?? reason}`, "fail"));
