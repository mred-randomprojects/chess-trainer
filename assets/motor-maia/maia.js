// Maia-3 adentro del navegador, en su propio Worker: qué jugaría una persona de cierto rating. Lo usa visor/humano.js; el origen está en LEEME.txt.
// Recibe { n, fens, uci, mio, suyo }: las últimas posiciones (la de ahora, última) y las jugadas legales. Contesta { n, prob: [una por jugada] }
const PIEZA = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
const ESPEJO = (uci) => uci[0] + (9 - uci[1]) + uci[2] + (9 - uci[3]) + uci.slice(4);
const listo = (async () => {
  const [wasm, pesos] = await Promise.all(["maia.wasm", "maia3-23m-8bits.bin"].map(async (x) => {
    const r = await fetch(x);
    if (!r.ok) throw new Error(`${x}: ${r.status}`);
    return r.arrayBuffer();
  }));
  const { instance: { exports: m } } = await WebAssembly.instantiate(wasm, { env: { exp_: Math.exp } });
  const donde = m.donde(), hace = donde + pesos.byteLength * 5 + 65536;
  if (m.memory.buffer.byteLength < hace) m.memory.grow(Math.ceil((hace - m.memory.buffer.byteLength) / 65536));
  new Uint8Array(m.memory.buffer).set(new Uint8Array(pesos, 8), donde);
  m.cargar(new Uint32Array(pesos, 0, 1)[0], pesos.byteLength - 8);
  return m;
})();

// Cada posición se mira desde el que mueve en ella: con negras, dada vuelta y con los colores cambiados
function poner(casillas, fen, vez) {
  const [tablero, turno] = fen.split(" "), n = turno === "b";
  tablero.split("/").forEach((fila, i) => {
    let col = 0;
    for (const c of fila) {
      if (c >= "1" && c <= "8") { col += Number(c); continue; }
      const blanca = c < "a", rival = blanca === n;
      casillas[((n ? i : 7 - i) * 8 + col) * 96 + vez * 12 + PIEZA[c.toLowerCase()] + (rival ? 6 : 0)] = 1;
      col += 1;
    }
  });
}
const casilla = (s) => s.charCodeAt(0) - 97 + 8 * (s[1] - 1);

listo.then(() => postMessage({ listo: true }), (e) => postMessage({ error: String(e) }));
onmessage = async ({ data: { n, fens, uci, mio, suyo } }) => {
  try {
    const m = await listo, casillas = new Float32Array(m.memory.buffer, m.casillas(), 64 * 96).fill(0), ult = fens.slice(-8), negras = fens.at(-1).split(" ")[1] === "b";
    for (let i = 0; i < 8; i += 1) poner(casillas, ult[Math.max(0, i - 8 + ult.length)], i);
    m.pensar(mio, suyo);
    const notas = new Float32Array(m.memory.buffer, m.notas(), 4352);
    const l = uci.map((u) => {
      const x = negras ? ESPEJO(u) : u, a = casilla(x), b = casilla(x.slice(2));
      return notas[x[4] ? 4096 + ((a % 8) * 8 + (b % 8)) * 4 + "qrbn".indexOf(x[4]) : a * 64 + b];
    });
    const mayor = Math.max(...l), e = l.map((v) => Math.exp(v - mayor)), t = e.reduce((p, q) => p + q, 0);
    postMessage({ n, prob: e.map((v) => v / t) });
  } catch (x) { postMessage({ n, error: String(x) }); }
};
