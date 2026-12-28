// Maia-3 23M para el navegador: la misma cuenta que maia3/models.py (CSSLab, AGPL-3.0), escrita para WebAssembly con SIMD.
// Se compila y se comprueba contra el modelo original con tools/maia_navegador.py. La usa visor/assets/motor-maia/maia.js.
#include <wasm_simd128.h>
#define D 512
#define N 64
#define FF 1024
#define CAPAS 8
#define H 16
#define DH 32
#define GEN 128
#define ELO 128
#define ENTRA (96 + 2 * ELO)
extern double exp_(double);
extern unsigned char __heap_base;
typedef struct { float *w, *b; } Lin;
typedef struct { Lin qkv, sal, sm1, sm2, sm3, l1, l2; float *ln1w, *ln1b, *ln2w, *ln2b, *n1, *n2; } Capa;
static Capa capa[CAPAS];
static Lin entrada, desde, hasta, promo;
static float *compartida, *bajo, *alto, *normw, *normb;
static float x[N * D], qkv[N * 3 * D], y[N * FF], sal[N * D], sesgo[H * 4096], g1[2048], g2[128], g3[2048], at[N * N], casillas[N * 96], in[N * ENTRA], de[N * D], a[N * D], pr[N * 4], notas[4096 + 256];
static unsigned char *libre;
static const float *fl;
static const signed char *en8;

void *memset(void *p, int c, unsigned long n) { unsigned char *q = p; while (n--) *q++ = c; return p; }
void *memcpy(void *p, const void *o, unsigned long n) { unsigned char *q = p; const unsigned char *r = o; while (n--) *q++ = *r++; return p; }

static float *pedir_(int n) { float *p = (float *)libre; libre += (n * 4 + 15) & ~15; return p; }
static float *vec(int n) { float *p = pedir_(n); for (int i = 0; i < n; i++) p[i] = *fl++; return p; }
static float *mat(int f, int c) {
  float *p = pedir_(f * c);
  for (int i = 0; i < f; i++) { float e = *fl++; for (int j = 0; j < c; j++) p[i * c + j] = e * *en8++; }
  return p;
}
static Lin lin(int sale, int entra, int conb) { Lin l; l.w = mat(sale, entra); l.b = conb ? vec(sale) : 0; return l; }

__attribute__((export_name("donde"))) unsigned char *donde(void) { return &__heap_base; }
__attribute__((export_name("casillas"))) float *dcasillas(void) { return casillas; }
__attribute__((export_name("notas"))) float *dnotas(void) { return notas; }
// El archivo ya está copiado en donde(): primero los decimales (floats, los primeros `nf`) y después las matrices en 8 bits
__attribute__((export_name("cargar"))) void cargar(int nf, int total) {
  unsigned char *b = &__heap_base;
  fl = (const float *)b; en8 = (const signed char *)(b + nf * 4);
  libre = b + ((total + 15) & ~15);
  compartida = mat(4096, GEN); bajo = vec(ELO); alto = vec(ELO); entrada = lin(D, ENTRA, 1);
  for (int i = 0; i < CAPAS; i++) {
    Capa *c = &capa[i];
    c->qkv = lin(3 * D, D, 0); c->sal = lin(D, D, 0); c->sm1 = lin(32, D, 1); c->sm2 = lin(128, 2048, 1);
    c->ln1w = vec(128); c->ln1b = vec(128); c->sm3 = lin(2048, 128, 1); c->ln2w = vec(2048); c->ln2b = vec(2048);
    c->l1 = lin(FF, D, 1); c->l2 = lin(D, FF, 1); c->n1 = vec(D); c->n2 = vec(D);
  }
  normw = vec(D); normb = vec(D);
  desde = lin(D, D, 0); hasta = lin(D, D, 0); promo = lin(4, D, 0);
}

static inline float suma(v128_t v) { return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) + wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3); }
#define MAS(s, p, q) s = wasm_f32x4_add(s, wasm_f32x4_mul(p, q))
// o[filas x m] = e[filas x n] · w[m x n]ᵀ + b. Las filas van de a cuatro
static void por(const float *e, int filas, int n, const float *w, const float *b, int m, float *o) {
  int f = 0;
  for (; f + 4 <= filas; f += 4) {
    const float *p0 = e + f * n, *p1 = p0 + n, *p2 = p1 + n, *p3 = p2 + n;
    for (int k = 0; k < m; k++) {
      const float *q = w + (long)k * n;
      v128_t a0 = wasm_f32x4_splat(0), a1 = a0, a2 = a0, a3 = a0, c0 = a0, c1 = a0, c2 = a0, c3 = a0;
      for (int j = 0; j < n; j += 8) {
        v128_t u = wasm_v128_load(q + j), v = wasm_v128_load(q + j + 4);
        MAS(a0, u, wasm_v128_load(p0 + j)); MAS(c0, v, wasm_v128_load(p0 + j + 4));
        MAS(a1, u, wasm_v128_load(p1 + j)); MAS(c1, v, wasm_v128_load(p1 + j + 4));
        MAS(a2, u, wasm_v128_load(p2 + j)); MAS(c2, v, wasm_v128_load(p2 + j + 4));
        MAS(a3, u, wasm_v128_load(p3 + j)); MAS(c3, v, wasm_v128_load(p3 + j + 4));
      }
      float s = b ? b[k] : 0;
      o[f * m + k] = suma(wasm_f32x4_add(a0, c0)) + s; o[(f + 1) * m + k] = suma(wasm_f32x4_add(a1, c1)) + s;
      o[(f + 2) * m + k] = suma(wasm_f32x4_add(a2, c2)) + s; o[(f + 3) * m + k] = suma(wasm_f32x4_add(a3, c3)) + s;
    }
  }
  for (; f < filas; f++) for (int k = 0; k < m; k++) {
    const float *p = e + f * n, *q = w + (long)k * n;
    v128_t s = wasm_f32x4_splat(0);
    int j = 0;
    for (; j + 4 <= n; j += 4) MAS(s, wasm_v128_load(p + j), wasm_v128_load(q + j));
    o[f * m + k] = suma(s) + (b ? b[k] : 0);
  }
}
static float gelu(float v) { // x·Φ(x), con erf de Abramowitz y Stegun 7.1.26 (error menor a 1,5e-7)
  if (v > 6) return v;
  if (v < -6) return 0;
  double z = __builtin_fabs(v) * 0.7071067811865476, t = 1 / (1 + 0.3275911 * z);
  double r = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp_(-z * z);
  return v * 0.5 * (1 + (v < 0 ? -r : r));
}
static void capaNorma(float *v, int n, const float *w, const float *b) {
  double m = 0, s = 0;
  for (int i = 0; i < n; i++) m += v[i];
  m /= n;
  for (int i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
  float k = 1 / __builtin_sqrt(s / n + 1e-5);
  for (int i = 0; i < n; i++) v[i] = (v[i] - (float)m) * k * w[i] + b[i];
}
static void masNorma(float *v, const float *mas, const float *w) { // suma y RMSNorm, casilla por casilla
  for (int i = 0; i < N; i++, v += D, mas += D) {
    double s = 0;
    for (int j = 0; j < D; j++) { v[j] += mas[j]; s += v[j] * v[j]; }
    float k = 1 / __builtin_sqrt(s / D + 1.1920929e-7);
    for (int j = 0; j < D; j++) v[j] *= k * w[j];
  }
}

// casillas: 64 x 12 piezas x 8 posiciones, mirando desde el que mueve. Deja en notas las 4096 jugadas desde x hasta y las 256 coronaciones
__attribute__((export_name("pensar"))) void pensar(float mio, float suyo) {
  for (int i = 0; i < N; i++) {
    float *p = in + i * ENTRA;
    for (int j = 0; j < 96; j++) p[j] = casillas[i * 96 + j];
    for (int j = 0; j < ELO; j++) {
      p[96 + j] = mio / 5000 * bajo[j] + (1 - mio / 5000) * alto[j];
      p[96 + ELO + j] = suyo / 5000 * bajo[j] + (1 - suyo / 5000) * alto[j];
    }
  }
  por(in, N, ENTRA, entrada.w, entrada.b, D, x);
  for (int c = 0; c < CAPAS; c++) {
    Capa *k = &capa[c];
    por(x, N, D, k->sm1.w, k->sm1.b, 32, g1);
    por(g1, 1, 2048, k->sm2.w, k->sm2.b, 128, g2);
    for (int i = 0; i < 128; i++) g2[i] = gelu(g2[i]);
    capaNorma(g2, 128, k->ln1w, k->ln1b);
    por(g2, 1, 128, k->sm3.w, k->sm3.b, 2048, g3);
    for (int i = 0; i < 2048; i++) g3[i] = gelu(g3[i]);
    capaNorma(g3, 2048, k->ln2w, k->ln2b);
    por(g3, H, GEN, compartida, 0, 4096, sesgo);
    por(x, N, D, k->qkv.w, 0, 3 * D, qkv);
    for (int h = 0; h < H; h++) for (int i = 0; i < N; i++) {
      const float *q = qkv + i * 3 * D + h * DH;
      float *t = at + i * N, mayor = -1e30f;
      double tot = 0;
      for (int j = 0; j < N; j++) {
        const float *r = qkv + j * 3 * D + D + h * DH;
        v128_t s = wasm_f32x4_splat(0);
        for (int l = 0; l < DH; l += 4) MAS(s, wasm_v128_load(q + l), wasm_v128_load(r + l));
        t[j] = suma(s) * 0.17677669529f + sesgo[h * 4096 + i * N + j];
        if (t[j] > mayor) mayor = t[j];
      }
      for (int j = 0; j < N; j++) { t[j] = t[j] - mayor < -30 ? 0 : exp_(t[j] - mayor); tot += t[j]; }
      v128_t s[DH / 4];
      for (int l = 0; l < DH / 4; l++) s[l] = wasm_f32x4_splat(0);
      for (int j = 0; j < N; j++) {
        const float *v = qkv + j * 3 * D + 2 * D + h * DH;
        v128_t e = wasm_f32x4_splat(t[j] / tot);
        for (int l = 0; l < DH / 4; l++) MAS(s[l], e, wasm_v128_load(v + 4 * l));
      }
      for (int l = 0; l < DH / 4; l++) wasm_v128_store(y + i * D + h * DH + 4 * l, s[l]);
    }
    por(y, N, D, k->sal.w, 0, D, sal);
    masNorma(x, sal, k->n1);
    por(x, N, D, k->l1.w, k->l1.b, FF, y);
    for (int i = 0; i < N * FF; i++) y[i] = gelu(y[i]);
    por(y, N, FF, k->l2.w, k->l2.b, D, sal);
    masNorma(x, sal, k->n2);
  }
  for (int i = 0; i < N; i++) capaNorma(x + i * D, D, normw, normb);
  por(x, N, D, desde.w, 0, D, de);
  por(x, N, D, hasta.w, 0, D, a);
  por(de, N, D, a, 0, N, notas);
  const float raiz = 22.627416998f;
  for (int i = 0; i < 4096; i++) notas[i] /= raiz;
  por(a + 56 * D, 8, D, promo.w, 0, 4, pr);
  for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) for (int p = 0; p < 4; p++) notas[4096 + (i * 8 + j) * 4 + p] = notas[(48 + i) * 64 + 56 + j] + pr[j * 4 + p] * raiz;
}
