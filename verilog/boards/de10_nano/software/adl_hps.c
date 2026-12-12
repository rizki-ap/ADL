/* ============================================================
 * adl_hps.c - ADL drone detector, HPS (ARM Cortex-A9, Linux) side.
 *
 * The FPGA (adl_mm) delivers one 64-word feature record per 32 ms frame.
 * This program turns the records into the 59 frame features of
 * python/da_det_features.py, summarises 31 frames (1 s, every 16 frames =
 * 0.5 s) into the 116 window features, and runs the random forest that
 * python/da_det_train.py trained (adl_forest.h, from export_forest.py).
 *
 *   adl_hps --live [--mic 0|1|2]            PDM microphones on the FPGA
 *   adl_hps --replay file.wav               16-bit PCM WAV, 16 kHz, through the FPGA
 *   adl_hps --sim records.txt               no hardware: records from a file
 *                                           (RTL dump or model), for testing on a PC
 * Options: --classify  --threshold P  --base 0xFF200000  --csv out.csv  --quiet
 *          --seconds S (live: stop after S seconds)
 *
 * Build on the board:  make            (see Makefile; gcc -O2 -lm)
 * Cross-compile:       make CC=arm-linux-gnueabihf-gcc
 * ============================================================ */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "adl_forest.h"
#include "adl_regs.h"

/* ---------------------------------------------------------------- constants (adl_const.py) */
#define FS          16000
#define NFFT        2048
#define HOP         512
#define NMEL        40
#define NMFCC       13
#define NFRAME_FEAT 59
#define WIN_FRAMES  31          /* round(1.0 s * 16000 / 512) */
#define WIN_STEP    16          /* round(0.5 s * 16000 / 512) */
#define DF          (16000.0 / 2048.0)
#define N_BAND      506
#define N_HARM      4
#define FLOOR_BINS  17
#define LOG_F       1024.0
#define MEL_WQ      16

static volatile int g_stop = 0;
static void on_sigint(int s) { (void)s; g_stop = 1; }

/* ---------------------------------------------------------------- record -> frame features */
static double g_dct[NMFCC][NMEL];
static double g_level_ref;

static void init_tables(void)
{
    for (int k = 0; k < NMFCC; k++)
        for (int n = 0; n < NMEL; n++)
            g_dct[k][n] = cos(M_PI / NMEL * (n + 0.5) * k);
    double s = 0.0;                 /* sum of hann^2 (float32 window, as da_det_features.py) */
    for (int n = 0; n < NFFT; n++) {
        float w = (float)(0.5 - 0.5 * cos(2.0 * M_PI * n / (NFFT - 1)));
        s += (double)w * (double)w;
    }
    g_level_ref = 10.0 * log10(NFFT * s);
}

/* same columns as da_det_features.py frames():
 * mel_rel x40, mfcc x13, harmonicity_db, f0_hz, flatness, centroid_hz, lowband_ratio, level_db */
static void record_to_frame(const uint32_t *r, float *F)
{
    const double q = 1.0 / LOG_F;
    double E = (double)r[ADL_R_E];
    double off2 = 2.0 * E - 62.0;
    double lm[NMEL], mean = 0.0;
    for (int b = 0; b < NMEL; b++) {
        lm[b] = ((double)r[ADL_R_MEL + b] * q - MEL_WQ + off2) * M_LN2;
        mean += lm[b];
    }
    mean /= NMEL;
    for (int b = 0; b < NMEL; b++) F[b] = (float)(lm[b] - mean);
    for (int k = 0; k < NMFCC; k++) {
        double s = 0.0;
        for (int b = 0; b < NMEL; b++) s += lm[b] * g_dct[k][b];
        F[NMEL + k] = (float)s;
    }
    double lband = r[ADL_R_LBAND] * q;
    F[53] = (float)(r[ADL_R_HSUM] * 10.0 * log10(2.0) * q / (N_HARM * FLOOR_BINS));
    F[54] = (float)(r[ADL_R_F0] * DF);
    F[55] = (float)pow(2.0, (double)r[ADL_R_SLBAND] * q / N_BAND - lband + log2((double)N_BAND));
    F[56] = (float)(DF * pow(2.0, r[ADL_R_LKBAND] * q - lband));
    F[57] = (float)pow(2.0, r[ADL_R_LLOW] * q - lband);
    F[58] = (float)(10.0 * log10(2.0) * (r[ADL_R_LALL] * q + off2) - g_level_ref);
}

/* ---------------------------------------------------------------- window summary (da_det_features.py summarise) */
static int cmp_f(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static double median_f(float *v, int n)
{
    qsort(v, n, sizeof(float), cmp_f);
    return (n & 1) ? v[n / 2] : 0.5 * ((double)v[n / 2 - 1] + (double)v[n / 2]);
}

static double pct_f(float *v, int n, double p)          /* numpy percentile, linear */
{
    qsort(v, n, sizeof(float), cmp_f);
    double idx = p / 100.0 * (n - 1);
    int lo = (int)floor(idx), hi = lo + 1 < n ? lo + 1 : lo;
    double fr = idx - lo;
    return v[lo] + (v[hi] - (double)v[lo]) * fr;
}

static void mean_std(const float *F, int n, int col, double *m, double *s)
{
    double a = 0.0, b = 0.0;
    for (int i = 0; i < n; i++) a += F[i * NFRAME_FEAT + col];
    a /= n;
    for (int i = 0; i < n; i++) { double d = F[i * NFRAME_FEAT + col] - a; b += d * d; }
    *m = a;
    *s = sqrt(b / n);
}

static void summarise(const float *F, int n, float *V)
{
    double m, s;
    int o = 0;
    for (int b = 0; b < NMEL; b++) { mean_std(F, n, b, &m, &s); V[o + b] = (float)m; V[o + NMEL + b] = (float)s; }
    o += 2 * NMEL;
    for (int k = 1; k < NMFCC; k++) {
        mean_std(F, n, NMEL + k, &m, &s);
        V[o + k - 1] = (float)m;
        V[o + NMFCC - 1 + k - 1] = (float)s;
    }
    o += 2 * (NMFCC - 1);
    float h[WIN_FRAMES], f0[WIN_FRAMES], d[WIN_FRAMES];
    for (int i = 0; i < n; i++) { h[i] = F[i * NFRAME_FEAT + 53]; f0[i] = F[i * NFRAME_FEAT + 54]; }
    int nd = n > 1 ? n - 1 : 1;
    if (n > 1) for (int i = 0; i < n - 1; i++) d[i] = fabsf(f0[i + 1] - f0[i]);
    else d[0] = 0.0f;
    int steady = 0;
    for (int i = 0; i < nd; i++) steady += d[i] < 2.5f * FS / NFFT;
    mean_std(F, n, 53, &m, &s);
    V[o++] = (float)m;
    V[o++] = (float)s;
    V[o++] = (float)pct_f(h, n, 90.0);
    V[o++] = (float)median_f(f0, n);
    V[o++] = (float)median_f(d, nd);
    V[o++] = (float)((double)steady / nd);
    mean_std(F, n, 55, &m, &s); V[o++] = (float)m; V[o++] = (float)s;
    mean_std(F, n, 56, &m, &s); V[o++] = (float)m; V[o++] = (float)s;
    mean_std(F, n, 57, &m, &s); V[o++] = (float)m;
    mean_std(F, n, 58, &m, &s); V[o++] = (float)s;
}

/* ---------------------------------------------------------------- forests */
static void forest(const int *root, int ntree, const adl_node_t *node, int nout, const float *V, double *p)
{
    for (int c = 0; c < nout; c++) p[c] = 0.0;
    for (int t = 0; t < ntree; t++) {
        int i = root[t];
        while (node[i].f >= 0) i = ((double)V[node[i].f] <= node[i].th) ? node[i].l : node[i].r;
        for (int c = 0; c < nout; c++) p[c] += node[i].p[c];
    }
    for (int c = 0; c < nout; c++) p[c] /= ntree;
}

/* ---------------------------------------------------------------- hardware access */
static volatile uint32_t *g_regs = NULL;

static uint32_t rd32(uint32_t word) { return g_regs[word]; }
static void wr32(uint32_t word, uint32_t v) { g_regs[word] = v; }

static int hw_open(unsigned long base)
{
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem (run as root)"); return -1; }
    void *p = mmap(NULL, ADL_SPAN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, base);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); return -1; }
    g_regs = (volatile uint32_t *)p;
    uint32_t id = rd32(ADL_REG_ID);
    if (id != ADL_MAGIC) {
        fprintf(stderr, "no ADL core at 0x%08lx (ID 0x%08x, expected 0x%08x)\n", base, id, ADL_MAGIC);
        return -1;
    }
    printf("ADL core version %08x at 0x%08lx\n", rd32(ADL_REG_VERSION), base);
    return 0;
}

/* copy one record out of its slot; returns 0 if it was overwritten meanwhile */
static int hw_record(uint32_t n, uint32_t *r)
{
    uint32_t a = ADL_REC_BASE + (n % ADL_REC_SLOTS) * ADL_REC_WORDS;
    for (int w = 0; w < ADL_REC_WORDS; w++) r[w] = rd32(a + w);
    return r[ADL_R_FRAME] == n && r[ADL_R_CHECK] == n;
}

/* ---------------------------------------------------------------- WAV reader (PCM16, mixes to mono) */
static int16_t *read_wav(const char *fn, long *n_out)
{
    FILE *f = fopen(fn, "rb");
    if (!f) { perror(fn); return NULL; }
    unsigned char h[12];
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) {
        fprintf(stderr, "%s: not a WAV file\n", fn); fclose(f); return NULL;
    }
    int ch = 0, bits = 0, fmt = 0; long rate = 0;
    int16_t *out = NULL;
    for (;;) {
        unsigned char c[8];
        if (fread(c, 1, 8, f) != 8) break;
        uint32_t len = c[4] | c[5] << 8 | c[6] << 16 | (uint32_t)c[7] << 24;
        if (!memcmp(c, "fmt ", 4)) {
            unsigned char b[40] = {0};
            if (fread(b, 1, len < 40 ? len : 40, f) == 0) break;
            if (len > 40) fseek(f, len - 40, SEEK_CUR);
            fmt = b[0] | b[1] << 8; ch = b[2] | b[3] << 8;
            rate = b[4] | b[5] << 8 | b[6] << 16 | (long)b[7] << 24; bits = b[14] | b[15] << 8;
        } else if (!memcmp(c, "data", 4)) {
            if ((fmt != 1 && fmt != 0xFFFE) || bits != 16 || rate != FS || ch < 1) {
                fprintf(stderr, "%s: need 16-bit PCM at 16 kHz (got format %d, %d bit, %ld Hz)\n"
                        "  convert with python: python/da_det_audio.py load() + soundfile, or sox -r 16000 -b 16\n",
                        fn, fmt, bits, rate);
                break;
            }
            long n = len / (2 * ch);
            int16_t *raw = malloc(len);
            out = malloc(n * sizeof(int16_t));
            if (!raw || !out || fread(raw, 2, (size_t)n * ch, f) != (size_t)n * ch) { free(raw); free(out); out = NULL; break; }
            double mean = 0.0;
            double *mono = malloc(n * sizeof(double));
            for (long i = 0; i < n; i++) {
                double s = 0.0;
                for (int k = 0; k < ch; k++) s += raw[i * ch + k];
                mono[i] = s / ch; mean += mono[i];
            }
            mean /= (n > 0 ? n : 1);                        /* DC removed, as audio.py load() */
            for (long i = 0; i < n; i++) {
                double v = floor(mono[i] - mean + 0.5);
                out[i] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
            }
            free(raw); free(mono);
            *n_out = n;
            break;
        } else {
            fseek(f, len + (len & 1), SEEK_CUR);
        }
    }
    fclose(f);
    return out;
}

/* ---------------------------------------------------------------- detection state */
typedef struct {
    float  *frames;             /* ring of frame features */
    int     cap, n;             /* frames received */
    double  thr;
    int     classify, quiet;
    FILE   *csv;
    int     nwin, ndet;
    double  cls_sum[4];
    int     cls_n;
    int     in_seg;
    double  seg_t0, seg_t1;
} det_t;

static void det_window(det_t *D, int start)
{
    float W[WIN_FRAMES * NFRAME_FEAT], V[ADL_NFEAT];
    int n = D->n - start < WIN_FRAMES ? D->n - start : WIN_FRAMES;
    for (int i = 0; i < n; i++)
        memcpy(W + i * NFRAME_FEAT, D->frames + ((start + i) % D->cap) * NFRAME_FEAT, sizeof(float) * NFRAME_FEAT);
    summarise(W, n, V);
    double p;
    forest(det_root, DET_TREES, det_node, 1, V, &p);
    double t = (double)start * HOP / FS;
    int on = p > D->thr;
    D->nwin++;
    D->ndet += on;
    if (!D->quiet)
        printf("%8.1f s  harmonicity %5.1f dB  p(drone) %.2f  %s\n", t + 0.5, V[ADL_IDX_HARM_MEAN], p, on ? "DRONE" : "");
    if (D->csv) fprintf(D->csv, "%.3f,%.4f,%.6f,%d\n", t, V[ADL_IDX_HARM_MEAN], p, on);
#ifdef ADL_HAVE_CLASSIFIER
    if (on && D->classify) {
        double c[4];
        forest(cls_root, CLS_TREES, cls_node, CLS_NCLASS, V, c);
        for (int k = 0; k < CLS_NCLASS; k++) D->cls_sum[k] += c[k];
        D->cls_n++;
    }
#endif
    /* segments: windows [t, t+1 s], merged if they overlap or touch within 1 s */
    if (on) {
        if (D->in_seg && t <= D->seg_t1 + 1.0) D->seg_t1 = t + 1.0;
        else {
            if (D->in_seg) printf("   detected: %.1f - %.1f s\n", D->seg_t0, D->seg_t1);
            D->in_seg = 1; D->seg_t0 = t; D->seg_t1 = t + 1.0;
        }
    }
    fflush(stdout);
}

static void det_frame(det_t *D, const uint32_t *r)
{
    record_to_frame(r, D->frames + (D->n % D->cap) * NFRAME_FEAT);
    D->n++;
    if (D->n >= WIN_FRAMES && (D->n - WIN_FRAMES) % WIN_STEP == 0) det_window(D, D->n - WIN_FRAMES);
}

static void det_finish(det_t *D)
{
    if (D->n > 0 && D->n < WIN_FRAMES) det_window(D, 0);            /* short input: one window */
    if (D->in_seg) printf("   detected: %.1f - %.1f s\n", D->seg_t0, D->seg_t1);
    printf("%d frames, %d windows, drone in %d (%.0f %%)\n", D->n, D->nwin, D->ndet,
           D->nwin ? 100.0 * D->ndet / D->nwin : 0.0);
#ifdef ADL_HAVE_CLASSIFIER
    if (D->classify && D->cls_n) {
        printf("drone type (average over %d detected windows):", D->cls_n);
        for (int k = 0; k < CLS_NCLASS; k++) printf("  %s %.2f", cls_names[k], D->cls_sum[k] / D->cls_n);
        printf("\n");
    }
#endif
}

/* ---------------------------------------------------------------- main */
static void usage(void)
{
    fprintf(stderr, "usage: adl_hps (--live | --replay file.wav | --sim records.txt) [--mic 0|1|2] [--classify]\n"
                    "               [--threshold P] [--base ADDR] [--csv out.csv] [--seconds S] [--quiet]\n");
    exit(2);
}

int main(int argc, char **argv)
{
    const char *replay = NULL, *sim = NULL, *csvf = NULL;
    int live = 0, mic = 0;
    double secs = 0.0;
    unsigned long base = ADL_DEFAULT_BASE;
    det_t D = {0};
    D.thr = ADL_STAGE2_THRESHOLD;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--live")) live = 1;
        else if (!strcmp(argv[i], "--replay") && i + 1 < argc) replay = argv[++i];
        else if (!strcmp(argv[i], "--sim") && i + 1 < argc) sim = argv[++i];
        else if (!strcmp(argv[i], "--mic") && i + 1 < argc) mic = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--classify")) D.classify = 1;
        else if (!strcmp(argv[i], "--quiet")) D.quiet = 1;
        else if (!strcmp(argv[i], "--threshold") && i + 1 < argc) D.thr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--base") && i + 1 < argc) base = strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csvf = argv[++i];
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) secs = atof(argv[++i]);
        else usage();
    }
    if (live + (replay != NULL) + (sim != NULL) != 1) usage();
    init_tables();
    D.cap = 4 * WIN_FRAMES;
    D.frames = calloc(D.cap * NFRAME_FEAT, sizeof(float));
    if (csvf) { D.csv = fopen(csvf, "w"); if (D.csv) fprintf(D.csv, "t_s,harm_mean_db,p_drone,drone\n"); }
    signal(SIGINT, on_sigint);
    printf("threshold p(drone) > %.3f (%.0f %% false alarms on the training data)\n", D.thr, 100 * ADL_FA_TARGET);
    uint32_t r[ADL_REC_WORDS];

    if (sim) {                                   /* ---------------- records from a file */
        FILE *f = fopen(sim, "r");
        if (!f) { perror(sim); return 1; }
        for (;;) {
            int k;
            for (k = 0; k < ADL_REC_WORDS; k++) if (fscanf(f, "%x", &r[k]) != 1) break;
            if (k < ADL_REC_WORDS) break;
            det_frame(&D, r);
        }
        fclose(f);
        det_finish(&D);
        return 0;
    }

    if (hw_open(base)) return 1;
    wr32(ADL_REG_CTRL, ADL_CTRL_SRST);           /* soft reset: counters, FIFO, filters */
    usleep(1000);
    uint32_t next = rd32(ADL_REG_FRAME_CNT);     /* 0 after the reset */
    int lost = 0;

    if (replay) {                                /* ---------------- WAV through the FPGA */
        long n = 0, i = 0;
        int16_t *x = read_wav(replay, &n);
        if (!x) return 1;
        printf("%s: %ld samples (%.1f s)\n", replay, n, (double)n / FS);
        wr32(ADL_REG_CTRL, ADL_CTRL_RUN | ADL_CTRL_REPLAY);
        long total_frames = n >= NFFT ? 1 + (n - NFFT) / HOP : 0;
        while (!g_stop && (i + 1 < n || (long)next < total_frames)) {
            uint32_t free_w = rd32(ADL_REG_STATUS) >> 16;
            while (free_w-- > 0 && i + 1 < n) {
                wr32(ADL_REG_REPLAY, (uint32_t)(uint16_t)x[i] | ((uint32_t)(uint16_t)x[i + 1] << 16));
                i += 2;
            }
            uint32_t fc = rd32(ADL_REG_FRAME_CNT);
            while (next != fc) {
                if (fc - next > ADL_REC_SLOTS - 4) { lost += fc - next - 4; next = fc - 4; }
                if (hw_record(next, r)) det_frame(&D, r); else lost++;
                next++;
            }
            usleep(200);
        }
        free(x);
    } else {                                     /* ---------------- live microphones */
        wr32(ADL_REG_CTRL, ADL_CTRL_RUN | ((uint32_t)(mic & 3) << 2));
        printf("live, microphone %s; Ctrl-C to stop\n", mic == 2 ? "average" : mic ? "1" : "0");
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        while (!g_stop) {
            uint32_t fc = rd32(ADL_REG_FRAME_CNT);
            while (next != fc) {
                if (fc - next > ADL_REC_SLOTS - 4) { lost += fc - next - 4; next = fc - 4; }
                if (hw_record(next, r)) det_frame(&D, r); else lost++;
                next++;
            }
            clock_gettime(CLOCK_MONOTONIC, &t1);
            if (secs > 0 && (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec) > secs) break;
            usleep(10000);
        }
        uint32_t live = rd32(ADL_REG_LIVE);
        printf("last samples ch0 %d ch1 %d, dropped %u\n", (int16_t)(live & 0xFFFF), (int16_t)(live >> 16),
               rd32(ADL_REG_DROP_CNT));
    }
    wr32(ADL_REG_CTRL, 0);
    uint32_t st = rd32(ADL_REG_STATUS);
    if (lost || (st & 0xE))
        printf("warning: %d records lost, status 0x%08x (bit1 fft_err, bit2 drop, bit3 replay overflow)\n", lost, st);
    det_finish(&D);
    if (D.csv) fclose(D.csv);
    return 0;
}
