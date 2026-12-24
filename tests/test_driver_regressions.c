/*
 * tests/test_driver_regressions.c
 *
 * Round-trip and robustness cases at the seams between stages:
 *
 *   1. BIT_SHUFFLE through the block driver when n_elems is not a multiple
 *      of 8 (its output is longer than its input).
 *   2. A transform chain with a NONE slot before a real transform is
 *      rejected at encode.
 *   3. A zero-residual block decodes whatever transform ids its header
 *      carries.
 *   4. PLANE_2D exact planes over i8 with negative values and over u16
 *      with values >= 32768, in tiles at least 8 pixels wide.
 *   5. LZ and LZ_STREAMS release every allocation when the parse finds no
 *      match.
 *   6. A decode that fails while parsing transform params releases the
 *      side-metadata scratch.
 *   7. LZ_SPLIT rejects descriptors that overrun their stream or whose
 *      lengths wrap 32 bits.
 *   8. FPC_1D rejects a zero table-size exponent.
 */

#include "tdc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* ---- Counting allocator -------------------------------------------------- */

static long g_live = 0;

static void *count_realloc(void *user, void *ptr, size_t new_size) {
    (void)user;
    if (new_size == 0) {
        if (ptr) { g_live--; free(ptr); }
        return NULL;
    }
    if (!ptr) g_live++;
    return realloc(ptr, new_size);
}

static tdc_buffer make_buffer(void) {
    tdc_buffer b = {0};
    b.realloc_fn = count_realloc;
    return b;
}

static void free_buffer(tdc_buffer *b) {
    if (b->data) (void)count_realloc(NULL, b->data, 0);
    b->data = NULL; b->size = 0; b->capacity = 0;
}

#define ASSERT_OR_DIE(cond, msg) do {                                    \
    if (!(cond)) {                                                       \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);\
        return 1;                                                        \
    }                                                                    \
} while (0)

/* ---- Helpers ------------------------------------------------------------- */

static tdc_block make_block(void *data, tdc_dtype dt, tdc_layout layout,
                            int64_t d0, int64_t d1) {
    tdc_block b;
    memset(&b, 0, sizeof(b));
    b.data   = data;
    b.dtype  = dt;
    b.layout = layout;
    b.shape.rank   = (layout == TDC_LAYOUT_VECTOR_1D) ? 1 : 2;
    b.shape.dim[0] = d0;
    b.shape.dim[1] = (layout == TDC_LAYOUT_VECTOR_1D) ? 0 : d1;
    tdc_shape_set_contiguous(&b.shape);
    return b;
}

/* Encode `src` with `spec`, decode, compare bytes. */
static int roundtrip(const tdc_block *src, const tdc_codec_spec *spec,
                     const char *label) {
    size_t bytes = (size_t)tdc_shape_n_elems(&src->shape) *
                   tdc_dtype_size(src->dtype);

    tdc_buffer enc = make_buffer();
    tdc_status st = tdc_encode_block(src, spec, &enc);
    if (st != TDC_OK) {
        fprintf(stderr, "FAIL [%s]: encode -> %s\n", label, tdc_strerror(st));
        free_buffer(&enc);
        return 1;
    }

    uint8_t *dec = (uint8_t *)malloc(bytes ? bytes : 1);
    if (!dec) { free_buffer(&enc); return 1; }
    memset(dec, 0xCD, bytes ? bytes : 1);

    tdc_block dst = *src;
    dst.data = dec;
    st = tdc_decode_block(enc.data, enc.size, &dst);
    int rc = 0;
    if (st != TDC_OK) {
        fprintf(stderr, "FAIL [%s]: decode -> %s\n", label, tdc_strerror(st));
        rc = 1;
    } else if (memcmp(dec, src->data, bytes) != 0) {
        fprintf(stderr, "FAIL [%s]: decoded bytes differ\n", label);
        rc = 1;
    } else {
        printf("  [%s] %zu -> %zu bytes\n", label, bytes, enc.size);
    }
    free(dec);
    free_buffer(&enc);
    return rc;
}

/* ---- 1. BIT_SHUFFLE with n_elems % 8 != 0 -------------------------------- */

static int case_bitshuffle_unaligned(void) {
    int rc = 0;

    for (int n = 1; n <= 41; ++n) {
        int16_t v16[41];
        uint8_t v8[41];
        for (int i = 0; i < n; ++i) {
            v16[i] = (int16_t)(i * 37 - 500);
            v8[i]  = (uint8_t)(i * 29 + 3);
        }
        char label[96];

        tdc_block b16 = make_block(v16, TDC_DT_I16, TDC_LAYOUT_VECTOR_1D, n, 0);
        tdc_codec_spec s = tdc_codec_spec_raw();
        s.xform[0]   = TDC_XFORM_BIT_SHUFFLE;
        s.entropy[0] = TDC_ENTROPY_LZ;
        snprintf(label, sizeof label, "RAW + BIT_SHUFFLE + LZ | i16 n=%d", n);
        rc |= roundtrip(&b16, &s, label);

        tdc_block b8 = make_block(v8, TDC_DT_U8, TDC_LAYOUT_VECTOR_1D, n, 0);
        tdc_codec_spec s2 = tdc_codec_spec_raw();
        s2.xform[0] = TDC_XFORM_BIT_SHUFFLE;
        s2.xform[1] = TDC_XFORM_COMPLEMENT;
        snprintf(label, sizeof label,
                 "RAW + BIT_SHUFFLE + COMPLEMENT | u8 n=%d", n);
        rc |= roundtrip(&b8, &s2, label);
    }
    return rc;
}

/* ---- 2. NONE before a transform is rejected ------------------------------ */

static int case_xform_chain_gap(void) {
    int32_t v[16];
    for (int i = 0; i < 16; ++i) v[i] = i * 3;
    tdc_block b = make_block(v, TDC_DT_I32, TDC_LAYOUT_VECTOR_1D, 16, 0);

    tdc_codec_spec s = tdc_codec_spec_raw();
    s.xform[0] = TDC_XFORM_NONE;
    s.xform[1] = TDC_XFORM_BYTE_SHUFFLE;

    tdc_buffer enc = make_buffer();
    tdc_status st = tdc_encode_block(&b, &s, &enc);
    free_buffer(&enc);
    ASSERT_OR_DIE(st == TDC_E_INVAL,
                  "xform chain with NONE before a transform must be E_INVAL");
    printf("  [xform chain gap] rejected with %s\n", tdc_strerror(st));
    return 0;
}

/* ---- 3. Zero-residual block with a dtype-specific transform id ----------- */

static int case_zero_residual_with_xform(void) {
    enum { NX = 24, NY = 10 };
    uint16_t v[NX * NY];
    for (int y = 0; y < NY; ++y)
        for (int x = 0; x < NX; ++x)
            v[y * NX + x] = (uint16_t)(100 + 3 * x + 5 * y);
    tdc_block b = make_block(v, TDC_DT_U16, TDC_LAYOUT_RASTER_2D, NY, NX);

    tdc_codec_spec s = {0};
    s.model      = TDC_MODEL_PLANE_2D;
    s.xform[0]   = TDC_XFORM_ZIGZAG;
    s.entropy[0] = TDC_ENTROPY_LZ;
    return roundtrip(&b, &s, "PLANE_2D + ZIGZAG + LZ | u16 exact plane");
}

/* ---- 4. PLANE_2D exact planes outside the saturating-pack range ---------- */

static int case_plane2d_exact_planes(void) {
    enum { NX = 40, NY = 6 };
    int rc = 0;

    int8_t v8[NX * NY];
    for (int y = 0; y < NY; ++y)
        for (int x = 0; x < NX; ++x)
            v8[y * NX + x] = (int8_t)(-100 + 3 * x + 5 * y);
    tdc_block b8 = make_block(v8, TDC_DT_I8, TDC_LAYOUT_RASTER_2D, NY, NX);

    uint16_t v16[NX * NY];
    for (int y = 0; y < NY; ++y)
        for (int x = 0; x < NX; ++x)
            v16[y * NX + x] = (uint16_t)(40000 + 7 * x + 11 * y);
    tdc_block b16 = make_block(v16, TDC_DT_U16, TDC_LAYOUT_RASTER_2D, NY, NX);

    static const uint16_t tile_sizes[] = { 0, 4, 8, 16, 32 };
    for (size_t t = 0; t < sizeof(tile_sizes) / sizeof(tile_sizes[0]); ++t) {
        tdc_plane2d_params pp;
        pp.tile_size = tile_sizes[t];
        tdc_codec_spec s = {0};
        s.model        = TDC_MODEL_PLANE_2D;
        s.model_params = &pp;
        s.entropy[0]   = TDC_ENTROPY_LZ;

        char label[96];
        snprintf(label, sizeof label,
                 "PLANE_2D + LZ | i8 negative plane ts=%u",
                 (unsigned)tile_sizes[t]);
        rc |= roundtrip(&b8, &s, label);
        snprintf(label, sizeof label,
                 "PLANE_2D + LZ | u16 plane >= 32768 ts=%u",
                 (unsigned)tile_sizes[t]);
        rc |= roundtrip(&b16, &s, label);
    }
    return rc;
}

/* ---- 5. LZ encoders free everything on an empty parse -------------------- */

static int case_lz_empty_parse_no_leak(void) {
    /* 64 distinct bytes: no 3-byte repeat, so the parse emits no sequence. */
    uint8_t src[64];
    for (int i = 0; i < 64; ++i) src[i] = (uint8_t)i;

    static const tdc_entropy_id ids[] = {
        TDC_ENTROPY_LZ, TDC_ENTROPY_LZ_STREAMS, TDC_ENTROPY_LZ_OPT,
        TDC_ENTROPY_LZ_SPLIT
    };
    static const int levels[] = { 0, 1, 2, 4, 6, -1 };

    for (size_t k = 0; k < sizeof(ids) / sizeof(ids[0]); ++k) {
        const tdc_entropy_vt *vt = tdc_entropy_get(ids[k]);
        ASSERT_OR_DIE(vt != NULL, "entropy backend registered");
        for (size_t l = 0; l < sizeof(levels) / sizeof(levels[0]); ++l) {
            tdc_lz_streams_params sp;
            memset(&sp, 0, sizeof(sp));
            sp.level = levels[l];

            long before = g_live;
            tdc_buffer enc = make_buffer();
            tdc_status st = vt->encode(src, sizeof(src), &sp, &enc);
            ASSERT_OR_DIE(st == TDC_OK, "encode of match-free input");

            uint8_t dec[64 + 16];
            st = vt->decode(enc.data, enc.size, dec, sizeof(src));
            ASSERT_OR_DIE(st == TDC_OK, "decode of match-free input");
            ASSERT_OR_DIE(memcmp(dec, src, sizeof(src)) == 0,
                          "match-free round-trip");

            free_buffer(&enc);
            if (g_live != before) {
                fprintf(stderr,
                        "FAIL: %s level %d leaked %ld allocation(s)\n",
                        vt->name, levels[l], g_live - before);
                return 1;
            }
        }
        printf("  [%s] match-free input: no allocation left behind\n",
               vt->name);
    }
    return 0;
}

/* ---- 6. Failed transform-params parse frees side-metadata scratch -------- */

static int case_decode_error_no_leak(void) {
    enum { N = 100 };
    double v[N];
    for (int i = 0; i < N; ++i) v[i] = 20.0 + 0.25 * (double)i;
    tdc_block b = make_block(v, TDC_DT_F64, TDC_LAYOUT_VECTOR_1D, N, 0);

    tdc_codec_spec s = {0};
    s.model      = TDC_MODEL_FPC_1D;
    s.xform[0]   = TDC_XFORM_BYTE_SHUFFLE;
    s.entropy[0] = TDC_ENTROPY_LZ;

    tdc_buffer enc = make_buffer();
    ASSERT_OR_DIE(tdc_encode_block(&b, &s, &enc) == TDC_OK, "encode");

    /* Relabel the first 4 payload bytes as a transform-params entry. The
     * record length is unchanged; the entry names a slot whose transform
     * has no params, which the parser rejects. */
    tdc_block_record hdr;
    memcpy(&hdr, enc.data, TDC_BLOCK_HEADER_SIZE);
    ASSERT_OR_DIE(hdr.side_meta_size > 0, "FPC_1D record carries side meta");
    ASSERT_OR_DIE(hdr.payload_size >= 4u, "payload holds at least 4 bytes");
    hdr.xform_params_size = 4u;
    hdr.payload_size     -= 4u;
    memcpy(enc.data, &hdr, TDC_BLOCK_HEADER_SIZE);

    double dec[N];
    tdc_block dst = b;
    dst.data = dec;

    long before = g_live;
    tdc_buffer scratch = make_buffer();
    tdc_status st = tdc_decode_block_ex(enc.data, enc.size, &dst, &scratch);
    free_buffer(&scratch);
    ASSERT_OR_DIE(st != TDC_OK, "tampered record must not decode");
    if (g_live != before) {
        fprintf(stderr, "FAIL: failed decode leaked %ld allocation(s)\n",
                g_live - before);
        free_buffer(&enc);
        return 1;
    }
    printf("  [decode error] %s, no allocation left behind\n",
           tdc_strerror(st));
    free_buffer(&enc);
    return 0;
}

/* ---- 7. LZ_SPLIT corrupt descriptors ------------------------------------- */

static void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

/* LZ_SPLIT stream header: n_seqs, uncompressed_size, total_lit_size,
 * trailing_lit_len, desc_raw_size, desc_enc_size, lit_enc_size. */
static size_t lz_split_header(uint8_t *p, uint32_t n_seqs, uint32_t raw,
                              uint32_t total_lit, uint32_t trailing,
                              uint32_t desc_size, uint32_t lit_size) {
    put_u32(p + 0,  n_seqs);
    put_u32(p + 4,  raw);
    put_u32(p + 8,  total_lit);
    put_u32(p + 12, trailing);
    put_u32(p + 16, desc_size);
    put_u32(p + 20, desc_size);
    put_u32(p + 24, lit_size);
    return 28;
}

static int case_lz_split_corrupt(void) {
    const tdc_entropy_vt *vt = tdc_entropy_get(TDC_ENTROPY_LZ_SPLIT);
    ASSERT_OR_DIE(vt != NULL, "LZ_SPLIT registered");

    uint8_t stream[128];
    uint8_t out[64 + 16];
    size_t  n;

    /* One sequence: 32 literals, then a match whose length
     * (0xFFFFFFF0) makes dst_pos + match_len wrap 32 bits. */
    memset(stream, 0, sizeof(stream));
    n = lz_split_header(stream, 1u, 64u, 32u, 0u, 9u, 32u);
    stream[n++] = 0xFF;             /* ll = 15 + ext, ml = 15 + ext */
    stream[n++] = 17;               /* ll = 32 */
    stream[n++] = 0xDE;             /* LEB128 0xFFFFFFDE */
    stream[n++] = 0xFF;
    stream[n++] = 0xFF;
    stream[n++] = 0xFF;
    stream[n++] = 0x0F;
    stream[n++] = 0x00;             /* offset 1 */
    stream[n++] = 0x00;
    n += 32;                        /* literals (zeros) */
    ASSERT_OR_DIE(vt->decode(stream, n, out, 64) == TDC_E_CORRUPT,
                  "LZ_SPLIT: wrapping match length must be E_CORRUPT");

    /* Two sequences declared, one present. */
    memset(stream, 0, sizeof(stream));
    n = lz_split_header(stream, 2u, 8u, 1u, 0u, 3u, 1u);
    stream[n++] = 0x10;             /* ll = 1, ml = 3 */
    stream[n++] = 0x00;             /* offset 1 */
    stream[n++] = 0x00;
    stream[n++] = 0x41;             /* literal */
    ASSERT_OR_DIE(vt->decode(stream, n, out, 8) == TDC_E_CORRUPT,
                  "LZ_SPLIT: truncated descriptors must be E_CORRUPT");

    /* More literals declared than output bytes. */
    memset(stream, 0, sizeof(stream));
    n = lz_split_header(stream, 1u, 8u, 64u, 0u, 3u, 64u);
    stream[n++] = 0x10;
    stream[n++] = 0x00;
    stream[n++] = 0x00;
    n += 64;
    ASSERT_OR_DIE(vt->decode(stream, n, out, 8) == TDC_E_CORRUPT,
                  "LZ_SPLIT: total_lit_size > output must be E_CORRUPT");

    printf("  [LZ_SPLIT] corrupt descriptors rejected\n");
    return 0;
}

/* ---- 8. FPC_1D zero table exponent --------------------------------------- */

static int case_fpc_zero_table_exponent(void) {
    enum { N = 40 };
    double v[N];
    for (int i = 0; i < N; ++i) v[i] = 1.5 * (double)i;
    tdc_block b = make_block(v, TDC_DT_F64, TDC_LAYOUT_VECTOR_1D, N, 0);

    /* Empty entropy chain: the side-meta section is [u32 raw_size][raw
     * bytes], and FPC_1D's first raw byte is its table-size exponent. */
    tdc_codec_spec s = {0};
    s.model = TDC_MODEL_FPC_1D;

    tdc_buffer enc = make_buffer();
    ASSERT_OR_DIE(tdc_encode_block(&b, &s, &enc) == TDC_OK, "encode");
    ASSERT_OR_DIE(enc.size > TDC_BLOCK_HEADER_SIZE + 4u, "record has side meta");
    ASSERT_OR_DIE(enc.data[TDC_BLOCK_HEADER_SIZE + 4] != 0,
                  "encoder writes a non-zero table exponent");
    enc.data[TDC_BLOCK_HEADER_SIZE + 4] = 0;

    double dec[N];
    tdc_block dst = b;
    dst.data = dec;
    tdc_status st = tdc_decode_block(enc.data, enc.size, &dst);
    free_buffer(&enc);
    ASSERT_OR_DIE(st == TDC_E_CORRUPT,
                  "FPC_1D: zero table exponent must be E_CORRUPT");
    printf("  [FPC_1D] zero table exponent rejected\n");
    return 0;
}

/* ---- Main ---------------------------------------------------------------- */

int main(void) {
    printf("test_driver_regressions\n");
    int rc = 0;
    rc |= case_bitshuffle_unaligned();
    rc |= case_xform_chain_gap();
    rc |= case_zero_residual_with_xform();
    rc |= case_plane2d_exact_planes();
    rc |= case_lz_empty_parse_no_leak();
    rc |= case_decode_error_no_leak();
    rc |= case_lz_split_corrupt();
    rc |= case_fpc_zero_table_exponent();

    if (g_live != 0) {
        fprintf(stderr, "FAIL: %ld allocation(s) still live at exit\n", g_live);
        rc = 1;
    }
    if (rc == 0) printf("OK\n");
    return rc;
}
