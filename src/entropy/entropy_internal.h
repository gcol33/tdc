/*
 * src/entropy/entropy_internal.h
 *
 * Internal header listing extern declarations for every entropy vtable.
 * Not part of the public include/ tree. The single consumer is
 * src/core/registry.c, which dispatches a tdc_entropy_id to the matching
 * vtable address.
 *
 * Adding a new entropy backend means:
 *   1. defining `const tdc_entropy_vt tdc_entropy_<name>_vt` in the
 *      backend's .c file (no `static`),
 *   2. adding an `extern` declaration here,
 *   3. adding the case to tdc_entropy_get() in src/core/registry.c.
 */

#ifndef TDC_ENTROPY_INTERNAL_H
#define TDC_ENTROPY_INTERNAL_H

#include "tdc/entropy.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const tdc_entropy_vt tdc_entropy_none_vt;
extern const tdc_entropy_vt tdc_entropy_lz_vt;
extern const tdc_entropy_vt tdc_entropy_lz_opt_vt;
extern const tdc_entropy_vt tdc_entropy_lz_split_vt;
extern const tdc_entropy_vt tdc_entropy_lz_streams_vt;
extern const tdc_entropy_vt tdc_entropy_huffman_vt;
extern const tdc_entropy_vt tdc_entropy_huffman4_vt;
extern const tdc_entropy_vt tdc_entropy_fse_vt;
extern const tdc_entropy_vt tdc_entropy_lane_vt;
#ifdef TDC_HAVE_ZLIB
extern const tdc_entropy_vt tdc_entropy_deflate_vt;
#endif

/* ----- Decode with a caller allocator -------------------------------------
 *
 * tdc_entropy_vt::decode carries no allocator. A backend that needs
 * scratch memory to decode implements the *_decode_alloc signature below,
 * taking its scratch from `alloc` (only realloc_fn/user are read), and
 * points its vtable .decode at a wrapper that passes the libc allocator.
 *
 * tdc_entropy_decode_with() is the driver-side entry: it runs vt's decode
 * with `alloc` when the backend has a *_decode_alloc form and falls back
 * to vt->decode otherwise. Adding a scratch-using backend means declaring
 * its *_decode_alloc here and listing it in tdc_entropy_decode_with()
 * (src/core/registry.c).
 */
tdc_status tdc_lz_split_decode_alloc(const uint8_t *src, size_t src_size,
                                     uint8_t *dst, size_t dst_size,
                                     const tdc_buffer *alloc);
tdc_status tdc_lz_streams_decode_alloc(const uint8_t *src, size_t src_size,
                                       uint8_t *dst, size_t dst_size,
                                       const tdc_buffer *alloc);

tdc_status tdc_entropy_decode_with(const tdc_entropy_vt *vt,
                                   const uint8_t *src, size_t src_size,
                                   uint8_t *dst, size_t dst_size,
                                   const tdc_buffer *alloc);

/* Huffman encode with pre-computed frequency table (avoids double histogram). */
tdc_status tdc_huffman_encode_prefreq(const uint8_t *src, size_t src_size,
                                       const uint32_t freq[256],
                                       tdc_buffer *dst);

#ifdef __cplusplus
}
#endif

#endif /* TDC_ENTROPY_INTERNAL_H */
